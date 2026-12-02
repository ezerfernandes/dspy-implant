"""Building micromachines against a frozen host and driving them from the host's own forward passes.

`build_machine` links one `micromachines` spec to a host: it solves the reader (symbol flags from the embedding
matrix) and the write directions (residual directions that make the host's own norm and LM head emit each output
token). Solving the write directions takes minutes on a CPU, so they are cached on disk, keyed by the host's identity
and a fingerprint of its norm and LM head weights.

`ImplantSet` attaches built machines to the host with two forward pre-hooks:

* on the decoder (`model.model`): it reads the token ids of every forward pass. A pass with no cached tokens is a
  prompt (or a teacher-forced read): every machine reads it in full (`prime`). A pass of one token after cached ones is
  a decode step: every machine steps on that token. This is what `micromachines` demo `greedy()` does by hand, so
  `model.generate` drives the implants without a custom decode loop.
* on the final norm: it adds the machines' summed writes to the residual stream, exactly like
  `micromachines.Attached`. When no machine fires every write is exactly zero, and the host's logits are bit-identical
  to the unmodified model.

An optional call gate (`dspy_implant.gate.CallGate`, v0.3) sits between the two: with one set, the final-norm hook
hands it the host's hidden state and each machine's writes before adding them, and it may zero a machine's writes on
some rows. Fires are then recorded after the gate, so a blocked write is not a fire. Without a gate nothing changes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from micromachines import Micromachine

DEFAULT_GAIN = 1e4
OUT_DIR_STEPS = 3000  # micromachines.make_out_dirs default


def default_cache_dir() -> Path:
    """Where solved write directions are cached: $DSPY_IMPLANT_CACHE, else ~/.cache/dspy-implant."""
    return Path(os.environ.get("DSPY_IMPLANT_CACHE") or Path.home() / ".cache" / "dspy-implant")


@torch.no_grad()
def host_fingerprint(model: Any) -> str:
    """Return a short hash of the weights the write directions are solved against (final norm and LM head)."""
    h = hashlib.sha1(usedforsecurity=False)
    h.update(model.model.norm.weight.detach().float().cpu().numpy().tobytes())
    head = model.lm_head.weight.detach()
    h.update(str(tuple(head.shape)).encode())
    h.update(head[::997, ::7].float().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def solve_out_dirs(model: Any, out_ids: list[int], *, host_key: str, cache_dir: Path | None) -> torch.Tensor:
    """micromachines.make_out_dirs for `out_ids`, cached on disk under `cache_dir` (None disables the cache)."""
    from micromachines import make_out_dirs

    path = None
    if cache_dir is not None:
        key = hashlib.sha1(json.dumps([host_key, list(out_ids), OUT_DIR_STEPS]).encode(), usedforsecurity=False).hexdigest()[:20]
        path = Path(cache_dir) / f"out_dirs-{key}.pt"
        if path.exists():
            return torch.load(path, map_location=model.lm_head.weight.device)
    with torch.enable_grad():
        dirs = make_out_dirs(model, list(out_ids), steps=OUT_DIR_STEPS)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        torch.save(dirs.cpu(), tmp)
        tmp.replace(path)
    return dirs


def apply_veto(net: Micromachine, veto: torch.Tensor, *, zero_os: bool) -> None:
    """End a calculator-style machine's number with the solved veto direction instead of its OE token, as micromachines.Attached.set_veto does.

    zero_os=True also removes the machine's write after '=' (the host writes the space itself); False keeps it, so the
    machine writes the space and also fires on 'a*b='.
    """
    from micromachines import SPECS

    outs = SPECS[net.name]["out"]
    net.out_dirs[outs.index("OE")] = veto.to(net.out_dirs) / net.gain
    if zero_os:
        net.out_dirs[outs.index("OS")] = 0


@torch.no_grad()
def check_head(model: Any, net: Micromachine, out_ids: list[int], *, seed: int = 0) -> dict[str, float]:
    """Check that each write wins the argmax through the host's real norm and LM head, in its own dtype.

    Returns the worst margin per output symbol and raises if one loses. As micromachines.Attached.check_head, but with
    its own random generator so it never touches the global RNG that seeded sampling uses.
    """
    from micromachines import SPECS

    dt = model.lm_head.weight.dtype
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = (torch.randn(64, 1, model.config.hidden_size, generator=g) * 10).to(model.device, dt)
    margins = {}
    for i, (sym, tid) in enumerate(zip(SPECS[net.name]["out"], out_ids, strict=False)):
        lg = model.lm_head(model.model.norm(h + (net.out_dirs[i] * net.gain).to(dt))).float()[:, 0]
        own = lg[:, tid].clone()
        lg[:, tid] = float("-inf")
        margins[sym] = (own - lg.max(-1).values).min().item()
        if margins[sym] <= 0:
            msg = f"{net.name}: the write for {sym!r} does not win the host's argmax (margin {margins[sym]:.3g})"
            raise RuntimeError(msg)
    return margins


@torch.no_grad()
def build_machine(model: Any, tok: Any, name: str, *, gain: float = DEFAULT_GAIN, veto: torch.Tensor | None = None, zero_os: bool = False,
                  host_key: str, cache_dir: Path | None) -> Micromachine:
    """Link the micromachines spec `name` to a frozen host: solve its reader and write directions, check that each write wins the host's argmax, and apply `veto` if given.

    Returns a micromachines.Micromachine on the host's device.
    """
    from micromachines import SPECS, Micromachine, first, make_reader, symbol_token_ids

    spec = SPECS[name]
    ids = symbol_token_ids(tok, name)
    emb_matrix = model.get_input_embeddings().weight.detach()
    reader_w, reader_b, _ = make_reader(emb_matrix, ids, spec["syms"])
    out_ids = [first(ids[t]) for t in spec["out"]]
    uniq = sorted(set(out_ids))
    dirs = dict(zip(uniq, solve_out_dirs(model, uniq, host_key=host_key, cache_dir=cache_dir).to(emb_matrix.device), strict=True))
    net = Micromachine(name, reader_w, reader_b, torch.stack([dirs[t] for t in out_ids]), gain).to(emb_matrix.device).eval()
    check_head(model, net, out_ids)
    if veto is not None:
        apply_veto(net, veto, zero_os=zero_os)
    return net


@dataclass(frozen=True)
class Fire:
    """A machine's nonzero write at one position: it decides the token at `offset` of row `row`'s completion."""

    row: int
    offset: int
    machine: str
    symbol: str


class ImplantSet:
    """Machines attached to a host model. See the module docstring for how they are driven."""

    def __init__(self, model: Any, nets: dict[str, Micromachine], gate: Any = None) -> None:
        """Attach the machines `nets` (name to machine) to `model` with the decoder and final-norm pre-hooks.

        `gate`, if given, is called as gate(h, writes, norm=, prime=, first_offset=) in the final-norm hook and returns
        the writes to add (see `dspy_implant.gate.CallGate`).
        """
        self.model = model
        self.nets = dict(nets)
        self.gate = gate
        self.pending: torch.Tensor | _Gated | None = None
        self._log: list[Fire] | None = None
        self._prompt_len = 0
        self._row_lens: list[int] | None = None
        self._hooks = [
            model.model.register_forward_pre_hook(self._drive, with_kwargs=True),
            model.model.norm.register_forward_pre_hook(self._add),
        ]

    @property
    def names(self) -> tuple[str, ...]:
        """The attached machines' names."""
        return tuple(self.nets)

    def detach(self) -> None:
        """Remove the hooks: the host is exactly the unmodified model again."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self.pending = None

    @contextlib.contextmanager
    def recording(self, prompt_len: int, row_lens: list[int] | None = None) -> Iterator[list[Fire]]:
        """Collect the fires of one generation whose (left-padded) prompts have `prompt_len` tokens.

        `row_lens` gives each row's unpadded prompt length: each machine then reads every row's own tokens only, never its
        padding.
        """
        self._log, self._prompt_len, self._row_lens = [], prompt_len, row_lens
        try:
            yield self._log
        finally:
            self._log, self._row_lens = None, None

    @torch.no_grad()
    def _drive(self, module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:  # noqa: ARG002 - torch hook signature
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            msg = "implants read token ids; this forward pass got inputs_embeds instead"
            raise ValueError(msg)
        cache_position = kwargs.get("cache_position")
        past = kwargs.get("past_key_values")
        if cache_position is not None:
            start = int(cache_position[0])
        elif past is not None:
            start = past.get_seq_length()
        else:
            start = 0
        emb = self.model.get_input_embeddings()(ids)
        writes, onehots = [], {}
        if start == 0:  # a prompt or a teacher-forced read: every machine reads the whole text
            for name, net in self.nets.items():
                w, e = self._prime(net, emb)
                writes.append(w)
                onehots[name] = e
        else:  # a decode step: every machine steps on the newest token
            if ids.shape[1] != 1:
                msg = f"implants step one token at a time; got {ids.shape[1]} new tokens after {start} cached ones"
                raise NotImplementedError(msg)
            for name, net in self.nets.items():
                w, e = net.step(emb[:, 0])
                writes.append(w)
                onehots[name] = e
        if self.gate is not None and writes:  # the gate needs the hidden state: the final-norm hook adds and records
            self.pending = _Gated(dict(zip(self.nets, writes, strict=True)), onehots, prime=start == 0, first_offset=start + 1 - self._prompt_len)
            return
        self.pending = sum(writes[1:], writes[0]) if writes else None  # the same addition order as Attached
        if self._log is not None and writes:
            self._record(start + ids.shape[1] - self._prompt_len, writes, onehots)

    def _prime(self, net: Micromachine, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Micromachine.prime(emb, full=True), returning the write and the last position's one-hot.

        With left-padded rows, each row is read on its own unpadded tokens (as at batch size 1) and the per-row states are
        stacked.
        """
        lens = self._row_lens
        if lens is None:
            e = net.prime_sym(net.symbols(emb))
            return (e @ net.out_dirs) * net.gain, e[:, -1]
        seq_len = emb.shape[1]
        writes, last, states = [], [], []
        for b, n in enumerate(lens):
            e = net.prime_sym(net.symbols(emb[b : b + 1, seq_len - n :]))
            w = emb.new_zeros(1, seq_len, net.out_dirs.shape[1], dtype=torch.float32)
            w[:, seq_len - n :] = (e @ net.out_dirs) * net.gain
            writes.append(w)
            last.append(e[:, -1])
            states.append(net.state)
        net.state = tuple(torch.cat(parts, 0) for parts in zip(*states, strict=True))
        return torch.cat(writes, 0), torch.cat(last, 0)

    def _record(self, offset: int, writes: list[torch.Tensor], onehots: dict[str, torch.Tensor]) -> None:
        from micromachines import SPECS

        for (name, e), w in zip(onehots.items(), writes, strict=True):
            fired = w[:, -1].abs().sum(-1) > 0  # (B,): a zero write (e.g. a removed OS) is not a fire
            outs = SPECS[name]["out"]
            for row in torch.nonzero(fired)[:, 0].tolist():
                self._log.append(Fire(row, offset, name, outs[int(e[row].argmax())]))

    def _add(self, module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        # Each decoder pass sets `pending` (in `_drive`) for its own single final-norm call. Consume it here, so a later
        # norm call outside a decoder pass (e.g. `check_head` while this set is still attached) never sees a stale write.
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        h = args[0]
        if isinstance(pending, _Gated):
            writes = self.gate(h, pending.writes, norm=module, prime=pending.prime, first_offset=pending.first_offset)
            gated = [writes[name] for name in pending.writes]
            if self._log is not None:
                self._record(pending.first_offset + h.shape[1] - 1, gated, pending.onehots)
            pending = sum(gated[1:], gated[0])
        return (h + pending.to(h.dtype), *args[1:])


@dataclass
class _Gated:
    """One decoder pass's writes held for the call gate: per machine, (B, T, d), with the last position's one-hots."""

    writes: dict[str, torch.Tensor]
    onehots: dict[str, torch.Tensor]
    prime: bool  # a prompt or teacher-forced read (no cached tokens): the gate starts over
    first_offset: int  # the completion offset decided at the pass's first position (negative inside the prompt)
