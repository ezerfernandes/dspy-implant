"""ImplantBackend: dspy-wsp's HFBackend with weight-space micromachines hooked into decoding.

The host model is frozen. Implants are attached with forward pre-hooks (see `dspy_implant.implants`), so the rest of
dspy-wsp keeps working unchanged: `lm()` through a BackendEngine, `render_chat`, `record_calls`, `seed` and
`teacher_forced` (teacher-forced reads see the implants' writes too). Each LM call is recorded as an `ImplantCall`,
which lists the completion tokens the implants wrote.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from dspy_wsp.backends.base import BackendEngine, LMCall
from dspy_wsp.backends.hf import HFBackend

from dspy_implant.implants import DEFAULT_GAIN, ImplantSet, build_machine, default_cache_dir, host_fingerprint


@dataclass(frozen=True)
class ImplantWrite:
    """A completion token decided by an implant."""

    offset: int  # index of the token among the call's generated tokens
    machine: str  # micromachines spec name
    symbol: str  # the machine's output symbol, e.g. '5', 'OS' (space after '='), 'OE' (end of the number)
    token_id: int
    token: str


@dataclass
class ImplantCall(LMCall):
    """An LMCall plus the tokens the implants wrote."""

    writes: tuple[ImplantWrite, ...] = ()

    @property
    def fired(self) -> bool:
        return bool(self.writes)


def _load_veto(veto) -> torch.Tensor | None:
    if veto is None or isinstance(veto, torch.Tensor):
        return veto
    return torch.load(veto, map_location="cpu")["v"]  # the file micromachines scripts/solve_veto.py writes


class ImplantBackend(HFBackend):
    """A frozen Hugging Face student with micromachines attached.

    Args:
        model: a Hugging Face model id or local folder (see HFBackend).
        implants: names of micromachines specs to attach (`micromachines.SPECS`).
        veto: the end-of-number veto direction, as a tensor or a path to a file from micromachines
            `scripts/solve_veto.py`. Applied to the attached machines named in `veto_machines`.
        veto_machines: machines that get the veto (default `micromachines.VETO_MACHINES`).
        zero_os: with the veto, also remove the machine's write after '=' so the host writes the space itself
            (micromachines' default). False (here the default) keeps it: the machine writes the space and also fires
            on 'a*b=' (spike notes, Q2).
        gain: write gain of every machine.
        cache_dir: where solved write directions are cached. None uses $DSPY_IMPLANT_CACHE or
            ~/.cache/dspy-implant; False disables the disk cache.
        chat_template_kwargs: defaults to {"enable_thinking": False}.
        **kwargs: the other HFBackend arguments (device, dtype, max_tokens, temperature, ...).
    """

    def __init__(self, model: str, *, implants=(), veto=None, veto_machines=None, zero_os: bool = False, gain: float = DEFAULT_GAIN,
                 cache_dir=None, chat_template_kwargs: dict | None = None, **kwargs):
        super().__init__(model, chat_template_kwargs={"enable_thinking": False} if chat_template_kwargs is None else chat_template_kwargs, **kwargs)
        from micromachines import VETO_MACHINES

        for p in self.model.parameters():
            p.requires_grad_(False)
        # The implants' decode state lives in shared hooks, so forward passes must not interleave. DSPy runs LM calls on
        # several threads (Evaluate, GEPA); this lock serializes them.
        self._lock = threading.RLock()
        self.veto_machines = tuple(VETO_MACHINES if veto_machines is None else veto_machines)
        self.zero_os = zero_os
        self.gain = gain
        self.cache_dir = None if cache_dir is False else Path(cache_dir) if cache_dir else default_cache_dir()
        self._veto = _load_veto(veto)
        self._host_key: str | None = None
        self._machines: dict = {}
        self._implants: ImplantSet | None = None
        self._init_kwargs.update(veto=veto if isinstance(veto, str) else None, veto_machines=list(self.veto_machines), zero_os=zero_os, gain=gain,
                                 cache_dir=cache_dir if cache_dir in (None, False) else str(cache_dir))
        self.set_implants(implants)

    # --- implants -------------------------------------------------------------------
    @property
    def implants(self) -> tuple[str, ...]:
        """The names of the attached machines."""
        return self._implants.names if self._implants is not None else ()

    @property
    def host_key(self) -> str:
        """Identifies the host the write directions are solved against (model id, revision, weight fingerprint)."""
        if self._host_key is None:
            self._host_key = f"{self.model_id}@{self.revision or 'main'}:{host_fingerprint(self.model)}"
        return self._host_key

    def set_implants(self, names) -> None:
        """Attach exactly the machines `names` (detaching the others). Built machines are cached by name."""
        from micromachines import SPECS

        names = tuple(names)
        unknown = [n for n in names if n not in SPECS]
        if unknown:
            raise ValueError(f"unknown micromachines {unknown}; known: {sorted(SPECS)}")
        if len(set(names)) != len(names):
            raise ValueError(f"a machine is listed twice: {list(names)}")
        with self._lock:
            nets = {n: self._machine(n) for n in names}  # build first, so a failed build leaves the current set attached
            if self._implants is not None:
                self._implants.detach()
                self._implants = None
            if nets:
                self._implants = ImplantSet(self.model, nets)
            self._init_kwargs["implants"] = list(names)

    def _machine(self, name: str):
        if name not in self._machines:
            veto = self._veto if name in self.veto_machines else None
            self._machines[name] = build_machine(self.model, self.tokenizer, name, gain=self.gain, veto=veto, zero_os=self.zero_os,
                                                 host_key=self.host_key, cache_dir=self.cache_dir)
        return self._machines[name]

    # --- frozen host ----------------------------------------------------------------
    def _apply(self, edits) -> None:
        if edits:
            raise ValueError("ImplantBackend keeps the host frozen: it attaches implants and does not take weight edits")

    def editable_names(self) -> list[str]:
        return []

    # --- generation -----------------------------------------------------------------
    def lm(self):
        if self._lm is None:
            import dspy

            short = Path(self.model_id).name if Path(self.model_id).is_dir() else self.model_id
            self._lm = dspy.LM(f"implant/{short}", engine=ImplantEngine(self), cache=False, temperature=self.temperature, max_tokens=self.max_tokens)
        return self._lm

    def generate(self, prompt: str, *, max_tokens=None, temperature=None, top_p=None, top_k=None, seed=None, stop=()) -> ImplantCall:
        # HFBackend.generate, plus the implants' record. The hooks drive the implants inside model.generate, so with no
        # implants attached this is the same model.generate call with the same arguments.
        max_tokens = max_tokens or self.max_tokens
        temperature = self.temperature if temperature is None else temperature
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else next(iter(self._eos), 0)
        kw = dict(max_new_tokens=max_tokens, pad_token_id=pad, **self.generation_kwargs)
        if temperature and temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=self.top_p if top_p is None else top_p, top_k=self.top_k if top_k is None else top_k)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        s = self._next_seed(seed)
        n_prompt = int(enc["input_ids"].shape[1])
        with self._lock:
            if s is not None:
                torch.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(s)
            recording = self._implants.recording(n_prompt) if self._implants is not None else contextlib.nullcontext([])
            with torch.no_grad(), recording as fires:
                out = self.model.generate(**enc, **kw)
        new = out[0, n_prompt:].tolist()
        while new and new[-1] == pad and pad not in self._eos:
            new.pop()
        ended = bool(new) and new[-1] in self._eos
        finish = "length" if len(new) >= max_tokens and not ended else "stop"
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        for st in stop or ():
            i = text.find(st)
            if i >= 0:
                text, finish = text[:i], "stop"
        writes = tuple(ImplantWrite(f.offset, f.machine, f.symbol, new[f.offset], self.tokenizer.decode([new[f.offset]]))
                       for f in fires if f.row == 0 and f.offset < len(new))
        call = ImplantCall(prompt=prompt, completion=text, finish_reason=finish, input_tokens=n_prompt, output_tokens=len(new), writes=writes)
        self._record(call)
        return call

    def teacher_forced(self, texts, **kwargs):
        with self._lock:
            return super().teacher_forced(texts, **kwargs)

    def pooled_activations(self, pairs, **kwargs):
        with self._lock:
            return super().pooled_activations(pairs, **kwargs)


class ImplantEngine(BackendEngine):
    backend_class = ImplantBackend
