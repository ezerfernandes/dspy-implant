"""ImplantBackend: dspy-wsp's HFBackend with weight-space micromachines hooked into decoding.

The host model is frozen. Implants are attached with forward pre-hooks (see `dspy_implant.implants`), so the rest of
dspy-wsp keeps working unchanged: `lm()` through a BackendEngine, `render_chat`, `record_calls`, `seed` and
`teacher_forced` (teacher-forced reads see the implants' writes too). Each LM call is recorded as an `ImplantCall`,
which lists the completion tokens the implants wrote.

With `batch_size > 1`, greedy calls made concurrently from several threads (DSPy's Evaluate, GEPA, or a harness that
submits a pass's items at once) are decoded together in left-padded batches, the way dspy-wsp's MLXBackend batches
them. Each implant reads its own row's unpadded tokens. Sampled calls run one at a time, so a seed fixes an answer
regardless of what else is running.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from dspy_wsp.backends.base import BackendEngine, LMCall
from dspy_wsp.backends.hf import HFBackend

from dspy_implant.implants import DEFAULT_GAIN, ImplantSet, build_machine, default_cache_dir, host_fingerprint
from dspy_implant.registry import resolve_machines

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    import dspy
    import numpy as np
    from micromachines import Micromachine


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
    """An LMCall plus the tokens the implants wrote, and (for `sample` rollouts only) the generated token ids that RL trains on."""

    writes: tuple[ImplantWrite, ...] = ()
    token_ids: tuple[int, ...] = ()

    @property
    def fired(self) -> bool:
        """Whether an implant wrote any of the completion tokens."""
        return bool(self.writes)


def _load_veto(veto: str | Path | torch.Tensor | None) -> torch.Tensor | None:
    if veto is None or isinstance(veto, torch.Tensor):
        return veto
    return torch.load(veto, map_location="cpu")["v"]  # the file micromachines scripts/solve_veto.py writes


class ImplantBackend(HFBackend):
    """A frozen Hugging Face student with micromachines attached.

    Args:
        model: a Hugging Face model id or local folder (see HFBackend).
        implants: names of micromachines specs to attach (`micromachines.SPECS`), at most one per family, or "all" for
            every family's default (see `dspy_implant.registry`).
        veto: the end-of-number veto direction for the machines in `veto_machines`. "auto" (default) loads the one
            cached for this host, or solves it once on GSM8K when such a machine is first attached (see
            `dspy_implant.veto`); a tensor or a path to a file from micromachines `scripts/solve_veto.py` uses that one;
            None attaches those machines without a veto.
        veto_machines: machines that get the veto (default `micromachines.VETO_MACHINES`).
        zero_os: with the veto, also remove the machine's write after '=' so the host writes the space itself
            (micromachines' default). False (here the default) keeps it: the machine writes the space and also fires
            on 'a*b=' (spike notes, Q2).
        gain: write gain of every machine.
        cache_dir: where solved write directions are cached. None uses $DSPY_IMPLANT_CACHE or
            ~/.cache/dspy-implant; False disables the disk cache.
        batch_size: how many concurrent greedy calls decode together (1 = one at a time, as HFBackend). Run this many
            programs at once to fill the batches (`concurrency` is set to it).
        batch_wait: seconds a batch waits for more calls before it starts.
        chat_template_kwargs: defaults to {"enable_thinking": False}.
        dtype: defaults to "float32", not HFBackend's "auto" (bfloat16 for Qwen3-0.6B): every implant and bit-identity
            check was verified in fp32. "bfloat16" is faster on a GPU but unverified for implants.
        host_adapter: a folder with a host trained by RL (`ImplantOptimizer(freeze_host=False)`): a peft LoRA adapter,
            or trained tensors (`dspy_implant.rl.host`). It is applied to the base model before the implants are built,
            and a saved program records it. Needs the `rl` extra for a LoRA adapter.
        gate: a call gate file (`dspy_implant.gate.CallGate.save`) or a CallGate: it decides, from the host's hidden
            state, whether an implant may start writing (see `set_gate`). A saved program records the file.
        **kwargs: the other HFBackend arguments (device, max_tokens, temperature, ...).

    """

    def __init__(self, model: str, *, implants: str | Iterable[str] = (), veto: str | Path | torch.Tensor | None = "auto",
                 veto_machines: Iterable[str] | None = None, zero_os: bool = False, gain: float = DEFAULT_GAIN,
                 cache_dir: str | Path | Literal[False] | None = None, batch_size: int = 1, batch_wait: float = 0.05,
                 chat_template_kwargs: dict | None = None, host_adapter: str | Path | None = None, gate: Any = None, **kwargs: Any) -> None:
        """Load the host with HFBackend, freeze its weights and attach `implants` (the class docstring lists the arguments)."""
        kwargs.setdefault("dtype", "float32")
        super().__init__(model, chat_template_kwargs={"enable_thinking": False} if chat_template_kwargs is None else chat_template_kwargs, **kwargs)
        from micromachines import VETO_MACHINES

        self.host_adapter = None if host_adapter is None else str(host_adapter)
        if self.host_adapter is not None:  # before the implants: their write directions are solved against this host
            from dspy_implant.rl.host import apply_host_adapter

            self.model = apply_host_adapter(self.model, self.host_adapter)
        for p in self.model.parameters():
            p.requires_grad_(requires_grad=False)
        # The implants' decode state lives in shared hooks, so forward passes must not interleave. DSPy runs LM calls on
        # several threads (Evaluate, GEPA); this lock serializes them.
        self._lock = threading.RLock()
        self.veto_machines = tuple(VETO_MACHINES if veto_machines is None else veto_machines)
        self.zero_os = zero_os
        self.gain = gain
        self.cache_dir = None if cache_dir is False else Path(cache_dir) if cache_dir else default_cache_dir()
        self._veto_auto = isinstance(veto, str) and veto == "auto"
        self._veto = None if self._veto_auto else _load_veto(veto)
        self._veto_unsaveable = isinstance(veto, torch.Tensor)  # a saved program could not rebuild it
        self._host_key: str | None = None
        self._cache_key: str | None = None
        if self.host_adapter is not None:  # a trained host keeps its training's veto and write-direction caches
            from dspy_implant.rl.host import trained_host_info

            info = trained_host_info(self.host_adapter)
            self._cache_key = info.get("base_cache_key")
            if self._veto_auto and info.get("veto") is not None:
                self._veto = _load_veto(info["veto"])
        self._machines: dict[str, torch.nn.Module] = {}
        self._implants: ImplantSet | None = None
        self._gate: Any = None
        self._gate_unsaveable = False
        self.batch_size = max(1, int(batch_size))
        self.concurrency = self.batch_size
        self.batch_wait = float(batch_wait)
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._init_kwargs.update(veto=veto if isinstance(veto, str) else None, veto_machines=list(self.veto_machines), zero_os=zero_os, gain=gain,
                                 cache_dir=cache_dir if cache_dir in (None, False) else str(cache_dir), batch_size=self.batch_size,
                                 batch_wait=self.batch_wait, host_adapter=self.host_adapter, gate=None)
        self.set_gate(gate)
        self.set_implants(implants)

    # --- implants -------------------------------------------------------------------
    @property
    def implants(self) -> tuple[str, ...]:
        """The names of the attached machines."""
        return self._implants.names if self._implants is not None else ()

    @property
    def host_key(self) -> str:
        """Identifies the host's weights: model id, revision, a digest of `host_adapter` (when set) and the weight fingerprint.

        Without a host adapter it equals `cache_key`.
        """
        if self._host_key is None:
            adapter = ""
            if self.host_adapter is not None:
                from dspy_implant.rl.host import adapter_digest

                adapter = f"+{adapter_digest(self.host_adapter)}"
            self._host_key = f"{self.model_id}@{self.revision or 'main'}{adapter}:{host_fingerprint(self.model)}"
        return self._host_key

    @property
    def cache_key(self) -> str:
        """The key the implants' write directions and the auto veto are cached under (model id, revision, fingerprint).

        The write directions depend only on the final norm and the LM head, which the fingerprint covers. A host trained
        by RL uses its base host's key (recorded in its folder), so it runs with the write directions and veto it was
        trained and evaluated with, whatever its mode.
        """
        if self._cache_key is None:
            self._cache_key = f"{self.model_id}@{self.revision or 'main'}:{host_fingerprint(self.model)}"
        return self._cache_key

    def set_implants(self, names: str | Iterable[str]) -> None:
        """Attach exactly the machines `names` (a list, or "all"), detaching the others.

        Built machines are cached by name. Raises ValueError for an unknown name or two machines of one family
        (`registry.resolve_machines`).
        """
        names = resolve_machines(names)
        with self._lock:
            nets = {n: self._machine(n) for n in names}  # build first, so a failed build leaves the current set attached
            if self._implants is not None:
                self._implants.detach()
                self._implants = None
            if nets:
                self._implants = ImplantSet(self.model, nets, gate=self._gate)
            self._init_kwargs["implants"] = list(names)

    @property
    def gate(self) -> Any:
        """The call gate deciding when the attached implants may write (None: they always may)."""
        return self._gate

    def set_gate(self, gate: Any) -> None:
        """Use `gate` (a `dspy_implant.gate.CallGate`, a path to a saved one, or None) for the attached implants and later ones.

        A saved program records the gate's file: a gate loaded from (or saved to) a file, or a path. A gate with no file
        cannot be saved with a program. Raises ValueError for a gate bound to another host (its `host_key`): its probes
        read that host's hidden states.
        """
        if gate is not None and not callable(gate):
            from dspy_implant.gate import CallGate

            gate = CallGate.load(gate)
        bound = getattr(gate, "host_key", None)
        if bound is not None and bound != self.host_key:
            msg = f"this call gate was fit on host {bound!r}, but this backend runs {self.host_key!r}: its probes read that host's states"
            raise ValueError(msg)
        with self._lock:
            self._gate = gate
            if self._implants is not None:
                self._implants.gate = gate
            path = getattr(gate, "path", None)
            self._init_kwargs["gate"] = None if path is None else str(path)
            self._gate_unsaveable = gate is not None and path is None

    def _machine(self, name: str) -> Micromachine:
        if name not in self._machines:
            if name in self.veto_machines and self._veto is None and self._veto_auto:
                self._veto = self._auto_veto()
            veto = self._veto if name in self.veto_machines else None
            self._machines[name] = build_machine(self.model, self.tokenizer, name, gain=self.gain, veto=veto, zero_os=self.zero_os,
                                                 host_key=self.cache_key, cache_dir=self.cache_dir)
        return self._machines[name]

    def _auto_veto(self) -> torch.Tensor:
        """Return the cached (or freshly solved) veto for this host.

        The fit reads the host's own residual stream, so any attached implants are detached while it runs.
        """
        from dspy_implant.veto import load_or_solve_veto

        current = self._implants
        if current is not None:
            current.detach()
        try:
            return load_or_solve_veto(self.model, self.tokenizer, host_key=self.cache_key, cache_dir=self.cache_dir)
        finally:
            if current is not None:
                self._implants = ImplantSet(self.model, current.nets, gate=current.gate)

    # --- frozen host ----------------------------------------------------------------
    def _apply(self, edits: Mapping[str, np.ndarray]) -> None:
        if edits:
            msg = "ImplantBackend keeps the host frozen: it attaches implants and does not take weight edits"
            raise ValueError(msg)

    def editable_names(self) -> list[str]:
        """Return no tensor names: the host stays frozen and takes no weight edits."""
        return []

    # --- generation -----------------------------------------------------------------
    def lm(self) -> dspy.LM:
        """Return the dspy.LM whose calls run on this backend through an ImplantEngine (built once, with cache=False)."""
        if self._lm is None:
            import dspy

            short = Path(self.model_id).name if Path(self.model_id).is_dir() else self.model_id
            self._lm = dspy.LM(f"implant/{short}", engine=ImplantEngine(self), cache=False, temperature=self.temperature, max_tokens=self.max_tokens)
        return self._lm

    def generate(self, prompt: str, *, max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
                 top_k: int | None = None, seed: int | None = None, stop: Sequence[str] | None = ()) -> ImplantCall:
        """Complete one rendered prompt with the implants attached, and record the call.

        Sampled calls run one at a time with their seed; with `batch_size > 1`, greedy calls decode in a batch with
        concurrent ones.
        """
        max_tokens = max_tokens or self.max_tokens
        temperature = self.temperature if temperature is None else temperature
        s = self._next_seed(seed)  # per thread, as HFBackend (greedy calls ignore it)
        if temperature and temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": self.top_p if top_p is None else top_p,
                        "top_k": self.top_k if top_k is None else top_k}
            call = self._generate_rows([prompt], [max_tokens], [stop], sampling, seed=s)[0]
        elif self.batch_size > 1:
            call = self._submit(prompt, max_tokens, stop)
        else:
            call = self._generate_rows([prompt], [max_tokens], [stop], _GREEDY, seed=s)[0]
        self._record(call)
        return call

    def generate_batch(self, prompts: Sequence[str], *, max_tokens: int | None = None, stop: Sequence[str] | None = ()) -> list[ImplantCall]:
        """Greedy-decode `prompts` together in one left-padded batch (no recording; see `generate`)."""
        n = len(prompts)
        return self._generate_rows(list(prompts), [max_tokens or self.max_tokens] * n, [stop] * n, _GREEDY, seed=None)

    def sample(self, prompts: Sequence[str], *, n: int = 1, temperature: float | None = None, top_p: float | None = None,
               top_k: int | None = None, max_tokens: int | None = None, seed: int | None = None,
               batch_rows: int | None = None) -> list[list[ImplantCall]]:
        """Draw `n` completions for each of `prompts` (RL rollouts): one list of calls per prompt.

        The rows decode together in left-padded batches of up to `batch_rows` rows (default `batch_size`), with the
        attached implants driving and their writes recorded, as in `generate`. Batch k is seeded with `seed + k`, so a
        seed fixes every sample. Temperature 0 decodes greedily. Each call carries its `token_ids`; calls are not recorded.
        """
        temperature = self.temperature if temperature is None else temperature
        if temperature and temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": self.top_p if top_p is None else top_p,
                        "top_k": self.top_k if top_k is None else top_k}
        else:
            sampling = _GREEDY
        rows = [p for p in prompts for _ in range(n)]
        size, max_tokens = max(1, int(batch_rows or self.batch_size)), max_tokens or self.max_tokens
        calls: list[ImplantCall] = []
        for k, i in enumerate(range(0, len(rows), size)):
            chunk = rows[i : i + size]
            calls += self._generate_rows(chunk, [max_tokens] * len(chunk), [()] * len(chunk), sampling, seed=None if seed is None else seed + k,
                                         keep_ids=True)
        return [calls[j * n : (j + 1) * n] for j in range(len(prompts))]

    def _generate_rows(self, prompts: list[str], max_tokens: list[int], stops: list[Sequence[str] | None], sampling: dict[str, Any],
                       seed: int | None, *, keep_ids: bool = False) -> list[ImplantCall]:
        # HFBackend.generate for one or more rows, plus the implants' record. The hooks drive the implants inside
        # model.generate, so for one row with no implants this is HFBackend's model.generate call with the same arguments.
        n_rows = len(prompts)
        if n_rows == 1:
            enc = self.tokenizer(prompts[0], return_tensors="pt", add_special_tokens=False)
        else:
            enc = self.tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True, padding_side="left")
        enc = enc.to(self.device)
        prompt_len = int(enc["input_ids"].shape[1])  # the padded prompt length
        lens = enc["attention_mask"].sum(1).tolist() if n_rows > 1 else None
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else next(iter(self._eos), 0)
        kw = dict(max_new_tokens=max(max_tokens), pad_token_id=pad, **self.generation_kwargs, **sampling)
        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            recording = self._implants.recording(prompt_len, lens) if self._implants is not None else contextlib.nullcontext([])
            with torch.no_grad(), recording as fires:
                out = self.model.generate(**enc, **kw)
        calls = []
        for b in range(n_rows):
            new = out[b, prompt_len:].tolist()
            end = next((i + 1 for i, t in enumerate(new) if t in self._eos), len(new))  # a finished row is padded after its eos
            new = new[: min(end, max_tokens[b])]
            while new and new[-1] == pad and pad not in self._eos:
                new.pop()
            ended = bool(new) and new[-1] in self._eos
            finish = "length" if len(new) >= max_tokens[b] and not ended else "stop"
            text = self.tokenizer.decode(new, skip_special_tokens=True)
            for st in stops[b] or ():
                i = text.find(st)
                if i >= 0:
                    text, finish = text[:i], "stop"
            writes = tuple(ImplantWrite(f.offset, f.machine, f.symbol, new[f.offset], self.tokenizer.decode([new[f.offset]]))
                           for f in fires if f.row == b and f.offset < len(new))
            n_prompt = lens[b] if lens is not None else prompt_len
            calls.append(ImplantCall(prompt=prompts[b], completion=text, finish_reason=finish, input_tokens=n_prompt, output_tokens=len(new), writes=writes,
                                     token_ids=tuple(new) if keep_ids else ()))
        return calls

    # --- batching -------------------------------------------------------------------
    def _submit(self, prompt: str, max_tokens: int, stop: Sequence[str] | None) -> ImplantCall:
        fut: Future = Future()
        self._queue.put((prompt, max_tokens, tuple(stop or ()), fut))
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._serve, name="implant-batcher", daemon=True)
                self._worker.start()
        return fut.result()

    def _serve(self) -> None:
        """Collect up to `batch_size` queued greedy calls (waiting at most `batch_wait` for more), decode them together."""
        while True:
            jobs = [self._queue.get()]
            deadline = time.monotonic() + self.batch_wait
            while len(jobs) < self.batch_size:
                try:
                    jobs.append(self._queue.get(timeout=max(0.0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            try:
                calls = self._generate_rows([j[0] for j in jobs], [j[1] for j in jobs], [j[2] for j in jobs], _GREEDY, seed=None)
            except BaseException as e:  # noqa: BLE001 - every failure goes back to its callers
                for j in jobs:
                    j[3].set_exception(e)
                continue
            for j, call in zip(jobs, calls, strict=True):  # one call per job: _generate_rows returns a call per prompt
                j[3].set_result(call)

    # --- call recording ---------------------------------------------------------------
    @contextlib.contextmanager
    def record_calls(self) -> Iterator[list[LMCall]]:
        """Collect the LM calls this thread makes inside the block.

        Unlike WeightBackend's, blocks nest: an outer block (the harness's pass) and an inner one (feedback.RecordImplants
        around a program) both see every call.
        """
        calls: list[LMCall] = []
        stack = getattr(self._local, "call_stack", None)
        if stack is None:
            stack = self._local.call_stack = []
        stack.append(calls)
        try:
            yield calls
        finally:
            del stack[next(i for i in range(len(stack) - 1, -1, -1) if stack[i] is calls)]  # by identity: lists compare by value

    def _record(self, call: LMCall) -> None:
        for calls in getattr(self._local, "call_stack", None) or ():
            calls.append(call)

    def teacher_forced(self, texts: Sequence[str], **kwargs: Any) -> tuple[dict[str, np.ndarray], dict]:
        """Return HFBackend.teacher_forced for `texts`, holding the lock that serializes forward passes."""
        with self._lock:
            return super().teacher_forced(texts, **kwargs)

    def pooled_activations(self, pairs: Sequence[tuple[str, str]], **kwargs: Any) -> dict[str, np.ndarray]:
        """Return HFBackend.pooled_activations for `pairs`, holding the lock that serializes forward passes."""
        with self._lock:
            return super().pooled_activations(pairs, **kwargs)


_GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}


class ImplantEngine(BackendEngine):
    """The DSPy engine of an ImplantBackend's LM.

    A saved program stores the backend's constructor arguments (host, revision, device, dtype, chat template, implants,
    veto, ...); loading it with allow_unsafe_lm_state=True rebuilds the backend and its implants
    (BackendEngine.load_state, one shared backend per state).
    """

    backend_class = ImplantBackend

    def dump_state(self) -> dict:
        """Return the state DSPy saves for this LM (BackendEngine.dump_state).

        Raises ValueError when the backend got its veto as a tensor, or a call gate with no file, which a saved program
        cannot rebuild.
        """
        if getattr(self.backend, "_veto_unsaveable", False):
            msg = ("this ImplantBackend got its veto as a tensor, which a saved program cannot rebuild: pass veto='auto' "
                   "(the cached veto for the host) or a path to a saved veto file")
            raise ValueError(msg)
        if getattr(self.backend, "_gate_unsaveable", False):
            msg = "this ImplantBackend's call gate has no file, which a saved program cannot rebuild: save it first (CallGate.save)"
            raise ValueError(msg)
        return super().dump_state()
