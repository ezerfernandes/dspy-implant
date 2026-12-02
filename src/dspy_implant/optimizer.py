"""ImplantOptimizer: attach library micromachines to a frozen student and optimize the prompt so it writes their triggers.

Algorithm (v0.1; the reasons are in the v0.1 epic):
1. Baseline: score the original program on the holdout with no implants.
2. Attach the candidate pool, one machine per family (registry). A silent implant adds exactly zero, so it costs nothing.
3. GEPA optimizes the program's instructions with the pool attached: practice set as GEPA's trainset, holdout as its
   valset, the implant-aware feedback metric, the writer LM as the reflection LM.
4. Prune by leave-one-out on the holdout with the optimized prompt: drop each implant whose removal does not lower the
   score, keep at most `max_implants` ranked by contribution. An implant that never fired on the holdout is dropped
   without a pass: removing a silent implant cannot change any output.
4b. With freeze_host=False (v0.3, `dspy_implant.rl.phase`): RL on the host on the practice set, with the kept implants
   attached, plus "RL alone" (no implants) from the same base host for the paired comparison.
5. Final check on the hidden valset: paired original (original prompt, no implants) vs compiled, same seeds. If passes
   are left, also a prompt-only arm (optimized prompt, no implants) and an implants-only arm (original prompt, kept
   implants); with a writer-built machine kept (4c), before those two a library-only arm (step 4's program and
   implants), paired with the compiled program in the writer report; with RL, the RL-alone, frozen-host and
   implants-off arms before all of them.

Budget: `max_passes` counts the harness's scoring passes (step 1, the pool pass and the ablations of step 4, and the
optional arms of step 5); the final check itself is free, as in WeightSpace. GEPA's metric calls are budgeted separately
by GEPA itself: `gepa_kwargs` may set `auto`, `max_full_evals` or `max_metric_calls`; by default
`max_metric_calls = 4 * (len(practice) + len(holdout))`, about four full passes over the data. The report records how
many GEPA used.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, override

import dspy
from dspy.teleprompt.teleprompt import Teleprompter
from dspy_wsp.forward import copy_program

from dspy_implant.feedback import ImplantFeedback, RecordImplants
from dspy_implant.harness import BudgetExhausted, Harness
from dspy_implant.registry import resolve_machines

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from dspy_implant.backend import ImplantBackend

logger = logging.getLogger(__name__)

GEPA_BUDGET_KEYS = ("auto", "max_full_evals", "max_metric_calls")


class ImplantProgram(RecordImplants):
    """A program running on an ImplantBackend.

    Every call uses `adapter` (DSPy 3.5's own default is XMLAdapter; the implants' triggers were worked out for
    ChatAdapter) and records the implants' writes on its prediction. With `implants` set (a compiled program), the call
    first makes sure exactly those machines are attached; with None (during optimization) it leaves the backend's
    attached set alone.
    """

    def __init__(self, program: dspy.Module, backend: ImplantBackend, *, adapter: dspy.Adapter | None = None,
                 implants: Iterable[str] | None = None) -> None:
        """Wrap `program` running on `backend`, with `adapter` (default dspy.ChatAdapter()) and, if given, `implants`."""
        super().__init__(program, backend)
        self._adapter = adapter if adapter is not None else dspy.ChatAdapter()
        self.implants = None if implants is None else tuple(implants)

    # --- saving -----------------------------------------------------------------------
    @override
    def dump_state(self, json_mode: bool = True) -> dict[str, Any]:
        """Return the student program's own state plus an `implant` block.

        The state is the student program's own (so a plain `program.load(path, allow_unsafe_lm_state=True)` works too),
        with the LM's backend recorded with this program's implants, plus an `implant` block: the implants, host and
        revision, chat template kwargs, veto (and its cache path), adapter and manifest.
        """
        state = self.program.dump_state(json_mode=json_mode)
        if self.implants is not None:
            for backend_state in _backend_states(state):
                backend_state["implants"] = list(self.implants)
        b = self._backend
        veto_cache = None
        if getattr(b, "_veto_auto", False) and getattr(b, "cache_dir", None) is not None:
            from dspy_implant.veto import veto_path

            path = veto_path(b.cache_dir, getattr(b, "cache_key", b.host_key))
            veto_cache = str(path) if path.exists() else None
        state["implant"] = {
            "implants": None if self.implants is None else list(self.implants),
            "host": getattr(b, "model_id", None), "revision": getattr(b, "revision", None),
            "chat_template_kwargs": getattr(b, "chat_template_kwargs", None),
            "veto": (b.init_kwargs() or {}).get("veto") if hasattr(b, "init_kwargs") else None, "veto_cache": veto_cache,
            "adapter": type(self._adapter).__name__, "manifest": getattr(self, "implant_manifest", None),
        }
        from dspy_implant.writer_phase import saved_machines

        writer_machines = saved_machines(self.implants or ())
        if writer_machines:  # v0.2: the writer-built machines travel with the program, as data
            state["implant"]["writer_machines"] = writer_machines
        return state

    @override
    def load_state(self, state: dict[str, Any], *, allow_unsafe_lm_state: bool = False) -> Self:
        """Load a saved ImplantProgram (or plain program) state: rebuilds the backend through the LM state and re-binds it."""
        from dspy_implant.writer_phase import install_saved

        info = state.get("implant") or {}
        install_saved(info.get("writer_machines"), allow_unsafe_lm_state=allow_unsafe_lm_state)  # before the backend attaches them
        self.program.load_state({k: v for k, v in state.items() if k not in ("implant", "metadata")}, allow_unsafe_lm_state=allow_unsafe_lm_state)
        if info.get("implants") is not None:
            self.implants = tuple(info["implants"])
        if info.get("adapter"):
            self._adapter = adapter_from_name(info["adapter"])
        backend = _program_backend(self.program)
        if backend is not None:
            self._backend = backend
        if info.get("manifest") is not None:
            self.implant_manifest = info["manifest"]
        return self

    @override
    def forward(self, **kwargs: Any) -> Any:
        """Run the program with `adapter`, first attaching this program's implants (when set) if the backend holds others."""
        if self.implants is not None and tuple(self._backend.implants) != self.implants:
            self._backend.set_implants(self.implants)
        with dspy.context(adapter=self._adapter):
            return super().forward(**kwargs)


ADAPTERS = ("ChatAdapter", "JSONAdapter", "XMLAdapter")


def adapter_from_name(name: str) -> dspy.Adapter:
    """Return the DSPy adapter a saved program names.

    Only known adapters: a saved file must not choose what gets called.
    """
    if name not in ADAPTERS:
        msg = f"unknown adapter {name!r} in the saved program; expected one of {', '.join(ADAPTERS)}"
        raise ValueError(msg)
    return getattr(dspy, name)()


def _backend_states(state: object) -> Iterator[dict[str, Any]]:
    """Every ImplantBackend's constructor arguments inside a dumped program state (a Predict dumps flat, a Module by name)."""
    if isinstance(state, dict):
        engine = state.get("engine")
        if isinstance(engine, dict) and str(engine.get("class", "")).endswith(":ImplantEngine"):
            backend = engine.get("state", {}).get("backend")
            if isinstance(backend, dict):
                yield backend
        for value in state.values():
            yield from _backend_states(value)


def _program_backend(program: dspy.Module) -> ImplantBackend | None:
    for _, p in program.named_predictors():
        engine = getattr(getattr(p, "lm", None), "engine", None)
        if engine is not None and hasattr(engine, "backend") and hasattr(engine.backend, "set_implants"):
            return engine.backend
    return None


def load_compiled(path: str | Path, program: dspy.Module, *, allow_unsafe_lm_state: bool = True, **backend_overrides: Any) -> ImplantProgram:
    """Load a program saved with `compiled.save(path)` into `program` and return it as an ImplantProgram.

    `program` is a fresh copy of the student, e.g. dspy.ChainOfThought("question -> answer"). The backend is rebuilt
    from the saved state (host, revision, chat template, implants, veto), the saved adapter is used, and the implants
    are attached. `backend_overrides` replace saved backend arguments before it is built, e.g. device="cuda" for a
    program saved on a CPU machine. allow_unsafe_lm_state=True is required to rebuild a custom engine; load only files
    you trust.
    """
    import orjson

    from dspy_implant.writer_phase import install_saved

    state = orjson.loads(Path(path).read_bytes())
    install_saved((state.get("implant") or {}).get("writer_machines"), allow_unsafe_lm_state=allow_unsafe_lm_state)
    for backend_state in _backend_states(state) if backend_overrides else ():
        backend_state.update(backend_overrides)
    program.load_state({k: v for k, v in state.items() if k not in ("implant", "metadata")}, allow_unsafe_lm_state=allow_unsafe_lm_state)
    backend = _program_backend(program)
    if backend is None:
        msg = f"{path} does not hold an ImplantBackend LM: was it saved from a compiled ImplantProgram?"
        raise ValueError(msg)
    info = state.get("implant") or {}
    compiled = ImplantProgram(program, backend, adapter=adapter_from_name(info.get("adapter") or "ChatAdapter"),
                              implants=info.get("implants") if info.get("implants") is not None else backend.implants)
    compiled.implant_manifest = info.get("manifest")
    compiled._compiled = True  # noqa: SLF001 - DSPy's own compiled flag, set as DSPy's optimizers set it
    return compiled


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in ("dspy-implant", "dspy", "dspy-wsp", "gepa", "micromachines", "torch", "transformers"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    with contextlib.suppress(Exception):  # best effort: micromachines is installed from git; record the commit
        direct = importlib.metadata.distribution("micromachines").read_text("direct_url.json")
        if direct:
            out["micromachines_commit"] = json.loads(direct).get("vcs_info", {}).get("commit_id")
    return out


def _instructions(program: dspy.Module) -> dict[str, str]:
    return {name: p.signature.instructions for name, p in program.named_predictors()}


class ImplantOptimizer(Teleprompter):
    """Attach weight-space micromachines to a frozen student LM and optimize the prompt to trigger them.

    Args:
        metric: metric(example, prediction[, trace]) -> number | bool | dspy.Prediction(score=, feedback=).
        writer_lm: the reflection LM for GEPA (a strong LM).
        student_model: a Hugging Face model id, or an ImplantBackend. An id gets ImplantBackend(id, temperature=0.0,
            batch_size=8, **backend_kwargs): greedy decoding, batched passes.
        machines: "all" (every family's default) or a list of machine names (at most one per family).
        max_implants: how many implants the compiled program may keep.
        max_passes: the harness's scoring-pass budget (see the module docstring).
        holdout, holdout_key: the share or count of trainset items held out for GEPA's valset and for pruning.
        run_dir, seed: the run folder (default implant_runs/<timestamp>) and the base seed.
        fallback_if_worse: return the original program if the final check shows a loss.
        gepa_kwargs: extra dspy.GEPA arguments (e.g. max_metric_calls, reflection_minibatch_size).
        freeze_host: True (default) keeps the host frozen. False adds RL on the host after pruning (v0.3,
            `dspy_implant.rl.phase`): `rl_steps` Dr.GRPO updates with the kept implants attached, plus "RL alone"
            (no implants) for the paired comparison; the compiled program keeps the trained host. Needs the `rl` extra
            for LoRA (the default).
        rl_steps, rl_kwargs: the RL phase's updates and settings (`dspy_implant.rl.grpo.RLConfig`).
        allow_new_machines: after pruning, give the writer LM a session to build new machines for the failures that remain
            (v0.2, `dspy_implant.writer_phase`); verified machines join the pool, then GEPA and pruning run again.
        max_new_machines, max_code_runs, sandbox: how many new machines may join, the writer's Python runs, and its
            kernel's sandbox ("auto" refuses to run without bubblewrap; "none" runs the writer's code unsandboxed).
        writer_kwargs: more writer-phase settings: the session's forward passes (`max_passes`), the hard cap on writer
            calls (`max_turns`, default 2 x (passes + code runs)), kernel limits, `gepa_metric_calls` for the second GEPA
            and a `task_description` (`writer_phase.WriterSettings.from_kwargs`).
        adapter: the DSPy adapter the student runs with (default dspy.ChatAdapter()).
        backend_kwargs: extra ImplantBackend arguments when student_model is an id.

    """

    def __init__(self, metric: Callable[..., Any], *, writer_lm: dspy.LM | None = None,  # noqa: PLR0913 - the epic's API plus v0.3's rl_steps/rl_kwargs
                 student_model: str | ImplantBackend = "Qwen/Qwen3-0.6B", machines: str | Iterable[str] = "all", max_implants: int = 5,
                 max_passes: int = 30, holdout: float = 0.25, holdout_key: Callable[[dspy.Example], Any] | None = None,
                 run_dir: str | Path | None = None, seed: int = 0, fallback_if_worse: bool = False, gepa_kwargs: Mapping[str, Any] | None = None,
                 freeze_host: bool = True, rl_steps: int = 0, rl_kwargs: Mapping[str, Any] | None = None, adapter: dspy.Adapter | None = None,
                 backend_kwargs: Mapping[str, Any] | None = None, allow_new_machines: bool = False, max_new_machines: int = 2,
                 max_code_runs: int = 200, sandbox: str = "auto", writer_kwargs: Mapping[str, Any] | None = None) -> None:
        """Check the settings and resolve `machines` into the candidate pool; the arguments are described on the class."""
        super().__init__()
        self.freeze_host = freeze_host
        self.rl_config = None
        if freeze_host and (rl_steps or rl_kwargs):
            msg = "rl_steps and rl_kwargs train the host: they need freeze_host=False"
            raise ValueError(msg)
        if not freeze_host:
            if rl_steps < 1:
                msg = "freeze_host=False trains the host with RL: give it rl_steps >= 1"
                raise ValueError(msg)
            from dspy_implant.rl.grpo import RLConfig

            self.rl_config = RLConfig.from_kwargs(rl_steps, rl_kwargs)
        if not holdout:
            msg = "ImplantOptimizer needs a holdout: GEPA selects prompts and pruning scores implants on it"
            raise ValueError(msg)
        self.metric = metric
        self.writer_lm = writer_lm
        self.student_model = student_model
        self.pool = resolve_machines(machines)
        self.max_implants = max_implants
        self.max_passes = max_passes
        self.holdout = holdout
        self.holdout_key = holdout_key
        self.run_dir = run_dir
        self.seed = seed
        self.fallback_if_worse = fallback_if_worse
        self.gepa_kwargs = dict(gepa_kwargs or {})
        self.adapter = adapter if adapter is not None else dspy.ChatAdapter()
        self.backend_kwargs = dict(backend_kwargs or {})
        self._backend = None
        self.writer_settings = None
        if allow_new_machines:
            if writer_lm is None:
                msg = "allow_new_machines needs writer_lm: the writer LM builds the machines"
                raise ValueError(msg)
            from dspy_implant.writer_phase import WriterSettings

            self.writer_settings = WriterSettings.from_kwargs(max_new_machines=max_new_machines, max_code_runs=max_code_runs, sandbox=sandbox,
                                                              writer_kwargs=writer_kwargs)

    @property
    def backend(self) -> ImplantBackend:
        """The student's ImplantBackend: `student_model` itself if it is one, else built from the id on first use."""
        if self._backend is None:
            if hasattr(self.student_model, "set_implants"):
                self._backend = self.student_model
            else:
                from dspy_implant.backend import ImplantBackend

                self._backend = ImplantBackend(self.student_model, **{"temperature": 0.0, "batch_size": 8, **self.backend_kwargs})
        return self._backend

    @override
    def compile(self, student: dspy.Module, *, trainset: list[dspy.Example], teacher: dspy.Module | None = None,
                valset: list[dspy.Example] | None = None, **kwargs: Any) -> ImplantProgram:
        """Compile `student`: baseline, pool, GEPA, pruning (then the writer phase, with allow_new_machines) and the final check.

        `teacher` and any other keyword arguments are ignored. Returns an ImplantProgram with the kept implants, its
        `implant_report` and `implant_manifest`.
        """
        if teacher is not None:
            logger.warning("ImplantOptimizer ignores `teacher`")
        if self.writer_lm is None and "instruction_proposer" not in self.gepa_kwargs:
            msg = "ImplantOptimizer needs writer_lm: GEPA uses it as the reflection LM"
            raise ValueError(msg)
        backend = self.backend
        h = Harness(backend, self.metric, trainset, valset=valset, holdout=self.holdout, holdout_key=self.holdout_key, max_passes=self.max_passes,
                    run_dir=self.run_dir, seed=self.seed, adapter=self.adapter)
        original = ImplantProgram(copy_program(student, backend.lm()), backend, adapter=self.adapter)
        report: dict[str, Any] = {"pool": list(self.pool), "max_implants": self.max_implants}

        # 1. baseline on the holdout, no implants
        baseline = h.score_pass(original, (), split="holdout", label="baseline")
        report["baseline"] = {"holdout_score": baseline.score, "pass": baseline.k}

        # 2. attach the pool; 3. GEPA on the instructions with the pool attached
        backend.set_implants(self.pool)
        optimized, report["gepa"] = self._gepa(original, h, backend)

        # 4. prune by leave-one-out on the holdout with the optimized prompt
        kept, report["pruning"] = self._prune(optimized, h)

        # 4c. allow_new_machines: the writer builds machines for the remaining failures; they join, GEPA and pruning run again (v0.2)
        optimized, kept, library_arm = self._writer_phase(h, backend, optimized, kept, report)

        # 4b. freeze_host=False: RL on the host with the kept implants attached, and RL alone for the comparison (v0.3)
        rl = None
        if not self.freeze_host:
            from dspy_implant.rl.phase import RLPhase

            rl = RLPhase(backend, h, optimized, kept, metric=self.metric, adapter=self.adapter, config=self.rl_config)
            rl.train()

        # 5. final check on the hidden valset
        compiled = ImplantProgram(optimized.program, backend, adapter=self.adapter, implants=kept)
        if h.valset:
            optional_arms = {"prompt_only": (optimized, ()), "implants_only": (original, kept)}
            # optional arms, one pass each; the library-only arm first among them, as the harness skips the arms past the budget
            arms = {**library_arm, **(optional_arms if h.budget.passes_left >= len(optional_arms) + len(library_arm) else {})}
            pair = ((original, ()), (compiled, kept))
            if rl is not None:  # every program on its own host version; the harness skips the arms past the budget
                *pair, arms = rl.final_check_programs(original, {**library_arm, **optional_arms})
            check = h.final_check(*pair, fallback_if_worse=self.fallback_if_worse, arms=arms)
            report["final_check"] = check
            if check["fallback"]:
                compiled = ImplantProgram(original.program, backend, adapter=self.adapter, implants=())
                kept = ()
        else:
            logger.warning("no valset: the compiled program is returned without the paired final check")
        if library_arm:
            from dspy_implant.writer_phase import paired_vs_library

            report["writer"]["vs_library_only"] = paired_vs_library(h.run_dir, report.get("final_check"))
        if rl is not None:  # keep the trained host (or the base host after a fallback) as the backend's host
            report["rl"] = rl.finish(report.get("final_check"))
        backend.set_implants(kept)
        compiled.implants = tuple(kept)

        manifest = self._manifest(backend, kept)
        report["implants"] = list(kept)
        report["instructions"] = _instructions(compiled.program)
        report["manifest"] = manifest
        full = h.write_report(report)
        compiled.implant_report = full
        compiled.implant_manifest = manifest
        compiled._compiled = True  # noqa: SLF001 - DSPy's own compiled flag, set as DSPy's optimizers set it
        return compiled

    # --- step 3 -----------------------------------------------------------------------
    def _gepa(self, program: ImplantProgram, h: Harness, backend: ImplantBackend,
              gepa_kwargs: Mapping[str, Any] | None = None) -> tuple[ImplantProgram, dict[str, Any]]:
        kwargs = dict(self.gepa_kwargs if gepa_kwargs is None else gepa_kwargs)
        if not any(kwargs.get(k) is not None for k in GEPA_BUDGET_KEYS):
            kwargs["max_metric_calls"] = 4 * (len(h.practice) + len(h.holdout))
        kwargs.setdefault("num_threads", max(1, int(getattr(backend, "concurrency", 1) or 1)))
        kwargs.setdefault("log_dir", str(h.run_dir / "gepa"))
        kwargs.setdefault("seed", self.seed)
        kwargs.setdefault("track_stats", True)
        feedback = ImplantFeedback(self.metric, attached=lambda: backend.implants)
        gepa = dspy.GEPA(metric=feedback, reflection_lm=self.writer_lm, **kwargs)
        before = _instructions(program.program)
        optimized = gepa.compile(program, trainset=list(h.practice.values()), valset=list(h.holdout.values()))
        info = {"budget": {k: kwargs.get(k) for k in GEPA_BUDGET_KEYS if kwargs.get(k) is not None}, "instructions_before": before,
                "instructions_after": _instructions(optimized.program)}
        details = getattr(optimized, "detailed_results", None)
        if details is not None:
            info["metric_calls_used"] = getattr(details, "total_metric_calls", None)
            info["candidates"] = len(getattr(details, "candidates", []) or [])
            scores = getattr(details, "val_aggregate_scores", None)
            info["best_holdout_score"] = max(scores) if scores else None
        logger.info("GEPA: %s", info)
        return optimized, info

    # --- step 4 -----------------------------------------------------------------------
    def _prune(self, optimized: ImplantProgram, h: Harness, pool: Iterable[str] | None = None) -> tuple[tuple[str, ...], dict[str, Any]]:
        pool = tuple(self.pool if pool is None else pool)
        info: dict[str, Any] = {"contributions": {}, "dropped": {}}
        try:
            full = h.score_pass(optimized, pool, split="holdout", label="pool")
        except BudgetExhausted:
            info["note"] = "no pass left to score the pool: no implant kept"
            h.write_selection({"implants": [], **info})
            return (), info
        info["pool_holdout_score"] = full.score
        fired = {w["machine"] for r in full.rows for c in r["calls"] for w in c.get("writes", ())}
        for m in pool:
            if m not in fired:
                info["dropped"][m] = "never fired on the holdout (a silent implant cannot change any output)"
        for m in [m for m in pool if m in fired]:
            try:
                without = h.score_pass(optimized, tuple(x for x in pool if x != m), split="holdout", label=f"without:{m}")
            except BudgetExhausted:
                info["contributions"][m] = None
                info["note"] = "the pass budget ran out during the ablation; implants not ablated are kept"
                continue
            info["contributions"][m] = full.score - without.score
            if info["contributions"][m] <= 0:
                info["dropped"][m] = f"removing it did not lower the holdout score ({without.score:.4f} vs {full.score:.4f})"
        ranked = sorted((m for m in pool if m in fired and m not in info["dropped"]), key=lambda m: -(info["contributions"][m] or 0.0))
        kept = tuple(ranked[: self.max_implants])
        for m in ranked[self.max_implants:]:
            info["dropped"][m] = f"beyond max_implants={self.max_implants}"
        h.write_selection({"implants": list(kept), **info})
        return kept, info

    # --- step 4c ----------------------------------------------------------------------
    def _writer_phase(self, h: Harness, backend: ImplantBackend, optimized: ImplantProgram, kept: tuple[str, ...],
                      report: dict[str, Any]) -> tuple[ImplantProgram, tuple[str, ...], dict[str, tuple[ImplantProgram, tuple[str, ...]]]]:
        """Run step 4c if allow_new_machines: return the program, its implants and the final check's library-only arm.

        The phase's report goes in report["writer"]. The arm is step 4's result, {} unless a writer-built machine was kept;
        without allow_new_machines, this returns step 4's result and no arm.
        """
        if self.writer_settings is None:
            return optimized, kept, {}
        from dspy_implant.writer_phase import WriterPhase, library_arm

        phase = WriterPhase(harness=h, backend=backend, metric=self.metric, writer_lm=self.writer_lm, settings=self.writer_settings,
                            gepa=lambda program, kwargs: self._gepa(program, h, backend, kwargs), gepa_kwargs=self.gepa_kwargs,
                            prune=lambda program, pool: self._prune(program, h, pool))
        program, implants, report["writer"] = phase.run(optimized, kept)
        return program, implants, library_arm(optimized, kept, report["writer"])

    # --- manifest ---------------------------------------------------------------------
    def _manifest(self, backend: ImplantBackend, kept: tuple[str, ...]) -> dict[str, Any]:
        return {
            "machines": list(kept),
            "pool": list(self.pool),
            "host": getattr(backend, "model_id", None),
            "revision": getattr(backend, "revision", None),
            "host_key": getattr(backend, "host_key", None),
            "host_adapter": getattr(backend, "host_adapter", None),
            "veto": {"machines": list(getattr(backend, "veto_machines", ())), "zero_os": getattr(backend, "zero_os", None)},
            "adapter": type(self.adapter).__name__,
            "versions": _versions(),
        }
