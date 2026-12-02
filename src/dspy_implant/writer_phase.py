"""Step 4c of ImplantOptimizer.compile, with allow_new_machines=True: the writer builds machines for the remaining failures.

After v0.1's GEPA and pruning (steps 3 and 4):
1. one practice pass with the optimized program and the kept implants finds the failures that remain;
2. the writer gets a machine-building session on them (`writer_session.run_machine_session`);
3. the machines it chose that passed verify (at most `max_new_machines`) join the pool. Each joins under a content name,
   `<name>_<first 8 hex of its fingerprint>`, so two compiles in one process never mix two machines that share a name;
4. a short GEPA runs again with the new pool attached, starting from the writer's suggested instructions if it gave any,
   and pruning runs again.

When a new machine is kept, the final check adds a `library_only` arm: step 4's program and library implants, the
result before the writer phase (`library_arm`). `paired_vs_library` pairs the compiled program with it on the hidden
valset, which measures what the writer-built machines add.

The machines travel as data: their spec and compiled circuit, never the writer's code. The run folder keeps each new
machine's folder (`run_dir/machines/<name>/`, with its source for the record), and `ImplantProgram.save` embeds the
spec and circuit of every writer-built machine it uses. Loading such a program installs them again and needs
`allow_unsafe_lm_state=True`, the flag DSPy uses for state that changes what the model computes.
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dspy_wsp import stats
from dspy_wsp.forward import ForwardTool, copy_program

from dspy_implant import machine_files as mf
from dspy_implant.harness import Z95
from dspy_implant.writer_prompts import describe_failures
from dspy_implant.writer_session import MachineChoice, SessionSettings, run_machine_session
from dspy_implant.writer_tool import Config, ImplantForwardTool

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from dspy_implant.harness import Harness

logger = logging.getLogger(__name__)

SAVED_FILES = ("spec.json", "circuit.npz")
MIN_PASSES = 2  # the failures pass and the second pruning's pool pass
LIBRARY_ARM = "library_only"  # the final check's arm for step 4's result: library machines and an optimized prompt


@dataclass
class WriterSettings:
    """The writer phase's settings: how many new machines may join, the session's budget, and the second GEPA's budget."""

    max_new_machines: int = 2
    session: SessionSettings = field(default_factory=SessionSettings)
    gepa_metric_calls: int | None = None  # the short second GEPA; default 2 x (practice + holdout)
    task_description: str | None = None

    @classmethod
    def from_kwargs(cls, *, max_new_machines: int, max_code_runs: int, sandbox: str, writer_kwargs: Mapping[str, Any] | None) -> WriterSettings:
        """Build the settings from ImplantOptimizer's arguments.

        `writer_kwargs` may set `gepa_metric_calls`, `task_description` and any SessionSettings field (max_passes,
        kernel_timeout, handoff_every, ...). The sandbox is checked now: sandbox="auto" refuses to run without one.
        """
        from dspy_wsp.kernel import find_sandbox

        if max_new_machines < 1:
            msg = "max_new_machines must be at least 1"
            raise ValueError(msg)
        find_sandbox(sandbox)
        extra = dict(writer_kwargs or {})
        own = {k: extra.pop(k) for k in ("gepa_metric_calls", "task_description") if k in extra}
        fields = set(SessionSettings.__dataclass_fields__)
        unknown = sorted(set(extra) - fields)
        if unknown:
            msg = f"unknown writer_kwargs {unknown}; they may be gepa_metric_calls, task_description or {sorted(fields - {'max_code_runs', 'sandbox'})}"
            raise ValueError(msg)
        session = SessionSettings(**{**extra, "max_code_runs": max_code_runs, "sandbox": sandbox})
        return cls(max_new_machines=max_new_machines, session=session, **own)


def content_name(name: str, fingerprint: str) -> str:
    """Return the name a verified machine joins the pool under: its own name plus 8 hex digits of its fingerprint."""
    return mf.check_name(f"{name[:31]}_{fingerprint[:8]}")


def register_trigger(name: str, description: str, instructions: str | Mapping[str, str] | None) -> None:
    """Describe a writer-built machine to GEPA's implant feedback, as the registry describes a library machine."""
    from micromachines import DESCRIPTION

    from dspy_implant.registry import TRIGGERS, Trigger

    DESCRIPTION[name] = description or "a machine built by the writer LM"
    text = f"Writer-built machine: {DESCRIPTION[name]}."
    if isinstance(instructions, str) and instructions.strip():
        text += f" The writer's instructions that make the host write its trigger: {instructions.strip()[:1500]}"
    TRIGGERS[name] = Trigger(text, example=None)


def adopt(choice: MachineChoice, max_new: int) -> list[tuple[str, mf.LoadedMachine]]:
    """Install the first `max_new` chosen machines under their content names. Returns (content name, machine) pairs."""
    out = []
    for name in choice.machines[:max_new]:
        m = choice.loaded[name]
        joined = content_name(name, m.fingerprint)
        mf.install(joined, m.data, m.stack1, m.stack2)
        register_trigger(joined, m.data.get("description", ""), choice.instructions)
        out.append((joined, m))
    return out


# --- saving with a program -------------------------------------------------------------------------------------------
def saved_machines(names: Iterable[str]) -> dict[str, Any]:
    """Return the writer-built machines among `names` as JSON-ready data: their spec and circuit files, base64-encoded."""
    from dspy_implant.registry import TRIGGERS

    out = {}
    for name in names:
        if name not in mf.INSTALLED or name not in mf.SPECS:  # library machines, and anything not installed as a writer-built one
            continue
        spec = mf.SPECS[name]
        data = mf.spec_data({k: v for k, v in spec.items() if k != "build"})
        stack1, stack2 = spec["build"]()
        files = mf.machine_bytes(name, data, stack1, stack2)
        trigger = TRIGGERS.get(name)
        out[name] = {"files": {f: base64.b64encode(files[f]).decode() for f in SAVED_FILES}, "trigger": trigger.text if trigger else None}
    return out


def install_saved(saved: Mapping[str, Any] | None, *, allow_unsafe_lm_state: bool) -> list[str]:
    """Install the writer-built machines a saved program holds (see `saved_machines`). Returns their names.

    They change what the host computes, so this needs allow_unsafe_lm_state=True. The machines are data (spec and circuit
    arrays, checked as the verifier's host side checks them); no code runs.
    """
    if not saved:
        return []
    if not allow_unsafe_lm_state:
        msg = (f"this program holds writer-built machines ({', '.join(sorted(saved))}); loading them changes what the host "
               "computes: pass allow_unsafe_lm_state=True (load only files you trust)")
        raise ValueError(msg)
    from micromachines import DESCRIPTION

    from dspy_implant.registry import TRIGGERS, Trigger

    for name, entry in saved.items():
        try:
            files = {f: base64.b64decode(entry["files"][f], validate=True) for f in SAVED_FILES}
        except (KeyError, TypeError, ValueError) as e:
            msg = f"the saved writer-built machine {name!r} is malformed: {e}"
            raise mf.MachineError(msg) from None
        m = mf.parse_machine(name, files)
        mf.install(name, m.data, m.stack1, m.stack2)
        DESCRIPTION[name] = m.data.get("description") or "a machine built by the writer LM"
        if entry.get("trigger"):
            TRIGGERS[name] = Trigger(entry["trigger"], example=None)
    return list(saved)


# --- the final check's library-only arm -----------------------------------------------------------------------------
def library_arm(program: Any, kept: Iterable[str], report: Mapping[str, Any]) -> dict[str, tuple[Any, tuple[str, ...]]]:
    """Return the final check's library-only arm, {LIBRARY_ARM: (program, kept)}, if the phase kept a new machine, else {}.

    `program` and `kept` are step 4's result (what `WriterPhase.run` started from) and `report` is the phase's report.
    When the phase left step 4's result in place, the arm would repeat the compiled program, so there is none.
    """
    if not set(report.get("new_machines") or ()) & set(report.get("kept") or ()):
        return {}
    return {LIBRARY_ARM: (program, tuple(kept))}


def paired_vs_library(run_dir: str | Path, check: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Pair the compiled program with the library-only arm on the hidden valset, from the final check's rows.

    Returns `dspy_wsp.stats.paired` (gain = compiled - library only) with its 95% CI, or None if the arm did not run.
    """
    if not check or LIBRARY_ARM not in check.get("arms", {}):
        return None
    scores = {}
    for which in ("compiled", LIBRARY_ARM):
        lines = (Path(run_dir) / "final_check" / f"{which}.jsonl").read_text().splitlines()
        scores[which] = ForwardTool._scores([json.loads(line) for line in lines if line.strip()])  # noqa: SLF001 - the harness's grouping
    p = stats.paired(scores[LIBRARY_ARM], scores["compiled"])
    p["ci95"] = [p["gain"] - Z95 * p["se"], p["gain"] + Z95 * p["se"]]
    return p


# --- step 4c ---------------------------------------------------------------------------------------------------------
class WriterPhase:
    """Run step 4c for an ImplantOptimizer.compile call (see the module docstring).

    `gepa(program, gepa_kwargs)` and `prune(program, pool)` are the optimizer's own steps 3 and 4.
    """

    def __init__(self, *, harness: Harness, backend: Any, metric: Any, writer_lm: Any, settings: WriterSettings,
                 gepa: Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]], gepa_kwargs: Mapping[str, Any],
                 prune: Callable[[Any, tuple[str, ...]], tuple[tuple[str, ...], dict[str, Any]]],
                 run_session: Callable[..., MachineChoice] | None = None) -> None:
        """Bind the phase to one compile run."""
        self.h = harness
        self.backend = backend
        self.metric = metric
        self.writer_lm = writer_lm
        self.settings = settings
        self.gepa = gepa
        self.gepa_kwargs = dict(gepa_kwargs)
        self.prune = prune
        self.run_session = run_session or run_machine_session

    def run(self, optimized: Any, kept: tuple[str, ...]) -> tuple[Any, tuple[str, ...], dict[str, Any]]:
        """Return (program, kept implants, report).

        The result is step 4's (`optimized`, `kept`) unless a new machine joins and survives the second pruning: when the
        phase cannot run (fewer than 2 passes left), when the session fails, when the writer chose no verified machine,
        when the second pruning could not score the pool, or when it kept none of the new machines.
        """
        h, report = self.h, {}
        if h.budget.passes_left < MIN_PASSES:
            report["note"] = (f"{h.budget.passes_left} scoring pass(es) left: the writer phase needs {MIN_PASSES} (the failures pass and the "
                              "second pruning's pool pass), so it was skipped and no writer call was made")
            return optimized, kept, report
        failures = h.score_pass(optimized, kept, split="practice", label="writer:failures")
        report["failures_pass"] = {"k": failures.k, "practice_score": failures.score}
        writer_dir = h.run_dir / "writer"
        try:
            try:
                choice = self.run_session(harness=h, best=Config(optimized, kept), metric=self.metric, writer_lm=self.writer_lm, writer_dir=writer_dir,
                                          failures=describe_failures(failures.rows, h.practice), settings=self.settings.session,
                                          task_description=self.settings.task_description)
            finally:
                self._forget_session_machines(writer_dir / "work" / "machines")
                self.backend.set_implants(kept)
        except Exception as e:  # a failed session (writer API, kernel) must not throw away the paid steps 1-4
            logger.exception("the writer session failed; keeping step 4's program and implants")
            report["error"] = f"{type(e).__name__}: {e}"
            report["note"] = f"the writer session failed: step 4's program and implants are kept (the session is in {writer_dir})"
            return optimized, kept, report
        new = adopt(choice, self.settings.max_new_machines)
        report["session"] = {"chosen": choice.machines, "rejected": choice.rejected, "instructions": choice.instructions, "notes": choice.notes[:4000],
                             "beyond_max_new_machines": choice.machines[self.settings.max_new_machines:]}
        report["new_machines"] = {joined: {"from": m.name, "fingerprint": m.fingerprint, "description": m.data.get("description", "")} for joined, m in new}
        if not new:
            report["note"] = "the writer chose no verified machine: the program and its implants are unchanged"
            return optimized, kept, report
        self._save_machines(new, writer_dir / "work" / "machines")
        pool = tuple(dict.fromkeys([*kept, *(joined for joined, _ in new)]))
        start = optimized
        if choice.instructions is not None:
            try:
                start = copy_program(ImplantForwardTool._with_instructions(optimized, choice.instructions), self.backend.lm())  # noqa: SLF001 - the tool's instruction override
            except ValueError as e:  # RequestError: the instructions name no predictor of this program
                report["instructions_not_used"] = str(e)
        self.backend.set_implants(pool)
        kwargs = {k: v for k, v in self.gepa_kwargs.items() if k not in ("auto", "max_full_evals", "max_metric_calls")}
        kwargs["max_metric_calls"] = self.settings.gepa_metric_calls or 2 * (len(h.practice) + len(h.holdout))
        kwargs["log_dir"] = str(h.run_dir / "gepa_writer")  # its own folder: GEPA resumes from a folder that holds a run
        optimized2, report["gepa"] = self.gepa(start, kwargs)
        kept2, report["pruning"] = self.prune(optimized2, pool)
        report["pool"] = list(pool)
        if "pool_holdout_score" not in report["pruning"]:
            return self._fall_back(optimized, kept, report, "the second pruning had no pass left to score the pool")
        if not set(kept2) & {joined for joined, _ in new}:
            return self._fall_back(optimized, kept, report, "no new machine survived the second pruning")
        report["kept"] = list(kept2)
        return optimized2, kept2, report

    def _fall_back(self, optimized: Any, kept: tuple[str, ...], report: dict[str, Any], why: str) -> tuple[Any, tuple[str, ...], dict[str, Any]]:
        """Keep step 4's program and implants (the second GEPA's program is tuned for machines that did not stay)."""
        report["note"] = f"{why}: step 4's program and implants are kept"
        report["kept"] = list(kept)
        self.h.write_selection({"implants": list(kept), "note": report["note"], "second_pruning": report.get("pruning")})
        self.backend.set_implants(kept)
        return optimized, kept, report

    def _forget_session_machines(self, machines_dir: Any) -> None:
        """Drop the session's machines (installed under the writer's own names) from SPECS and the backend's build cache."""
        cache = getattr(self.backend, "_machines", None)
        for name in mf.machine_names(machines_dir):
            mf.SPECS.pop(name, None)
            if isinstance(cache, dict):
                cache.pop(name, None)

    def _save_machines(self, new: list[tuple[str, mf.LoadedMachine]], session_dir: Any) -> None:
        """Keep each new machine's folder in the run folder: the verified spec and circuit, its cases and its source."""
        for joined, m in new:
            try:
                raw = mf.read_file(session_dir / m.name, "source.py")
            except mf.MachineError:
                raw = None
            source = raw.decode("utf-8", "replace") if raw is not None else "# (the source was not readable)\n"
            mf.save_machine(self.h.run_dir / "machines", joined, m.data, m.stack1, m.stack2, source, m.cases)
