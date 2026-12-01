"""The RL phase of `ImplantOptimizer.compile` with `freeze_host=False`.

After pruning, `RLPhase` trains two versions of the host on the practice set, from the same base host, with the same
prompt (the optimized program's), data order and seeds:

* "rl": the kept implants attached during rollouts and in the loss forward (RL plus implants);
* "rl_alone": no implants (RL alone), unless `compare_alone=False` or no implant was kept.

The final check then runs every arm on its own host version (`HostArm` switches the version in place before each
call): the original program on the base host, the compiled program on "rl" with its implants, and, budget allowing,
in this order, "rl_alone", "frozen_host" (the optimized prompt and implants on the base host, i.e. what v0.1
compiles), "rl_implants_off" (the "rl" host with its implants detached), and v0.1's "prompt_only" and "implants_only".
`finish` adds the paired comparison of the compiled program against RL alone, and keeps "rl" as the backend's host
(saved in the run folder and recorded as `host_adapter`, so a saved program rebuilds it), or the base host when the
final check fell back to the original program.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from dspy_wsp import stats
from dspy_wsp.forward import ForwardTool

from dspy_implant.harness import Z95
from dspy_implant.optimizer import ImplantProgram
from dspy_implant.rl.grpo import train_version
from dspy_implant.rl.host import HostVersions, veto_quality
from dspy_implant.rl.program import ProgramReplay

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    import dspy

    from dspy_implant.harness import Harness
    from dspy_implant.rl.grpo import RLConfig

logger = logging.getLogger(__name__)

RL, ALONE = "rl", "rl_alone"
VETO_CHECK_ROWS = (2300, 2400)  # GSM8K train rows right after the veto's own fit rows (veto.GSM8K_ROWS = 2000-2300)


class HostArm(ImplantProgram):
    """An ImplantProgram that runs on one version of its backend's host: the base host (None) or a trained one."""

    def __init__(self, program: dspy.Module, backend: Any, *, adapter: dspy.Adapter, implants: Iterable[str], host_version: str | None) -> None:
        """Wrap `program` with its `implants`, to run on `host_version` of `backend.rl_host`."""
        super().__init__(program, backend, adapter=adapter, implants=implants)
        self.host_version = host_version

    def forward(self, **kwargs: Any) -> Any:
        """Switch the backend's host to this arm's version, then run as an ImplantProgram."""
        self._backend.rl_host.use(self.host_version)
        return super().forward(**kwargs)


class RLPhase:
    """Train the host versions, give the final check its arms, and keep the chosen host (see the module docstring)."""

    def __init__(self, backend: Any, harness: Harness, optimized: ImplantProgram, implants: Iterable[str], *, metric: Callable[..., Any],
                 adapter: dspy.Adapter, config: RLConfig) -> None:
        """Prepare RL on `backend` for the `optimized` program with the kept `implants`."""
        self.backend, self.harness, self.optimized, self.implants = backend, harness, optimized, tuple(implants)
        self.adapter, self.config = adapter, config
        self.host = HostVersions(backend, mode=config.mode, lora_rank=config.lora_rank, lora_alpha=config.lora_alpha,
                                 lora_targets=config.lora_targets)
        backend.rl_host = self.host
        self.replay = ProgramReplay(optimized.program, backend, metric, adapter)
        self.runs: dict[str, dict[str, Any]] = {}
        self.notes: list[str] = []

    @property
    def dir(self) -> Path:
        """The phase's folder in the run folder."""
        return self.harness.run_dir / "rl"

    def train(self) -> None:
        """Train "rl" (implants attached) and, for the comparison, "rl_alone" (none); each update is logged in rl/<version>.jsonl."""
        examples = list(self.harness.practice.values())
        arms = [(RL, self.implants)]
        if not self.implants:
            self.notes.append("no implant was kept: the 'rl' host is trained without implants, so it is RL alone")
        elif self.config.compare_alone:
            arms.append((ALONE, ()))
        for name, implants in arms:
            logger.info("RL: training host version %r with implants %s for %d updates", name, list(implants), self.config.steps)
            self.runs[name] = train_version(backend=self.backend, replay=self.replay, examples=examples, implants=implants, config=self.config,
                                            host=self.host, name=name, log_path=self.dir / f"{name}.jsonl")
        self.host.use(None)

    def final_check_programs(self, original: ImplantProgram, optional_arms: dict[str, tuple[ImplantProgram, Iterable[str]]]) -> tuple[
            tuple[HostArm, tuple[str, ...]], tuple[HostArm, tuple[str, ...]], dict[str, tuple[HostArm, tuple[str, ...]]]]:
        """Return the final check's (original, compiled, arms), every program bound to its host version.

        The arms are ordered by priority; the harness skips the ones past the pass budget.
        """
        def arm(program: ImplantProgram, implants: Iterable[str], version: str | None) -> tuple[HostArm, tuple[str, ...]]:
            implants = tuple(implants)
            return HostArm(program.program, self.backend, adapter=self.adapter, implants=implants, host_version=version), implants

        opt = self.optimized
        arms = {}
        if ALONE in self.runs:
            arms[ALONE] = arm(opt, (), ALONE)
        arms["frozen_host"] = arm(opt, self.implants, None)
        if self.implants:
            arms["rl_implants_off"] = arm(opt, (), RL)
        for name, (program, implants) in optional_arms.items():
            arms[name] = arm(program, implants, None)
        return arm(original, (), None), arm(opt, self.implants, RL), arms

    def _paired_vs_alone(self, check: dict[str, Any] | None) -> dict[str, Any] | None:
        """Pair the compiled program (RL + implants) with RL alone on the hidden valset, from the final check's rows."""
        if not check or ALONE not in check.get("arms", {}):
            return None
        rows = {}
        for which in ("compiled", ALONE):
            path = self.harness.run_dir / "final_check" / f"{which}.jsonl"
            rows[which] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        p = stats.paired(ForwardTool._scores(rows[ALONE]), ForwardTool._scores(rows["compiled"]))  # noqa: SLF001 - the harness's grouping
        p["ci95"] = [p["gain"] - Z95 * p["se"], p["gain"] + Z95 * p["se"]]
        return p

    def _veto_report(self) -> dict[str, Any] | None:
        """Measure the calculator's veto on the base host and on the RL host, at held-out GSM8K number endings (`veto_quality`).

        RL changes the residual stream the veto reads; the trained host keeps the veto it was trained with. Skipped when
        no veto is in use or there is no cache folder for the GSM8K texts.
        """
        b = self.backend
        veto = getattr(b, "_veto", None)
        if veto is None or getattr(b, "cache_dir", None) is None or RL not in self.runs:
            return None
        from dspy_implant.veto import gsm8k_texts

        try:
            texts = gsm8k_texts(b.cache_dir, rows=VETO_CHECK_ROWS)
        except Exception as e:  # noqa: BLE001 - a diagnostic: report why it did not run
            return {"error": f"{type(e).__name__}: {e}"}
        attached = b.implants
        b.set_implants([])
        try:
            report = {"rows": list(VETO_CHECK_ROWS)}
            for name in (None, RL):
                self.host.use(name)
                report[name or "base"] = veto_quality(b.model, b.tokenizer, veto, texts)
        finally:
            self.host.use(None)
            b.set_implants(attached)
        return report

    def finish(self, check: dict[str, Any] | None) -> dict[str, Any]:
        """Keep "rl" as the backend's host (the base host after a fallback) and return the phase's report."""
        fallback = bool(check and check.get("fallback"))
        keep = None if fallback or RL not in self.runs else RL
        veto = self._veto_report()
        folder = self.host.keep(keep, self.dir / "host" if keep else None)
        vars(self.backend).pop("rl_host", None)  # the versions are gone: the kept host is the backend's host now
        report = {
            "config": self.config.to_dict(), "implants": list(self.implants), "host_adapter": folder, "kept": keep,
            "host_key": self.backend.host_key,
            "runs": {name: {k: v for k, v in run.items() if k != "history"} for name, run in self.runs.items()},
            "logs": {name: str(self.dir / f"{name}.jsonl") for name in self.runs},
            "vs_rl_alone": self._paired_vs_alone(check), "veto": veto, "notes": self.notes,
        }
        if fallback:
            report["notes"].append("the final check fell back to the original program: the trained host is not kept")
        if check and ALONE in self.runs and ALONE not in check.get("arms", {}):
            report["notes"].append("no pass was left for the 'rl_alone' arm: raise max_passes for the paired comparison")
        (self.dir / "summary.json").write_text(json.dumps(report, indent=1, default=str))
        return report
