"""The evaluation harness ImplantOptimizer runs on: splits, scoring passes under a pass budget, the final paired check on
the hidden valset, and the run folder.

It reuses dspy-wsp wherever WeightSpace already does the same job: `copy_program` and `item_seed` (per-item seeds),
WeightSpace's stratified holdout split, `stats.paired`/`mean`/`standard_error` for paired gains, `Budget` for
`max_passes`, and ForwardTool's metric-arity handling and pass summary.

Splits follow WeightSpace: `trainset` is the practice set; `holdout` (a share below 1 or a count, optionally stratified
by `holdout_key`) moves trainset items into a holdout set used for selection and pruning; `valset` stays hidden and is
used once, by `final_check`. Every scoring pass costs one of `max_passes`; the final check does not.

Run folder (modeled on WeightSpace's):
    run_dir/passes/kNNN.jsonl   one record per item of scoring pass NNN
    run_dir/selection.json      what the optimizer selected and why (written by the optimizer)
    run_dir/gepa/               GEPA's own log folder
    run_dir/final_check/        original.jsonl, compiled.jsonl and summary.json of the paired check on valset
    run_dir/report.json         the run's report
    run_dir/state.json          budget, split ids and the index of passes, rewritten after every pass
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import dspy
from dspy_wsp import stats
from dspy_wsp.budget import Budget
from dspy_wsp.forward import METRIC_FAILED, ForwardTool, _jsonable, copy_program, item_seed
from dspy_wsp.optimizer import WeightSpace

logger = logging.getLogger(__name__)

Z95 = 1.959963984540054


class BudgetExhausted(RuntimeError):
    """A scoring pass was requested after `max_passes` were used. Nothing ran and nothing was counted."""


@dataclass
class PassResult:
    k: int  # the pass number, 1-based
    label: str
    split: str
    implants: tuple[str, ...]
    rows: list[dict]
    summary: dict

    @property
    def scores(self) -> dict[str, list[float]]:
        """item id -> its samples' scores"""
        return ForwardTool._scores(self.rows)

    @property
    def score(self) -> float:
        return self.summary["score"]


def score_with(metric: Callable, example, pred) -> tuple[float, str | None]:
    """Run `metric` on one prediction. A metric may return a number, a bool, a dict with 'score' (and 'feedback'), or a
    GEPA-style dspy.Prediction(score=..., feedback=...). A metric that raises scores 0 with METRIC_FAILED feedback."""
    try:
        r = metric(example, pred, None) if ForwardTool._arity(metric) >= 3 else metric(example, pred)
        if isinstance(r, Mapping) and "score" in r:
            return float(r["score"]), r.get("feedback")
        if not isinstance(r, (bool, int, float)) and hasattr(r, "score"):
            return float(r.score), getattr(r, "feedback", None)
        return float(r), None
    except Exception as e:  # noqa: BLE001 - a metric failure is recorded on the row, not raised
        return 0.0, f"{METRIC_FAILED}{type(e).__name__}: {e}"


class Harness:
    """Splits, budgeted scoring passes and the final paired check for one optimizer run.

    Args:
        backend: an ImplantBackend (or anything with `lm()`, `seed()`, `record_calls()`, `set_implants()`, `implants`
            and `concurrency`). Passes run `backend.concurrency` items at a time, so a batching backend decodes them together.
        metric: metric(example, prediction[, trace]) -> number | bool | dspy.Prediction(score=, feedback=).
        trainset: the practice examples (dspy.Example with inputs).
        valset: hidden examples for `final_check` only.
        holdout, holdout_key: as WeightSpace: move a share (float < 1) or a count of trainset items, stratified by
            holdout_key(example), into the holdout set.
        max_passes: how many scoring passes the run may make.
        run_dir: the run folder (default implant_runs/<timestamp>).
        seed: base seed; each item's seed is item_seed(seed, item_id, sample).
        samples: samples per item in a scoring pass.
        adapter: the DSPy adapter every run uses (default dspy.ChatAdapter(), the epic's choice; DSPy 3.5's own default
            is XMLAdapter, and the spike's trigger findings assume ChatAdapter's field layout).
    """

    def __init__(self, backend, metric: Callable, trainset, *, valset=None, holdout: int | float = 0, holdout_key: Callable | None = None,
                 max_passes: int = 30, run_dir: str | Path | None = None, seed: int = 0, samples: int = 1, adapter=None):
        if not trainset:
            raise ValueError("the harness needs a non-empty trainset")
        for ex in trainset:
            if not ex.inputs().keys():
                raise ValueError("every trainset example needs input fields: build them with .with_inputs(...)")
        self.backend = backend
        self.metric = metric
        self.seed = seed
        self.samples = samples
        self.adapter = adapter if adapter is not None else dspy.ChatAdapter()
        practice = {}
        for i, ex in enumerate(trainset):  # ids as WeightSpace.compile assigns them
            pid = str(ex.get("id", f"train_{i}")) if "id" not in ex.inputs().keys() else f"train_{i}"
            practice[pid if pid not in practice else f"train_{i}"] = ex
        holdout_set = WeightSpace._split_holdout(SimpleNamespace(holdout=holdout, holdout_key=holdout_key, seed=seed), practice) if holdout else {}
        self.splits: dict[str, dict] = {"practice": practice, "holdout": holdout_set, "valset": {f"val_{i}": ex for i, ex in enumerate(valset or [])}}
        self.budget = Budget(max_passes=max_passes, max_code_runs=0)
        self.passes: list[dict] = []
        self.run_dir = Path(run_dir or Path("implant_runs") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
        for sub in ("passes", "gepa", "final_check"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        self._write_state()

    # --- splits ---------------------------------------------------------------------
    @property
    def practice(self) -> dict:
        return self.splits["practice"]

    @property
    def holdout(self) -> dict:
        return self.splits["holdout"]

    @property
    def valset(self) -> dict:
        return self.splits["valset"]

    # --- scoring passes -------------------------------------------------------------
    def score_pass(self, program, implants=(), *, split: str = "practice", ids=None, label: str = "") -> PassResult:
        """Run `program` with `implants` attached on the items of `split` (or just `ids` of it) and score them. Costs
        one pass; raises BudgetExhausted, before running anything, when none is left."""
        if split == "valset":
            raise ValueError("valset is hidden: it is only used by final_check")
        pool = self.splits[split]
        items = [(i, pool[i]) for i in (ids if ids is not None else pool)]
        if not items:
            raise ValueError(f"no items to score in split {split!r}")
        if self.budget.passes_left <= 0:
            raise BudgetExhausted(f"all {self.budget.max_passes} scoring passes are used")
        self.budget.passes_used += 1
        k = self.budget.passes_used
        implants = tuple(implants)
        try:
            rows = self._run(program, implants, items, which=label or f"k{k:03d}")
        except BaseException:  # the pass never ran (e.g. attaching the implants failed): give the unit back
            self.budget.passes_used -= 1
            raise
        summary = self.summarize(rows)
        self._write_rows(self.run_dir / "passes" / f"k{k:03d}.jsonl", rows)
        self.passes.append({"k": k, "label": label, "split": split, "implants": list(implants), "items": len(items), "summary": summary})
        self._write_state()
        logger.info("pass %d (%s, %s, implants=%s): score %.4f", k, label, split, implants, summary["score"])
        return PassResult(k, label, split, implants, rows, summary)

    def _run(self, program, implants, items, *, which: str) -> list[dict]:
        self.backend.set_implants(implants)
        prog = copy_program(program, self.backend.lm())
        jobs = [(item_id, ex, j) for item_id, ex in items for j in range(self.samples)]
        workers = max(1, int(getattr(self.backend, "concurrency", 1) or 1))
        if workers == 1 or len(jobs) <= 1:
            return [self._run_one(prog, *job, which=which) for job in jobs]
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs)), thread_name_prefix="implant-pass") as pool:
            return list(pool.map(lambda job: self._run_one(prog, *job, which=which), jobs))

    def _run_one(self, program, item_id, ex, j: int, *, which: str) -> dict:
        inputs = ex.inputs().toDict()
        self.backend.seed(item_seed(self.seed, item_id, j))
        row = {"id": item_id, "sample": j, "model": which, "inputs": {k: _jsonable(v) for k, v in inputs.items()}}
        with self.backend.record_calls() as calls, dspy.context(adapter=self.adapter):
            try:
                pred = program(**inputs)
                row["outputs"] = {k: _jsonable(v) for k, v in pred.items()}
            except Exception as e:  # noqa: BLE001 - a failed program run scores 0 and is recorded
                pred = None
                row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        row["score"], feedback = (0.0, None) if pred is None else score_with(self.metric, ex, pred)
        if feedback:
            row["feedback"] = feedback
        if feedback and feedback.startswith(METRIC_FAILED):
            row["metric_error"] = True
        row["calls"] = [dataclasses.asdict(c) for c in calls]
        row["writes"] = sum(len(c.get("writes", ())) for c in row["calls"])
        row["fired"] = row["writes"] > 0
        row["cut"] = any(c.finish_reason == "length" for c in calls)
        row["output_tokens"] = sum(c.output_tokens for c in calls)
        return row

    @staticmethod
    def summarize(rows) -> dict:
        """ForwardTool's pass summary, plus how many items the implants wrote in."""
        s = ForwardTool.summarize(rows)
        s["fired_share"] = sum(r.get("fired", False) for r in rows) / len(rows) if rows else float("nan")
        return s

    # --- final check on the hidden valset -------------------------------------------
    def final_check(self, original, compiled, *, fallback_if_worse: bool = False, samples: int | None = None, arms: dict | None = None) -> dict:
        """Paired check of `compiled` against `original` on valset, each a (program, implants) pair; not counted against
        the budget. With fallback_if_worse, a negative gain chooses the original. `arms` ({name: (program, implants)})
        adds more configurations, each compared with the original; each arm costs one pass and is skipped, with a note,
        when no pass is left."""
        if not self.valset:
            raise ValueError("final_check needs a valset")
        items = list(self.valset.items())
        n, self.samples = self.samples, samples or self.samples
        results, skipped = {}, []
        try:
            for which, (program, implants) in (("original", original), ("compiled", compiled)):
                results[which] = self._run(program, tuple(implants), items, which=which)
                self._write_rows(self.run_dir / "final_check" / f"{which}.jsonl", results[which])
            for which, (program, implants) in (arms or {}).items():
                if self.budget.passes_left <= 0:
                    skipped.append(which)
                    continue
                self.budget.passes_used += 1
                results[which] = self._run(program, tuple(implants), items, which=which)
                self._write_rows(self.run_dir / "final_check" / f"{which}.jsonl", results[which])
                self.passes.append({"k": self.budget.passes_used, "label": f"arm:{which}", "split": "valset", "implants": list(implants),
                                    "items": len(items), "summary": self.summarize(results[which])})
        finally:
            self.samples = n
        base = ForwardTool._scores(results["original"])

        def vs_original(rows):
            p = stats.paired(base, ForwardTool._scores(rows))
            p["ci95"] = [p["gain"] - Z95 * p["se"], p["gain"] + Z95 * p["se"]]
            return p

        p = vs_original(results["compiled"])
        fallback = bool(fallback_if_worse and p["gain"] < 0)
        check = {"original": self.summarize(results["original"]), "compiled": self.summarize(results["compiled"]), "paired": p,
                 "chosen": "original" if fallback else "compiled", "fallback": fallback}
        if arms:
            check["arms"] = {w: {"summary": self.summarize(results[w]), "paired": vs_original(results[w])} for w in arms if w in results}
            if skipped:
                check["arms_skipped"] = {w: "no pass left" for w in skipped}
            self._write_state()
        if fallback:
            logger.warning("the compiled program lowered the valset score by %.4f; returning the original program", -p["gain"])
        (self.run_dir / "final_check" / "summary.json").write_text(json.dumps(check, indent=1, default=str))
        return check

    # --- run folder -----------------------------------------------------------------
    def write_selection(self, selection: dict) -> None:
        (self.run_dir / "selection.json").write_text(json.dumps(selection, indent=1, default=str))

    def write_report(self, report: dict) -> dict:
        """Write report.json: `report` plus the run folder, budget, split sizes and pass index."""
        full = {"run_dir": str(self.run_dir), "budget": self.budget.to_dict(), "splits": {k: len(v) for k, v in self.splits.items()},
                "passes": self.passes, **report}
        (self.run_dir / "report.json").write_text(json.dumps(full, indent=1, default=str))
        return full

    def _write_state(self) -> None:
        state = {"budget": self.budget.to_dict(), "seed": self.seed, "samples": self.samples,
                 "splits": {"practice": list(self.practice), "holdout": list(self.holdout), "valset": len(self.valset)}, "passes": self.passes}
        tmp = self.run_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=1, default=str))
        tmp.replace(self.run_dir / "state.json")

    @staticmethod
    def _write_rows(path: Path, rows) -> None:
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
