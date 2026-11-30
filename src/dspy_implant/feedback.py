"""Implant-aware feedback for GEPA: how the reflection LM learns to make the student write implant triggers.

`ImplantFeedback` wraps the user's metric into GEPA's feedback metric, (gold, pred, trace, pred_name, pred_trace) ->
dspy.Prediction(score, feedback). The score is the user's, unchanged. The feedback keeps the user's own text and adds:

* when implants fired: which machine, in which output field, after what text, and what it wrote;
* when nothing fired: the trigger each attached machine reads (from the registry), so the reflection LM can rewrite the
  instructions until the student writes it;
* whether the final answer field copied the implant's result. A common failure: the calculator writes the right digits in
  the reasoning and the answer field disagrees.

The implants' write records come from ImplantBackend: wrap the program in `RecordImplants`, which attaches the LM calls
(ImplantCall, with their writes) of each run to its prediction.
"""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING, Any, Self

import dspy

from dspy_implant.harness import score_with
from dspy_implant.numbers import last_number, normalize
from dspy_implant.registry import describe, trigger_text

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from dspy_implant.backend import ImplantBackend, ImplantCall

_FIELD = re.compile(r"\[\[ ## (\w+) ## \]\]")
_VALUE_SYMBOLS = set("0123456789") | {".", "-", "MN", "DOT"}  # output symbols that are part of a written value


class RecordImplants(dspy.Module):
    """Runs `program` and attaches the LM calls it made (with the implants' writes) to its prediction as `prediction._implant_calls`.

    GEPA optimizes the wrapped program's predictors as usual.
    """

    def __init__(self, program: dspy.Module, backend: ImplantBackend) -> None:
        """Wrap `program`, recording the LM calls it makes on `backend`."""
        super().__init__()
        self.program = program
        self._backend = backend

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Deep-copy the program, sharing the backend and the predictors' LMs.

        GEPA (build_program) and copy_program deep-copy programs. Share the backend and the predictors' LMs (which hold
        the backend and its model) instead of copying them, as dspy_wsp.forward.copy_program does.
        """
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        preds = [p for _, p in self.named_predictors()]
        lms = [p.lm for p in preds]
        for p in preds:
            p.lm = None
        try:
            for k, v in self.__dict__.items():
                setattr(new, k, v if k in ("_backend", "detailed_results") else copy.deepcopy(v, memo))
        finally:
            for p, lm in zip(preds, lms, strict=True):
                p.lm = lm
        for (_, p), lm in zip(new.named_predictors(), lms, strict=False):
            p.lm = lm
        return new

    def forward(self, **kwargs: Any) -> Any:
        """Run the program and attach the LM calls it made to its prediction as `_implant_calls`."""
        with self._backend.record_calls() as calls:
            pred = self.program(**kwargs)
        if pred is not None:
            pred._implant_calls = list(calls)  # noqa: SLF001 - the attribute this module attaches and implant_calls reads back
        return pred


def implant_calls(pred: Any) -> list[ImplantCall]:
    """Return the LM calls RecordImplants attached to a prediction ([] if none)."""
    return list(getattr(pred, "_implant_calls", None) or [])


def _spans(call: ImplantCall) -> list[dict]:
    """Group a call's writes into runs of consecutive offsets per machine: one run is one thing the machine wrote."""
    runs: list[dict] = []
    for w in sorted(call.writes, key=lambda w: (w.machine, w.offset)):
        last = runs[-1] if runs else None
        if last and last["machine"] == w.machine and w.offset == last["end"] + 1:
            last["writes"].append(w)
            last["end"] = w.offset
        else:
            runs.append({"machine": w.machine, "start": w.offset, "end": w.offset, "writes": [w]})
    for r in runs:
        r["text"] = "".join(w.token for w in r["writes"])
        r["value"] = "".join(w.token for w in r["writes"] if w.symbol in _VALUE_SYMBOLS).strip()
    return sorted(runs, key=lambda r: r["start"])


def _locate(completion: str, text: str, cursor: int) -> tuple[int, str | None, str]:
    """Where `text` sits in the completion (searching from `cursor`): its index, the output field, the text just before."""
    i = completion.find(text, cursor) if text else -1
    if i < 0:
        return cursor, None, ""
    fields = list(_FIELD.finditer(completion, 0, i))
    field = fields[-1].group(1) if fields else None
    before = completion[max(fields[-1].end() if fields else 0, i - 40) : i].strip()
    return i + len(text), field, before


def _copied(result: str, answer: str) -> bool:
    """Whether the answer's last number is the implant's result.

    Whole numbers are compared, not substrings: a result of 3 is not copied by an answer of 13, nor 112326 by 1112326.
    Uses dspy_implant.numbers (thousands separators, the Unicode minus sign).
    """
    last = last_number(answer)
    if last is None:
        return False
    try:
        return float(last) == float(normalize(result))
    except ValueError:  # a written value that is not a plain number
        return last == result


def implant_feedback(calls: Sequence, attached: Sequence[str], *, answer: str | None = None, answer_field: str = "answer") -> str:
    """Return the implant part of the feedback for one prediction, from its LM calls (ImplantCall with writes)."""
    fires = []
    for call in calls:
        cursor = 0
        for run in _spans(call):
            cursor, field, before = _locate(call.completion, run["text"], cursor)
            fires.append({**run, "field": field, "before": before})
    if not fires:
        if not attached:
            return ""
        lines = ["No implant fired on this example, so the student did all the work itself. Attached implants and how to make each one fire:"]
        lines += [f"- {name} ({describe(name)}): {trigger_text(name) or 'no trigger description'}" for name in attached]
        return "\n".join(lines)
    lines = []
    for f in fires:
        where = f" in the `{f['field']}` field" if f["field"] else ""
        after = f" after `{f['before']}`" if f["before"] else ""
        lines.append(f"Implant {f['machine']} fired{where}{after} and wrote `{f['text'].strip() or f['text']}`.")
    results = [f["value"] for f in fires if f["value"]]
    if answer is not None and results:
        result = results[-1]
        if _copied(result, answer):
            lines.append(f"The `{answer_field}` field copied the implant's result ({result}).")
        else:
            lines.append(f"The implant's result was {result}, but the `{answer_field}` field says `{answer.strip()}`: "
                         f"the answer should copy the implant's result exactly.")
    return "\n".join(lines)


class ImplantFeedback:
    """GEPA feedback metric around the user's metric (see the module docstring).

    Args:
        metric: the user's metric, metric(example, pred[, trace]) -> number | bool | dspy.Prediction(score=, feedback=).
        attached: the attached machine names, or a callable returning them (e.g. lambda: backend.implants, so the
            feedback follows pruning).
        answer_field: the output field that should carry the implant's result.

    """

    def __init__(self, metric: Callable, attached: Sequence[str] | Callable[[], Sequence[str]] = (), answer_field: str = "answer") -> None:
        """Store the user's metric, the attached machine names (or the callable returning them) and the answer field."""
        self.metric = metric
        self.attached = attached
        self.answer_field = answer_field

    def __call__(self, gold: dspy.Example, pred: Any, trace: Any = None, pred_name: str | None = None, pred_trace: Any = None) -> dspy.Prediction:  # noqa: ARG002 - GEPA's feedback-metric signature
        """Score `pred` with the user's metric and return that score with the user's feedback plus the implant feedback."""
        score, user_feedback = score_with(self.metric, gold, pred)
        attached = tuple(self.attached() if callable(self.attached) else self.attached)
        answer = pred.get(self.answer_field) if pred is not None and hasattr(pred, "get") else None
        implant_text = implant_feedback(implant_calls(pred), attached, answer=None if answer is None else str(answer), answer_field=self.answer_field)
        parts = [p for p in (user_feedback, implant_text) if p]
        if not parts:
            parts = [f"Score: {score}."]
        return dspy.Prediction(score=score, feedback="\n\n".join(parts))
