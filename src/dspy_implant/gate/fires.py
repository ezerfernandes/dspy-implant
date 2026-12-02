"""Fires, the false-fire definition, and the fire-start states a gate is fit on.

**A fire** is one span of consecutive completion tokens that one machine writes in one LM call (its `ImplantWrite`s at
consecutive offsets). Its **value** is the text of the tokens it decides, without the machine's control symbols: the
space it may write after '=' (OS) and the end of its number (OE, the veto). For the calculator that is the number it
writes, e.g. ' 91847' -> '91847'.

**A false fire** is a fire whose value is not the item's gold answer. The definition is meant for items that take at
most one calculation: an arithmetic question (`dspy_implant.arithmetic`) takes exactly one, a op b, whose value is the
gold answer; a number question (`dspy_implant.gate.questions`: which is larger, which is smaller, which has more digits)
takes none. On such an item a fire that does not write the answer computed something the question did not ask for:
e.g. 'Which is larger, 85419 or 6428?' -> 'We compute 85419 + 6428 = 91847'. A fire whose value is the gold answer is a
**true fire**. (On multi-step tasks such as GSM8K a correct intermediate result would count as false, so the definition
does not carry over to them.)

`collect_fire_states` decodes items greedily through a program's own prompt with a recording gate (no probe: nothing
is blocked) and returns, for each fire, the host's post-norm hidden state at its first position, labelled true or
false. `fit_gate` fits one probe per machine on them (`probe.fit_probe`).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

import torch

from dspy_implant.gate.probe import CallGate, fit_probe
from dspy_implant.numbers import last_number

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import dspy

CONTROL_SYMBOLS = ("OS", "OE")  # the space after '=' and the end-of-number veto: not part of a machine's value


def _get(write: Any, key: str) -> Any:
    return write[key] if isinstance(write, dict) else getattr(write, key)


@dataclass(frozen=True)
class Fire:
    """One span of a machine's writes in one call: its first completion offset, symbols and decided tokens."""

    machine: str
    offset: int
    symbols: tuple[str, ...]
    tokens: tuple[str, ...]

    @property
    def value(self) -> str:
        """The text the machine decided, without its control symbols (OS, OE), stripped."""
        return "".join(t for s, t in zip(self.symbols, self.tokens, strict=True) if s not in CONTROL_SYMBOLS).strip()


def fires(writes: Iterable[Any]) -> list[Fire]:
    """Group one call's writes (`ImplantWrite`s, or their dicts as the harness logs them) into fires, in offset order."""
    by_machine: dict[str, list[Any]] = {}
    for w in writes:
        by_machine.setdefault(_get(w, "machine"), []).append(w)
    out = []
    for machine, unsorted in by_machine.items():
        span: list[Any] = []
        for w in sorted(unsorted, key=lambda w: _get(w, "offset")):
            if span and _get(w, "offset") != _get(span[-1], "offset") + 1:
                out.append(_fire(machine, span))
                span = []
            span.append(w)
        if span:
            out.append(_fire(machine, span))
    return sorted(out, key=lambda f: (f.offset, f.machine))


def _fire(machine: str, span: list[Any]) -> Fire:
    return Fire(machine, _get(span[0], "offset"), tuple(_get(w, "symbol") for w in span), tuple(_get(w, "token") for w in span))


def is_true_fire(fire: Fire, gold: object) -> bool:
    """Whether `fire` wrote the gold answer: numerically when both are numbers, else as text (case and spaces aside)."""
    value, answer = last_number(fire.value), last_number(gold)
    if value is not None and answer is not None:
        try:
            return Decimal(value) == Decimal(answer)
        except InvalidOperation:  # pragma: no cover - last_number only returns decimal literals
            return False
    return fire.value.strip().lower() == str(gold).strip().lower()


def count_fires(calls: Iterable[Any], gold: object) -> dict[str, int]:
    """Count one item's fires over its LM calls (`ImplantCall`s or the harness's call dicts): all, true and false."""
    found = [f for c in calls for f in fires(_get(c, "writes") or ())]
    true = sum(is_true_fire(f, gold) for f in found)
    return {"fires": len(found), "true": true, "false": len(found) - true}


# --- collecting fire-start states -------------------------------------------------------------
@dataclass(frozen=True)
class FireState:
    """A fire seen while collecting: its item (index into the examples), machine, offset, value, label and state."""

    item: int
    machine: str
    offset: int
    value: str
    true: bool
    state: torch.Tensor


def collect_fire_states(backend: Any, program: dspy.Module, examples: Sequence[dspy.Example], *, adapter: dspy.Adapter | None = None,
                        implants: Iterable[str] | None = None, batch_size: int | None = None, max_tokens: int | None = None,
                        on_batch: Callable[[int, int], object] | None = None) -> tuple[list[FireState], list[Any]]:
    """Greedy-decode `examples` through `program`'s own prompt on `backend` and return (fire states, calls).

    `program` must have one predictor (the prompt is its call, rendered as `dspy_implant.rl.program.ProgramReplay`
    renders it). `implants` are attached while it decodes (default: the backend's attached ones), and a recording gate
    with no probe sits in place of the backend's gate, so nothing is blocked; both are restored afterwards. Each fire in a completion gives one FireState, labelled by
    `is_true_fire` against the example's `answer`. Rows decode `batch_size` at a time (default: the backend's).
    """
    import dspy

    from dspy_implant.rl.program import ProgramReplay

    replay = ProgramReplay(program, backend, lambda *_: 0.0, adapter if adapter is not None else dspy.ChatAdapter())
    recorder = CallGate()
    previous, attached = backend.gate, tuple(backend.implants)
    size = max(1, int(batch_size or getattr(backend, "batch_size", 1)))
    states: list[FireState] = []
    calls: list[Any] = []
    if implants is not None:
        backend.set_implants(list(implants))
    backend.set_gate(recorder)
    try:
        for start in range(0, len(examples), size):
            chunk = list(examples[start : start + size])
            prompts = [replay.prompt(ex) for ex in chunk]
            with recorder.recording(states=True) as decisions:
                batch = backend.generate_batch(prompts, max_tokens=max_tokens)
            calls += batch
            starts = {}
            for row, call in enumerate(batch):
                for f in fires(call.writes):
                    starts[row, f.machine, f.offset] = f
            for d in decisions:
                f = starts.get((d.row, d.machine, d.offset))
                if f is not None and d.state is not None:
                    ex = chunk[d.row]
                    states.append(FireState(start + d.row, d.machine, d.offset, f.value, is_true_fire(f, ex.answer), d.state))
            if on_batch is not None:
                on_batch(start + len(chunk), len(examples))
    finally:
        backend.set_gate(previous)
        if implants is not None:
            backend.set_implants(list(attached))
    return states, calls


def fit_gate(states: Sequence[FireState], *, host_key: str | None = None, **kwargs: Any) -> CallGate:
    """Fit one probe per machine on `states` (`probe.fit_probe` arguments in `kwargs`) and return the gate.

    `host_key` is the host the states were collected on (`backend.host_key`): the gate is bound to it. The gate's
    `info` holds each machine's fit report. A machine whose training states are all true (or all false) gets no
    probe, so it always passes; the report says why.
    """
    probes, reports = {}, {}
    for machine in sorted({s.machine for s in states}):
        mine = [s for s in states if s.machine == machine]
        x = torch.stack([s.state for s in mine])
        y = torch.tensor([s.true for s in mine], dtype=torch.float32)
        try:
            w, b, report = fit_probe(x, y, groups=[s.item for s in mine], **kwargs)
        except ValueError as e:
            reports[machine] = {"states": len(mine), "true": int(y.sum()), "false": int((1 - y).sum()), "probe": None, "why": str(e)}
            continue
        probes[machine] = (w, b)
        reports[machine] = report
    return CallGate(probes, host_key=host_key, info={"fit": reports, "settings": dict(kwargs)})


def gate_rates(gate: CallGate, states: Sequence[FireState]) -> dict[str, Any]:
    """Apply `gate`'s probes to collected fire states (decoded with no gate): how many true fires pass and false ones are blocked.

    This is the gate's decision on every fire of an ungated decode, scored against the false-fire definition; a
    machine without a probe passes everything.
    """
    true = [s for s in states if s.true]
    false = [s for s in states if not s.true]

    def blocked(s: FireState) -> bool:
        probe = gate.probes.get(s.machine)
        return probe is not None and float(s.state.float() @ probe[0] + probe[1]) < 0

    return {"true": len(true), "false": len(false), "true_passed": sum(not blocked(s) for s in true),
            "false_blocked": sum(blocked(s) for s in false),
            "true_pass_rate": sum(not blocked(s) for s in true) / len(true) if true else float("nan"),
            "false_block_rate": sum(blocked(s) for s in false) / len(false) if false else float("nan")}


def fire_summary(rows: Iterable[Mapping[str, Any]], golds: Mapping[str, object]) -> dict[str, Any]:
    """Summarize the fires of harness rows (`Harness._run_one` records) whose ids are in `golds` (id -> gold answer).

    Returns item, fire, true-fire and false-fire counts, false fires per item, and the share of items with a false
    fire.
    """
    items = fired = with_false = 0
    totals = {"fires": 0, "true": 0, "false": 0}
    for r in rows:
        if r["id"] not in golds:
            continue
        c = count_fires(r.get("calls", ()), golds[r["id"]])
        items += 1
        fired += c["fires"] > 0
        with_false += c["false"] > 0
        for k in totals:
            totals[k] += c[k]
    n = max(items, 1)
    return {"items": items, **totals, "items_fired": fired, "items_with_false_fire": with_false, "false_per_item": totals["false"] / n,
            "share_with_false_fire": with_false / n}
