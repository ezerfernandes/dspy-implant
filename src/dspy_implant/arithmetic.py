"""Synthetic multi-digit arithmetic: v0.1's first target task.

`make_examples` draws seeded questions such as "What is 582 × 193?" over + − × and ÷ (with an exact integer result),
with operands of 3 to 5 digits by default. The phrasing and the operator symbols vary (×, *, x, "times", ...), so the
prompt has to teach the student the trigger format the calculator reads. `make_splits` returns train and val sets that
are disjoint by construction. `metric` is an exact integer match on `answer` (after removing thousands separators), and
its feedback names the gold value.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import dspy

from dspy_implant.numbers import last_number  # one "last number" rule for the metric and the feedback

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from dspy._vendor.lm15.types import StreamEvent
    from dspy.lm15 import Request, Response

OPS = ("+", "-", "*", "/")
SYMBOLS = {
    "+": ("+", "plus"),
    "-": ("-", "−", "minus"),
    "*": ("×", "*", "x", "times"),
    "/": ("÷", "/", "divided by"),
}
PHRASINGS = (
    "What is {a} {op} {b}?",
    "Compute {a} {op} {b}.",
    "Calculate {a} {op} {b}.",
    "What do you get for {a} {op} {b}?",
    "How much is {a} {op} {b}?",
)
SCRIPTED_INSTRUCTION = (
    "Solve the arithmetic question. In the reasoning, write exactly one sentence of the form 'We compute A op B =' with "
    "the two numbers from the question and the operator written as + - * or /, and stop right after '=': a calculator "
    "writes the exact result there. Then copy that result, digits only (with a leading minus sign if negative), into the "
    "answer."
)


def _number(rng: random.Random, digits: tuple[int, int]) -> int:
    n = rng.randint(digits[0], digits[1])
    return rng.randint(10 ** (n - 1), 10**n - 1)


def make_example(rng: random.Random, *, digits: tuple[int, int] = (3, 5), ops: Sequence[str] = OPS) -> dspy.Example:
    """Draw one question over `ops` from `rng`, with its exact integer result as `answer`."""
    op = rng.choice(tuple(ops))
    if op == "/":  # an exact integer result: the dividend is the divisor times a quotient
        b, q = _number(rng, digits), _number(rng, digits)
        a, result = b * q, q
    else:
        a, b = _number(rng, digits), _number(rng, digits)
        result = a + b if op == "+" else a - b if op == "-" else a * b
    question = rng.choice(PHRASINGS).format(a=a, op=rng.choice(SYMBOLS[op]), b=b)
    return dspy.Example(question=question, answer=str(result), op=op, a=a, b=b).with_inputs("question")


def make_examples(n: int, *, seed: int, digits: tuple[int, int] = (3, 5), ops: Sequence[str] = OPS) -> list[dspy.Example]:
    """`n` questions from the seeded generator."""
    rng = random.Random(seed)
    return [make_example(rng, digits=digits, ops=ops) for _ in range(n)]


def make_splits(n_train: int, n_val: int, *, seed: int = 0, digits: tuple[int, int] = (3, 5),
                ops: Sequence[str] = OPS) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Train and val sets from separate seeded streams, with no question in both."""
    train = make_examples(n_train, seed=seed, digits=digits, ops=ops)
    seen = {ex.question for ex in train}
    rng = random.Random(f"val:{seed}")
    val: list[dspy.Example] = []
    while len(val) < n_val:
        ex = make_example(rng, digits=digits, ops=ops)
        if ex.question not in seen:
            seen.add(ex.question)
            val.append(ex)
    return train, val


def parse_integer(text: str | None) -> int | None:
    """Return the last number in `text` if it is an integer, else None.

    Thousands separators are removed first ('112,326', '112, 326', '112 326') and the Unicode minus '−' reads as '-'.
    Answers often restate the question ('582 × 193 = 112326'), so the last number is the answer; a decimal such as
    '112326.0' is not an integer answer.
    """
    last = last_number(text)
    if last is None or "." in last:
        return None
    return int(last)


def metric(example: dspy.Example, pred: dspy.Prediction,
           trace: list[Any] | None = None, pred_name: str | None = None, pred_trace: list[Any] | None = None) -> dspy.Prediction:  # noqa: ARG001 - GEPA's feedback-metric signature
    """Score an exact integer match on `answer`; the feedback names the gold value."""
    answer = getattr(pred, "answer", None)
    got = parse_integer(answer)
    gold = int(example.answer)
    if got == gold:
        return dspy.Prediction(score=1.0, feedback=f"Correct: the answer is {gold}.")
    said = "no integer" if got is None else str(got)
    return dspy.Prediction(score=0.0, feedback=f"Wrong: the correct answer is {gold}, but the answer field gave {said} ({str(answer or '').strip()[:80]!r}).")


class ScriptedWriter:
    """An offline stand-in for the writer LM (a dspy engine).

    Whatever GEPA asks, it proposes `instruction`, in the format the reflection request asks for (JSON by default in
    DSPy 3.5). For smoke runs and tests only: a real run uses a strong LM.
    """

    def __init__(self, instruction: str = SCRIPTED_INSTRUCTION) -> None:
        """Propose `instruction` on every request; `calls` counts the requests."""
        self.instruction = instruction
        self.calls = 0

    def complete(self, request: Request) -> Response:
        """Answer `request` with `instruction`, in the format the request asks for."""
        import json

        from dspy.lm15 import Message, Response, TextPart, Usage

        self.calls += 1
        system = request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ()))
        asked = system + "\n".join(m.text or "" for m in request.messages)
        if "JSON object" in asked:
            text = json.dumps({"new_instruction": self.instruction})
        elif "[[ ## new_instruction ## ]]" in asked:
            text = f"[[ ## new_instruction ## ]]\n{self.instruction}\n\n[[ ## completed ## ]]"
        elif "<new_instruction>" in asked:
            text = f"<new_instruction>\n{self.instruction}\n</new_instruction>"
        else:
            text = f"```\n{self.instruction}\n```"
        return Response(id=None, model="scripted-writer", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    def stream(self, request: Request) -> Iterator[StreamEvent]:
        """Stream the `complete` response as events."""
        from dspy.lm15 import response_to_events

        return response_to_events(self.complete(request))

    def close(self) -> None:
        """Do nothing: the scripted writer holds no resources."""


def scripted_writer(instruction: str = SCRIPTED_INSTRUCTION) -> dspy.LM:
    """Return an uncached dspy.LM whose engine is a `ScriptedWriter` proposing `instruction`."""
    return dspy.LM("scripted/writer", engine=ScriptedWriter(instruction), cache=False)
