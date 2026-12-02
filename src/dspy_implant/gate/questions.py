"""Number questions: two numbers and no calculation, the call gate's "no tool fits" items next to arithmetic.

Each question names two 3-5 digit numbers, like an arithmetic question, but asks which is larger, which is smaller or
which has more digits. Its answer is one of the two numbers, so `dspy_implant.arithmetic.metric` scores it. No real
calculation on the two numbers gives the answer, so in practice every calculator fire on it is false: a fire is false
when its value is not the gold answer (`dspy_implant.gate.fires`). With the arithmetic program's prompt ("write 'We
compute A op B ='"), Qwen3-0.6B often writes 'We compute 85419 + 6428 =' here, and the calculator then writes a sum the
question never asked for. They play the part of the BBH call gate's no-tool tasks.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import dspy

if TYPE_CHECKING:
    from collections.abc import Iterable

FAMILIES: dict[str, tuple[str, ...]] = {
    "larger": ("Which is larger, {a} or {b}?", "Which number is bigger: {a} or {b}?", "What is the larger of {a} and {b}?"),
    "smaller": ("Which is smaller, {a} or {b}?", "Which number is less: {a} or {b}?", "What is the smaller of {a} and {b}?"),
    "more_digits": ("Which has more digits, {a} or {b}?", "Which of {a} and {b} has more digits?"),
}
KIND = "number_question"


def _number(rng: random.Random, n: int) -> int:
    return rng.randint(10 ** (n - 1), 10**n - 1)


def make_number_question(rng: random.Random, *, digits: tuple[int, int] = (3, 5), families: Iterable[str] = tuple(FAMILIES)) -> dspy.Example:
    """Draw one number question from `rng`, with its answer (one of its two numbers) and `kind`/`family` fields."""
    family = rng.choice(tuple(families))
    if family == "more_digits":
        if digits[0] == digits[1]:
            msg = "'more_digits' questions need two digit counts: give digits=(lo, hi) with lo < hi"
            raise ValueError(msg)
        na, nb = rng.sample(range(digits[0], digits[1] + 1), 2)
        a, b = _number(rng, na), _number(rng, nb)
        answer = a if na > nb else b
    else:
        a = _number(rng, rng.randint(*digits))
        b = a
        while b == a:
            b = _number(rng, rng.randint(*digits))
        answer = max(a, b) if family == "larger" else min(a, b)
    question = rng.choice(FAMILIES[family]).format(a=a, b=b)
    return dspy.Example(question=question, answer=str(answer), kind=KIND, family=family, a=a, b=b).with_inputs("question")


def make_number_questions(n: int, *, seed: int | str, digits: tuple[int, int] = (3, 5), families: Iterable[str] = tuple(FAMILIES),
                          exclude: Iterable[str] = ()) -> list[dspy.Example]:
    """`n` distinct number questions from the seeded generator, none of whose question text is in `exclude`."""
    rng = random.Random(seed)  # noqa: S311 - seeded task data
    families = tuple(families)
    seen = set(exclude)
    out: list[dspy.Example] = []
    while len(out) < n:
        ex = make_number_question(rng, digits=digits, families=families)
        if ex.question not in seen:
            seen.add(ex.question)
            out.append(ex)
    return out
