"""Weekday arithmetic: v0.2's example task, which no library machine covers.

"Today is Tuesday. What day of the week will it be in 17 days?" -> "Friday". `make_examples` draws seeded questions
with 2 to 59 days, as `examples/writer_smoke.py` did, so there are 7 x 58 = 406 distinct questions; `make_splits`
returns train and val sets with no question twice. `metric` scores 1 when the last day the answer names is the right
one (answers often restate the trigger, 'Wednesday + 34 = Tuesday', as `arithmetic.metric` takes the last number), and
its feedback names the right day.

`scripted_writer` is an offline stand-in for the writer LM in both roles it has in `compile`: GEPA's reflection LM,
which always proposes `SCRIPTED_INSTRUCTION`, and the machine-building session, which registers `MACHINE` in the
sandboxed kernel, verifies it on the host, chooses it and stops. `MACHINE` is a weekday adder written by hand, the way
a writer would write it in its kernel (with the kernel's names only), so a smoke run takes a working writer-built
machine through compile without any API call. It shows the plumbing; it is not a writer's result.
"""

from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING, Any

import dspy

from dspy_implant import arithmetic

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dspy.lm15 import Request, Response

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
QUESTION = "Today is {day}. What day of the week will it be in {k} days?"
MIN_DAYS, MAX_DAYS = 2, 59
N_QUESTIONS = len(DAYS) * (MAX_DAYS - MIN_DAYS + 1)
TASK_DESCRIPTION = "Answer weekday questions: which day of the week it will be in a given number of days."
TASK_START = "TASK. A DSPy program runs on a small frozen language model"  # how the machine-building session's prompt opens

DAY_NAME = re.compile(r"(?<![a-z])(" + "|".join(DAYS) + ")", re.IGNORECASE)
SCRIPTED_INSTRUCTION = (  # a fixed stand-in: an example result here ('... = Friday') made Qwen3-0.6B copy the example
    "Find the start day and the number of days in the question. In the reasoning, write exactly one line of the form "
    "'Tuesday + 17 =' (the start day, a plus sign, the number of days, an equals sign) and stop right after '=': a "
    "weekday machine writes the resulting day there. Then copy that day into the answer: the day name only."
)

# The scripted session's machine, sent verbatim as a kernel cell. Checked by tests/test_weekday.py (exactness, without
# the host) and tests/test_weekday_slow.py (every verification gate on Qwen/Qwen3-0.6B).
MACHINE = r"""# A weekday adder: on '<day> + <n> =' (n from 0 to 99, the spaces optional) the host writes the day n days later.
import re

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SYMS = [f"DAY{i}" for i in range(7)] + [f"D{d}" for d in range(10)] + ["PLUS", "SP", "EQ"]
SI = {s: i for i, s in enumerate(SYMS)}
NS, K = len(SYMS), 6
CLASSES = {"DAY": [f"DAY{i}" for i in range(7)], "D": [f"D{d}" for d in range(10)], "PLUS": ["PLUS"], "SP": ["SP"]}
# The token classes at offsets 1, 2, ... back from '=': 'Tuesday + 17 =' is 'Tuesday', ' +', ' ', '1', '7', ' ='.
LAYOUTS = [["D", "SP", "PLUS", "DAY"], ["D", "D", "SP", "PLUS", "DAY"], ["D", "PLUS", "DAY"], ["D", "D", "PLUS", "DAY"]]

def flag(net, offset, sym):                         # 1 if the token `offset` tokens back is `sym` (offset 0 = current)
    return net.inp(offset * NS + SI[sym])

def is_a(net, offset, cls):                         # 1 if that token is in class `cls` (a token is at most one symbol)
    return lsum(flag(net, offset, s) for s in CLASSES[cls])

def value(net, offset, cls):                        # the digit's value, or the day's index (0 = Monday)
    return lsum(i * flag(net, offset, s) for i, s in enumerate(CLASSES[cls]))

def build():
    n1 = Net(K * NS)                                # stack 1: the state is 'the current token is =' (unused by stack 2)
    state = n1.relu(flag(n1, 0, "EQ"))
    n2 = Net(K * NS + 1)                            # stack 2: everything is read from the window at '='
    hits, sums = [], []
    for layout in LAYOUTS:                          # the layouts exclude each other: at most one matches
        hit = n2.AND(flag(n2, 0, "EQ"), *(is_a(n2, o, c) for o, c in enumerate(layout, 1)))
        digits = [o for o, c in enumerate(layout, 1) if c == "D"]                    # units first
        total = value(n2, len(layout), "DAY") + lsum(10**i * value(n2, o, "D") for i, o in enumerate(digits))
        hits.append(hit)
        sums.append(n2.sel(total, hit, M=6 + 99))   # day + n if this layout matches, else 0
    s = lsum(sums)
    r = s - 7 * lsum(n2.ge(s, 7 * m) for m in range(1, 16))                          # (day + n) mod 7
    hit = lsum(hits)
    return compile_net(n1, [state]), compile_net(n2, [n2.AND(hit, n2.eq(r, d)) for d in range(7)])

spec = {"build": build, "syms": SYMS, "out": [f"O{i}" for i in range(7)], "key": "EQ", "K": K, "W": 4,
        "text": {**{f"DAY{i}": [f" {d}", d] for i, d in enumerate(DAYS)}, **{f"D{d}": str(d) for d in range(10)},
                 "PLUS": [" +", "+"], "SP": " ", "EQ": [" =", "="], **{f"O{i}": f" {d}" for i, d in enumerate(DAYS)}},
        "description": "writes the day of the week n days after a day, on '<day> + <n> =' (n from 0 to 99)"}

TRIGGER = re.compile(r"(?:^|(?<=\s))(" + "|".join(DAYS) + r") ?\+ ?(\d{1,2}) ?=$")

def reference(context):                             # what the machine must write after `context` ('' = stay silent)
    m = TRIGGER.search(context)
    return f" {DAYS[(DAYS.index(m.group(1)) + int(m.group(2))) % 7]}" if m else ""

NUMBERS = [0, 1, 2, 5, 6, 7, 9, 10, 13, 17, 20, 28, 34, 41, 59, 70, 77, 99]
firing = [f"{d} + {n} =" for d in DAYS for n in NUMBERS]
firing += [f"{d}+{n}=" for d in DAYS for n in (3, 12, 64)] + [f"{d} +{n} =" for d in DAYS[:3] for n in (4, 45)]
firing += [f"We compute {d} + {n} =" for d, n in zip(DAYS, (8, 15, 22, 36, 50, 61, 93))]
firing += ["Start: Friday + 03 =", "So:\nSaturday + 11 =", "Tuesday + 17 = Friday. Then Sunday + 9 ="]
silent = ["=", "+ 17 =", "Tuesday", "Tuesday + 17", "Tuesday + =", "Tuesday 17 =", "Tuesday - 17 =", "Tuesday + 117 =",
          "Tuesday + 17 = Friday", "17 + Tuesday =", "tuesday + 3 =", "Tuesday + 1.5 =", "x = 4 + 5 =",
          "It is Monday. 5 + 2 =", "Tuesday  + 17 =", "Tuesday + 17 = Friday."]
register_machine("weekday_add", spec, reference, firing + silent)
test_machine("weekday_add", ["Today is Tuesday. Tuesday + 17 =", "Sunday+1=", "Monday + 100 ="])"""


def make_example(rng: random.Random) -> dspy.Example:
    """Draw one question from `rng`, with the day of the week as `answer`."""
    day, k = rng.randrange(len(DAYS)), rng.randrange(MIN_DAYS, MAX_DAYS + 1)
    return dspy.Example(question=QUESTION.format(day=DAYS[day], k=k), answer=DAYS[(day + k) % len(DAYS)]).with_inputs("question")


def make_examples(n: int, seed: int = 0) -> list[dspy.Example]:
    """`n` questions from the seeded generator, repeats allowed (`examples/writer_smoke.py`'s practice set)."""
    rng = random.Random(seed)  # noqa: S311 - seeded synthetic questions, not cryptography
    return [make_example(rng) for _ in range(n)]


def make_splits(n_train: int, n_val: int, *, seed: int = 0) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Train and val sets from separate seeded streams, with no question twice in either or in both."""
    if n_train + n_val > N_QUESTIONS:
        msg = f"n_train + n_val = {n_train + n_val}, but there are only {N_QUESTIONS} distinct weekday questions"
        raise ValueError(msg)
    seen: set[str] = set()

    def draw(n: int, rng: random.Random) -> list[dspy.Example]:
        out: list[dspy.Example] = []
        while len(out) < n:
            ex = make_example(rng)
            if ex.question not in seen:
                seen.add(ex.question)
                out.append(ex)
        return out

    train = draw(n_train, random.Random(seed))  # noqa: S311 - seeded synthetic questions
    return train, draw(n_val, random.Random(f"val:{seed}"))  # noqa: S311


def last_day(text: object) -> str | None:
    """Return the last day of the week `text` names (case-insensitive), or None if it names none."""
    found = DAY_NAME.findall(str(text or ""))
    return found[-1].capitalize() if found else None


def metric(example: dspy.Example, pred: dspy.Prediction,
           trace: list[Any] | None = None, pred_name: str | None = None, pred_trace: list[Any] | None = None) -> dspy.Prediction:  # noqa: ARG001 - GEPA's feedback-metric signature
    """Score 1 if the last day the answer names is the right one; the feedback names the right day."""
    answer = getattr(pred, "answer", None)
    got = last_day(answer)
    if got == example.answer:
        return dspy.Prediction(score=1.0, feedback=f"Correct: the answer is {example.answer}.")
    return dspy.Prediction(score=0.0, feedback=f"Wrong: the answer is {example.answer}, but the answer field gave {got or 'no day'} "
                                                f"({str(answer or '').strip()[:80]!r}).")


def session_replies(instructions: str = SCRIPTED_INSTRUCTION) -> list[str]:
    """Return the scripted session's replies: register MACHINE, verify it, choose it with `instructions`, then final notes."""
    return [
        f"I register a weekday adder: on '<day> + <n> =' it writes the day n days later.\n```python\n{MACHINE}\n```",
        'I verify it on the host.\n```forward\n{"type": "verify", "machine": "weekday_add"}\n```',
        f"I choose it.\n```python\nchoose_machines(['weekday_add'], instructions={instructions!r})\n```",
        ("FINAL NOTES. The scripted writer registered, verified and chose weekday_add, a weekday adder written by hand (a "
         "stand-in for a writer's machine). Trigger: '<day> + <n> =', e.g. 'Tuesday + 17 =', after which it writes ' Friday'."),
    ]


class ScriptedWriter(arithmetic.ScriptedWriter):
    """An offline stand-in for the writer LM in both roles: GEPA's reflection LM and the machine-building session.

    A request that holds the session's task prompt gets the next scripted session reply ("Done." once they run out);
    any other request is GEPA's, and gets `instruction` as arithmetic.ScriptedWriter answers it.
    """

    def __init__(self, instruction: str = SCRIPTED_INSTRUCTION, session: Sequence[str] | None = None) -> None:
        """Propose `instruction` to GEPA; reply `session` in turn to the machine-building session (default: `session_replies`)."""
        super().__init__(instruction)
        self.session = list(session_replies(instruction) if session is None else session)
        self.session_turns = 0

    def complete(self, request: Request) -> Response:
        """Answer the session's requests from the script and GEPA's with the instruction."""
        from dspy.lm15 import Message, Response, TextPart, Usage

        if not any(TASK_START in (m.text or "") for m in request.messages):
            return super().complete(request)
        self.session_turns += 1
        text = self.session.pop(0) if self.session else "Done."
        return Response(id=None, model="scripted-writer", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))


def scripted_writer(instruction: str = SCRIPTED_INSTRUCTION, session: Sequence[str] | None = None) -> dspy.LM:
    """Return an uncached dspy.LM whose engine is a weekday `ScriptedWriter`."""
    return dspy.LM("scripted/writer", engine=ScriptedWriter(instruction, session), cache=False)
