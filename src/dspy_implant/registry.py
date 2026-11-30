"""Which micromachines can be attached, how they group into families, and how to trigger each one.

Variants of one machine read the same trigger and write on the same span, and their writes add, so at most one machine
per family may be attached. `machines="all"` means the default machine of every family. The families and defaults come
from the spike (docs/notes/spike-qwen3-chat.md, Q2, Q3 and Q5). The calculator's default is `calc_s4` with the solved veto
and `zero_os=False`: it fires on 'a * b =', 'a × b =' and 'a*b=', and its dotveto stops the host from appending '.0'.

`trigger_text(name)` is what the GEPA feedback tells the student about a machine: what to write so that it fires, and
what it then writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

# family -> its members, default first. Across families, upstream designs the arithmetic machines to split the work
# (sum answers only where the calculator is silent; expr only with a '*' plus 3 numbers, a unary minus or outer brackets).
# Checked on Qwen3-0.6B with calc_s4 and expr_n attached together (tests/test_registry_slow.py): on 'A = 3 + 4 * 2 =' the
# completion is ' 11' (no garbled digits), and on 'We compute 582 * 193 =' only calc_s4 writes (' 112326').
FAMILIES: dict[str, tuple[str, ...]] = {
    "calc": ("calc_s4", "calc_s3", "calc", "calc_s", "calc_s2"),
    "sum": ("sum_fn", "sum_f", "sum"),
    "expr": ("expr_n", "expr"),
    "lies": ("liesnat",),
    "bool": ("boolnat",),
    "nav": ("navnat",),
    "time": ("time_n",),
    "track": ("track_nat",),
    "logic": ("logic_nat",),
}

# specs that exist in micromachines.SPECS but cannot be linked to a host (spike, Q5)
BROKEN: dict[str, str] = {
    "calc": "its reader cannot be solved on Qwen3: its symbol OS, the tag token '<|box_start|>', is not linearly separable "
            "from the rest of the vocabulary; use calc_s4 or calc_s3",
    "calc_s": "its spec lists symbol 'CSN' in syms but gives it no text (only calc_s3 adds it); use calc_s3 or calc_s4",
    "calc_s2": "its spec lists symbol 'CSN' in syms but gives it no text (only calc_s3 adds it); use calc_s3 or calc_s4",
}


@dataclass(frozen=True)
class Trigger:
    """How the student makes a machine fire.

    `text` is written for the GEPA feedback; `example` is a string that ends at the point where the machine writes
    (checked on Qwen3-0.6B by the slow registry test).
    """

    text: str
    example: str | None


_CALC = Trigger(
    "Calculator: write the arithmetic as `a * b =` (also `a × b =`, `a*b=`, `+`, `-`, `/`; signed decimals allowed), after "
    "a word and a space, a colon or a newline. The calculator then writes the exact result after `=`; stop after the "
    "number. An expression written right at the start of an output field is not read, so put words before it, e.g. "
    "`We compute 582 * 193 =`.",
    "We compute 582 * 193 =",
)
_SUM = Trigger(
    "Sum machine: write a signed integer sum with brackets or at least three terms, ending with `=`, after a start word "
    "such as `is`, `gives`, a colon or a newline, e.g. `A = (-1 + 2 + 45) =`. The machine writes the space and the value "
    "after `=`.",
    "A = (-1 + 2 + 45) =",
)
_EXPR = Trigger(
    "Expression machine: write 2 to 4 signed single-digit numbers joined by + - * (at least one *), with three numbers, a "
    "unary minus or one outer pair of brackets, ending with `=`, e.g. `A = 3 + 4 * 2 =`. The machine writes the space "
    "and the value (usual precedence) after `=`.",
    "A = 3 + 4 * 2 =",
)
TRIGGERS: dict[str, Trigger] = {
    "calc_s4": _CALC,
    "calc_s3": _CALC,
    "sum_fn": _SUM,
    "sum_f": _SUM,
    "sum": Trigger(_SUM.text.replace("ending with `=`,", "ending with `= ` (you write the space after `=`),")
                   .replace("The machine writes the space and the value after `=`.", "The machine then writes the value."), "A = (-1 + 2 + 45) = "),
    "expr_n": _EXPR,
    "expr": _EXPR,
    "liesnat": Trigger(
        "Web of lies: follow the chain one sentence at a time as `... that Y lies, if X says Y lies, then X`; the machine "
        "writes ` tells` or ` lies` after `then X`. End with `... that Z tells the truth. So the answer is` and it writes "
        "` Yes` or ` No`.",
        "We know from above that Fidel lies, if Jerry says Fidel lies, then Jerry",
    ),
    "boolnat": Trigger(
        "Boolean evaluator: write the expression between two `=` signs, `A = not ( True ) and False =`; the machine writes "
        "` True` or ` False` after the second `=`.",
        "A = not not True =",
    ),
    "navnat": Trigger(
        "Navigation: keep a state line `(X, Y), facing the positive y-axis.` and write each step as `(k) <instruction>:`; "
        "the machine writes the new state after the colon. At `Since` it writes the final position.",
        "(0) Start: (0, 0), facing the positive y-axis.\n(1) Take 3 steps forward:",
    ),
    "time_n": Trigger(
        "Schedule: for a question listing when someone woke up, their sightings, the closing time and options `(A) ...`, "
        "write `So the answer is (` and the machine writes the letter of the one free interval.",
        "Q: Today, Susan went to the beach. Between what times could they have gone?\nWe know that:\nSusan woke up at 7am.\n"
        "Linda saw Susan walking in the park from 7am to 11am.\nJohn saw Susan buying a phone from 11am to 3pm.\n"
        "The beach was closed after 9pm.\nBetween what times could Susan have gone to the beach?\nOptions:\n(A) 3pm to 9pm\n"
        "(B) 7am to 11am\n(C) 11am to 3pm\n(D) 7am to 3pm\nA: Let's think step by step. So the answer is (",
    ),
    "track_nat": Trigger(
        "Swap tracking: for a question where people swap items (`Alice and Bob swap balls`), write `So the answer is (` and "
        "the machine writes the letter of the item the asked person ends with.",
        "Q: Alice, Bob, and Claire are playing a game. At the start of the game, they are each holding a ball: Alice has a "
        "red ball, Bob has a blue ball, and Claire has a green ball.\nAs the game progresses, pairs of players trade balls. "
        "First, Alice and Bob swap balls. Then, Claire and Alice swap balls. Finally, Bob and Claire swap balls. At the end "
        "of the game, Alice has the\nOptions:\n(A) red ball\n(B) blue ball\n(C) green ball\nA: Let's think step by step. "
        "So the answer is (",
    ),
    "logic_nat": Trigger(
        "Ordering puzzle: start the answer with `A: Let's think` and end it with `So the answer is (`; the machine solves "
        "the ordering from the question's clues and writes the option letter.",
        None,
    ),
}


def family_of(name: str) -> str:
    """Return the family of a machine. A machine outside FAMILIES (e.g. one a writer built) is its own family."""
    for fam, members in FAMILIES.items():
        if name in members:
            return fam
    return name


def default_machines() -> tuple[str, ...]:
    """Return the default machine of every family: what `machines="all"` attaches."""
    return tuple(members[0] for members in FAMILIES.values())


def resolve_machines(machines: str | Iterable[str]) -> tuple[str, ...]:
    """Validate `machines` (a list of spec names, or "all") and return the names to attach.

    Raises ValueError for an unknown name, a broken spec, a repeated name, or two machines from one family.
    """
    from micromachines import SPECS

    if isinstance(machines, str):
        if machines != "all":
            msg = f"machines must be a list of machine names or 'all', not {machines!r}"
            raise ValueError(msg)
        return default_machines()
    names = tuple(machines)
    for n in names:
        if n not in SPECS:
            msg = f"unknown machine {n!r}; known machines: {', '.join(sorted(SPECS))}"
            raise ValueError(msg)
        if n in BROKEN:
            msg = f"machine {n!r} cannot be attached: {BROKEN[n]}"
            raise ValueError(msg)
    seen: dict[str, str] = {}
    for n in names:
        fam = family_of(n)
        if fam in seen:
            what = f"{n!r} is listed twice" if seen[fam] == n else f"{seen[fam]!r} and {n!r} are both in the {fam!r} family"
            msg = f"{what}: variants of one machine write on the same span and their writes add, so attach at most one per family"
            raise ValueError(msg)
        seen[fam] = n
    return names


def needs_veto(name: str) -> bool:
    """Machines that end their numbers with the solved veto direction (micromachines.VETO_MACHINES)."""
    from micromachines import VETO_MACHINES

    return name in VETO_MACHINES


def describe(name: str) -> str:
    """One line about what a machine computes (micromachines.DESCRIPTION, or its family default's for a variant)."""
    from micromachines import DESCRIPTION

    if name in DESCRIPTION:
        return DESCRIPTION[name]
    default = FAMILIES.get(family_of(name), (name,))[0]
    return f"variant of {default}: {DESCRIPTION[default]}" if default in DESCRIPTION else f"machine {name}"


def trigger_text(name: str) -> str | None:
    """Return what the student should write to make `name` fire (None for a machine without one)."""
    t = TRIGGERS.get(name)
    return t.text if t else None
