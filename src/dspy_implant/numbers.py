"""Reading numbers out of model answers: one rule for the arithmetic metric and the implant feedback.

Answers often restate the question ('582 × 193 = 112326'), so the answer is the last number. Thousands separators are
merged ('112,326', '112, 326', '112 326', never across a line break), and the Unicode minus sign U+2212 ('−', which the
arithmetic generator uses for subtraction) counts as '-'.
"""

from __future__ import annotations

import re

THOUSANDS = re.compile(r"(?<=\d)(?:, ?| )(?=\d{3}\b)")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
MINUS_SIGNS = str.maketrans({"−": "-"})


def normalize(text: object) -> str:
    """Unicode minus to '-', thousands separators removed."""
    return THOUSANDS.sub("", str(text or "").translate(MINUS_SIGNS))


def numbers(text: object) -> list[str]:
    """Every number in `text`, after `normalize`, as written ('-333', '112326', '463628.0')."""
    return NUMBER.findall(normalize(text))


def last_number(text: object) -> str | None:
    """Return the answer in `text`: its last number after `normalize`, or None if it has none."""
    found = numbers(text)
    return found[-1] if found else None
