"""GSM-Hard: GSM8K's test questions with larger numbers, the benchmark after synthetic arithmetic.

The dataset is `reasoning-machines/gsm-hard` on the Hugging Face hub (MIT): 1,319 rows of {"input", "code", "target"}.
`load_rows` downloads `gsmhardv2.jsonl` (1.1 MB) once, at a pinned revision with a checked sha256, into the implant cache
folder ($DSPY_IMPLANT_CACHE or ~/.cache/dspy-implant). `make_splits` shuffles the rows with a seed and returns train and
val sets that are disjoint by construction (no input repeats in the dataset).

Targets are floats: most are integers, many are negative or large (the numbers were replaced by bigger ones, which
leaves some answers fractional), and some carry float noise (3244047.0999999996). `metric` takes the last number of the
answer, as `arithmetic.metric` does, and counts it right within `TOLERANCE` of the target: integer targets need the
exact integer, fractional ones are right when rounded to 2 decimals. That is more lenient on fractional targets than
micromachines' `|pred - gold| <= 1e-6 * max(1, |gold|)`, because a chain-of-thought host writes money and averages to 2
decimals, so accuracies under the two rules are not comparable. Some targets are wrong: they come from the dataset's
`code` run on the changed numbers.

In the micromachines repo the calculator implant took Qwen3-0.6B-Base from 27% to 35% on GSM-Hard with no prompt
optimization: an 8-shot text prompt, `calc_s3` and its veto, raw completion. `examples/gsm_hard.py` measures what
ImplantOptimizer adds on top of the calculator, on this package's host (Qwen3-0.6B chat, DSPy's ChatAdapter, `calc_s4`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dspy

from dspy_implant.numbers import last_number

if TYPE_CHECKING:
    from collections.abc import Mapping

REVISION = "960448f73503112d4226baeb8eb41d3fb5ae2506"
URL = f"https://huggingface.co/datasets/reasoning-machines/gsm-hard/resolve/{REVISION}/gsmhardv2.jsonl"
SHA256 = "2032b0188a49ac0ec38cbe1e695e7d62d6dddc44bbb64f920728aca710e9ddef"
FILE = "gsm_hard_v2.jsonl"
TOLERANCE = 0.005  # 2-decimal rounding; integer targets then need the exact integer

SCRIPTED_INSTRUCTION = (
    "Solve the math word problem step by step. Write every calculation on its own line as 'We compute A op B =' with the "
    "two numbers and the operator written as + - * or /, and stop right after '=': a calculator writes the exact result "
    "there. Use those results in the next steps. In the answer, give only the final number, digits only, with a leading "
    "minus sign if it is negative."
)


def load_rows(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return GSM-Hard's rows, downloading the pinned file into `cache_dir` (default: the implant cache folder) once."""
    from dspy_implant.implants import default_cache_dir

    path = Path(cache_dir or default_cache_dir()) / FILE
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw = r.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != SHA256:
            msg = f"GSM-Hard download from {URL} has sha256 {digest}, expected {SHA256}"
            raise ValueError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def example(row: Mapping[str, Any]) -> dspy.Example:
    """Return one row as dspy.Example(question=..., answer=<the target as text>, target=<the float>) with `question` as input."""
    target = float(row["target"])
    return dspy.Example(question=row["input"], answer=format_number(target), target=target).with_inputs("question")


def format_number(x: float) -> str:
    """Write a number as a person would: '1379135', '-673649', '14053029.67', '3244047.1'."""
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}".rstrip("0").rstrip(".")


def make_splits(n_train: int, n_val: int, *, seed: int = 0, cache_dir: str | Path | None = None) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Train and val sets: the rows shuffled with `seed`, the first `n_train` for training and the next `n_val` hidden."""
    rows = load_rows(cache_dir)
    if n_train + n_val > len(rows):
        msg = f"n_train + n_val = {n_train + n_val}, but GSM-Hard has {len(rows)} rows"
        raise ValueError(msg)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)  # noqa: S311 - a seeded split, not cryptography
    picked = [example(rows[i]) for i in order[: n_train + n_val]]
    return picked[:n_train], picked[n_train:]


def parse_number(text: object) -> float | None:
    """Return the last number in `text` (`numbers.last_number`: thousands separators, Unicode minus), or None."""
    last = last_number(text)
    return None if last is None else float(last)


def metric(example: dspy.Example, pred: dspy.Prediction,
           trace: list[Any] | None = None, pred_name: str | None = None, pred_trace: list[Any] | None = None) -> dspy.Prediction:  # noqa: ARG001 - GEPA's feedback-metric signature
    """Score 1 if the answer's last number is within TOLERANCE of the target; the feedback names the gold value."""
    answer = getattr(pred, "answer", None)
    got = parse_number(answer)
    gold = float(example.get("target", example.answer))
    if got is not None and abs(got - gold) <= TOLERANCE:
        return dspy.Prediction(score=1.0, feedback=f"Correct: the answer is {example.answer}.")
    said = "no number" if got is None else format_number(got)
    return dspy.Prediction(score=0.0, feedback=f"Wrong: the correct answer is {example.answer}, but the answer field gave {said} "
                                                f"({str(answer or '').strip()[:80]!r}).")
