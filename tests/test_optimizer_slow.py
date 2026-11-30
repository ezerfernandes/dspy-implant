"""A tiny real ImplantOptimizer run on Qwen/Qwen3-0.6B (fp32, CPU). Run with --run-slow; about 20-30 minutes here.

Calculator pool, 16 practice + 8 holdout + 8 val multiplication items, max_passes=3, a small GEPA budget. The writer is a
scripted reflection LM (a fixed instruction), so the run needs no paid API. It uses the cached veto and write directions
(see tests/test_registry_slow.py).
"""

import json
import os
import random
import re

import pytest

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

INSTRUCTION = ("Multiply the two numbers from the question. In the reasoning, write exactly one sentence of the form "
               "'We compute A × B =' with the two numbers, and stop right after '=': a calculator writes the exact product "
               "there. Then put that product, digits only, in the answer.")


def items(n, rng):
    import dspy

    out = []
    for _ in range(n):
        a, b = rng.randint(100, 999), rng.randint(100, 999)
        out.append(dspy.Example(question=f"What is {a} × {b}?", answer=str(a * b)).with_inputs("question"))
    return out


def exact(example, pred):
    s = re.sub(r"(?<=\d),\s?(?=\d{3}\b)", "", str(pred.answer or ""))
    nums = re.findall(r"-?\d+", s)
    return float(bool(nums) and nums[-1] == example.answer)


def test_tiny_real_run_writes_report(tmp_path):
    import dspy

    from dspy_implant import ImplantBackend, ImplantOptimizer

    from fakes import fake_writer

    rng = random.Random(0)
    trainset, valset = items(24, rng), items(8, rng)
    backend = ImplantBackend("Qwen/Qwen3-0.6B", device=DEVICE, dtype="float32", temperature=0.0, max_tokens=256, batch_size=8)
    writer, _engine = fake_writer(INSTRUCTION)
    opt = ImplantOptimizer(exact, writer_lm=writer, student_model=backend, machines=["calc_s4"], max_passes=3, holdout=8,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 20, "reflection_minibatch_size": 3})
    compiled = opt.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)

    report = json.loads((tmp_path / "run" / "report.json").read_text())
    print(json.dumps({k: report[k] for k in ("baseline", "implants", "pruning")} | {"final_check": report["final_check"]["paired"],
                                                                                       "gepa": {k: report["gepa"].get(k) for k in ("metric_calls_used", "best_holdout_score")}},
                     indent=1, default=str))
    assert report["splits"] == {"practice": 16, "holdout": 8, "valset": 8}
    assert report["budget"]["passes_used"] <= 3
    assert [p["label"] for p in report["passes"]][:2] == ["baseline", "pool"]
    assert report["gepa"]["metric_calls_used"] <= 20 + 8  # GEPA may finish the evaluation it started
    assert set(report["final_check"]) >= {"original", "compiled", "paired", "chosen"}
    assert report["manifest"]["host"] == "Qwen/Qwen3-0.6B"
    assert report["manifest"]["adapter"] == "ChatAdapter"
    assert compiled.implant_report["run_dir"] == str((tmp_path / "run").resolve())
    pred = compiled(question="What is 514 × 902?")
    assert isinstance(pred.answer, str)
