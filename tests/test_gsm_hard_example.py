"""examples/gsm_hard.py without a model: its options, and its summary of a compile report made on the fake host
(tests/fakes.py: right with the calculator attached, off by one without it). Also `harness.paired_arms`, which the
summary uses to pair the compiled program with the calculator alone."""

import importlib.util
import json
from pathlib import Path

import pytest

from dspy_implant import ImplantOptimizer
from dspy_implant.harness import paired_arms

from fakes import FakeBackend, fake_writer, sums

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("gsm_hard_example", EXAMPLES / "gsm_hard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


def compile_report(tmp_path, backend, max_passes=8):
    writer, _ = fake_writer("Write the sum.")
    opt = ImplantOptimizer(exact, writer_lm=writer, student_model=backend, machines=["calc_s4"], max_passes=max_passes, holdout=4,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 20, "reflection_minibatch_size": 2})
    import dspy

    return opt.compile(dspy.Predict("question -> answer"), trainset=sums(12), valset=sums(6, start=100)).implant_report


def test_smoke_and_full_defaults(example):
    smoke = example.parse_args(["--smoke", "--writer-model", "scripted"])
    assert (smoke.n_train, smoke.holdout, smoke.n_val, smoke.machines, smoke.max_tokens, smoke.max_passes) == (12, 4, 8, ["calc_s4"], 384, 6)
    full = example.parse_args(["--writer-model", "opencode-go/deepseek-v4.1-flash"])
    assert (full.n_train, full.holdout, full.n_val, full.machines, full.max_tokens) == (200, 0.25, 300, ["calc_s4"], 512)
    assert example.parse_args(["--writer-model", "x", "--machines", "all"]).machines == "all"


def test_the_summary_pairs_the_compiled_program_with_the_calculator_alone(example, tmp_path):
    rep = compile_report(tmp_path, FakeBackend())
    s = example.summarize(rep, example.parse_args(["--smoke", "--writer-model", "scripted"]), "fake")
    assert s["implants"] == ["calc_s4"]
    assert (s["valset_original"], s["valset_implants_only"], s["valset_compiled"]) == (0.0, 1.0, 1.0)
    assert s["vs_original"] == {"gain": 1.0, "ci95": [1.0, 1.0], "items": 6, "improved": 6, "worsened": 0, "ci_excludes_zero": True}
    assert s["vs_implants_only"] == {"gain": 0.0, "ci95": [0.0, 0.0], "items": 6, "improved": 0, "worsened": 0, "ci_excludes_zero": False}
    assert s["fired_share"] == 1.0
    assert s["failures"]["compiled"]["program_error"] == 0
    lines = example.report_lines(s)
    assert lines[0] == ("valset (6 items): original 0.000 -> compiled 1.000; paired gain +1.000, 95% CI [+1.000, +1.000] (excludes 0); "
                        "improved 6, worsened 0")
    assert lines[1] == ("calculator alone (default prompt + calc_s4) 1.000 -> compiled 1.000; paired gain +0.000, 95% CI [+0.000, +0.000] "
                        "(includes 0); improved 0, worsened 0")
    json.dumps(s)


def test_without_a_kept_calculator_the_summary_says_so(example, tmp_path):
    rep = compile_report(tmp_path, FakeBackend(require_word="NEVER"))  # the calculator never fires, so pruning drops it
    s = example.summarize(rep, example.parse_args(["--smoke", "--writer-model", "scripted"]), "fake")
    assert (s["implants"], s["vs_implants_only"], s["valset_implants_only"]) == ([], None, None)
    assert example.report_lines(s)[1] == "no calculator comparison: pruning kept no implant, so the compiled program is the optimized prompt alone"


def test_a_skipped_implants_only_arm_is_reported(example, tmp_path):
    rep = compile_report(tmp_path, FakeBackend(), max_passes=3)  # baseline, pool and the ablation: no pass left for the arms
    s = example.summarize(rep, example.parse_args(["--smoke", "--writer-model", "scripted"]), "fake")
    assert (s["implants"], s["vs_implants_only"], s["arms"]) == (["calc_s4"], None, {})
    assert example.report_lines(s)[1] == "no calculator comparison: the implants-only arm did not run (no pass left)"


def test_the_smoke_budget_leaves_room_for_both_optional_arms(example):
    assert example.SMOKE["max_passes"] >= 5  # baseline, pool, the calculator's ablation, then prompt_only and implants_only


def test_paired_arms_pairs_two_final_check_arms_by_item(tmp_path):
    folder = tmp_path / "final_check"
    folder.mkdir()
    for arm, scores in (("compiled", [1, 1, 0, 1]), ("implants_only", [0, 1, 1, 0])):
        (folder / f"{arm}.jsonl").write_text("".join(json.dumps({"id": f"val_{i}", "sample": 0, "score": s}) + "\n" for i, s in enumerate(scores)))
    p = paired_arms(tmp_path, "implants_only")
    assert (p["gain"], p["items"], p["improved"], p["worsened"]) == (0.25, 4, 2, 1)
    assert p["ci95"][0] < 0.25 < p["ci95"][1]
    assert paired_arms(tmp_path, "compiled", "implants_only")["gain"] == -0.25
