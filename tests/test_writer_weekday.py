"""examples/writer_weekday.py without a model: its options, and its summary of a compile report (made with the writer
phase's fake host and session, tests/test_writer_phase.py)."""

import importlib.util
from pathlib import Path

import pytest
from test_writer_phase import FakeSession, compile_with_writer, restore_registries  # noqa: F401 - the fixture resets the registries

from dspy_implant import weekday

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example():
    return load("writer_weekday")


def test_smoke_and_full_defaults(example):
    smoke = example.parse_args(["--smoke", "--writer-model", "scripted"])
    assert (smoke.n_train, smoke.holdout, smoke.n_val, smoke.machines, smoke.session_passes) == (12, 4, 8, ["calc_s4"], 2)
    full = example.parse_args(["--writer-model", "opencode-go/deepseek-v4.1-flash", "--machines", "calc_s4,time_n", "--holdout", "0.25"])
    assert (full.n_train, full.holdout, full.n_val, full.machines, full.max_tokens) == (64, 0.25, 300, ["calc_s4", "time_n"], 512)
    assert example.parse_args(["--writer-model", "x"]).machines == "all"
    assert example.FULL["n_train"] + example.FULL["n_val"] <= weekday.N_QUESTIONS


def test_the_scripted_writer_is_the_weekday_one(example):
    lm = example._writer_smoke().make_writer("scripted", scripted=weekday.scripted_writer)
    assert isinstance(lm.engine, weekday.ScriptedWriter)


def test_the_summary_reports_both_pairs_and_the_writer_machine(example, tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession())
    args = example.parse_args(["--smoke", "--writer-model", "scripted"])
    s = example.summarize(compiled.implant_report, args, "scripted")
    (joined,) = s["writer_machines"]
    assert joined.startswith("adder_")
    assert s["implants"] == [joined]
    assert (s["valset_original"], s["valset_library_only"], s["valset_compiled"]) == (0.0, 0.0, 1.0)
    assert s["vs_original"] == {"gain": 1.0, "ci95": [1.0, 1.0], "items": 6, "improved": 6, "worsened": 0, "ci_excludes_zero": True}
    assert s["vs_library_only"] == s["vs_original"]  # the fake host's library-only program is no better than the original
    assert list(s["arms"]) == ["library_only", "prompt_only", "implants_only"]
    lines = example.report_lines(s)
    assert lines[0] == ("valset (6 items): original 0.000 -> compiled 1.000; paired gain +1.000, 95% CI [+1.000, +1.000] (excludes 0); "
                        "improved 6, worsened 0")
    assert lines[1].startswith("library only (step 4) 0.000 -> compiled 1.000; paired gain +1.000")
    assert lines[-1] == f"OK: the compiled program uses the writer-built machine(s) ['{joined}']"


def test_without_a_kept_writer_machine_the_summary_says_why(example, tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(name="copy"))  # pruned again: step 4's result stands
    s = example.summarize(compiled.implant_report, example.parse_args(["--smoke", "--writer-model", "scripted"]), "scripted")
    assert (s["writer_machines"], s["vs_library_only"], s["valset_library_only"]) == ([], None, None)
    lines = example.report_lines(s)
    assert lines[1] == "no library-only comparison: no new machine survived the second pruning: step 4's program and implants are kept"
    assert lines[-1] == "NOT OK: the compiled program uses no writer-built machine"
