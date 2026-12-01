"""ImplantOptimizer end to end with a fake backend and a fake reflection LM (no model): steps 1-5 and the budget.

The fake student answers 'What is a + b?' correctly only when calc_s4 is attached AND its instructions contain
TRIGGER; only then does the calculator 'fire'. sum_fn is attached too but never fires. The fake writer always proposes
an instruction with TRIGGER, so GEPA can only gain by adopting it."""

import json

import dspy
import pytest

from dspy_implant import ImplantOptimizer, ImplantProgram

from fakes import FakeBackend, fake_writer, sums

INSTRUCTION = "Use the calculator: TRIGGER. Answer with the number only."


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


def run(tmp_path, *, max_passes=6, word="TRIGGER", valset=True, **kw):
    backend = FakeBackend(concurrency=2, require_word=word)
    writer, engine = fake_writer(INSTRUCTION)
    opt = ImplantOptimizer(exact, writer_lm=writer, student_model=backend, machines=["calc_s4", "sum_fn"], max_passes=max_passes, holdout=4,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 40, "reflection_minibatch_size": 2}, **kw)
    compiled = opt.compile(dspy.Predict("question -> answer"), trainset=sums(12), valset=sums(6, start=100) if valset else None)
    return compiled, backend, engine


def test_compile_runs_all_five_steps_and_accounts_the_budget(tmp_path):
    compiled, backend, engine = run(tmp_path)
    rep = compiled.implant_report
    run_dir = tmp_path / "run"

    # 1. baseline: no implants, holdout
    assert rep["baseline"]["holdout_score"] == 0.0
    assert rep["passes"][0]["label"] == "baseline"
    assert rep["passes"][0]["implants"] == []
    # 2+3. GEPA ran with the pool attached and adopted the writer's instruction
    (after,) = rep["gepa"]["instructions_after"].values()  # one predictor
    (before,) = rep["gepa"]["instructions_before"].values()
    assert engine.calls >= 1
    assert "TRIGGER" in after
    assert "TRIGGER" not in before
    assert rep["gepa"]["budget"] == {"max_metric_calls": 40}
    assert rep["gepa"]["metric_calls_used"] <= 40
    # 4. pruning: sum_fn never fired, dropped without a pass; calc_s4 ablated once, kept
    pr = rep["pruning"]
    assert pr["pool_holdout_score"] == 1.0
    assert "never fired" in pr["dropped"]["sum_fn"]
    assert pr["contributions"] == {"calc_s4": 1.0}
    assert compiled.implants == ("calc_s4",)
    assert rep["implants"] == ["calc_s4"]
    assert json.loads((run_dir / "selection.json").read_text())["implants"] == ["calc_s4"]
    # 5. final check, plus both arms while passes remain
    fc = rep["final_check"]
    assert fc["original"]["score"] == 0.0
    assert fc["compiled"]["score"] == 1.0
    assert fc["paired"]["gain"] == 1.0
    assert fc["chosen"] == "compiled"
    assert fc["arms"]["prompt_only"]["summary"]["score"] == 0.0
    assert fc["arms"]["implants_only"]["summary"]["score"] == 0.0
    # budget: baseline, pool, one ablation, two arms = 5 of 6; GEPA's calls are not passes
    assert [p["label"] for p in rep["passes"]] == ["baseline", "pool", "without:calc_s4", "arm:prompt_only", "arm:implants_only"]
    assert [p["k"] for p in rep["passes"]] == [1, 2, 3, 4, 5]
    assert rep["passes"][3]["split"] == "valset"
    assert rep["budget"]["passes_used"] == 5
    assert rep["budget"]["max_passes"] == 6
    assert sorted(p.name for p in (run_dir / "passes").iterdir()) == ["k001.jsonl", "k002.jsonl", "k003.jsonl"]
    assert {p.name for p in (run_dir / "final_check").iterdir()} >= {"original.jsonl", "compiled.jsonl", "prompt_only.jsonl", "implants_only.jsonl"}
    assert json.loads((run_dir / "report.json").read_text())["implants"] == ["calc_s4"]
    assert any((run_dir / "gepa").iterdir())

    # the compiled program: the optimized prompt, ChatAdapter, its implants re-attached when called
    assert isinstance(compiled, ImplantProgram)
    assert isinstance(compiled._adapter, dspy.ChatAdapter)
    backend.set_implants([])
    assert compiled(question="What is 40 + 41?").answer.strip() == "81"
    assert backend.implants == ("calc_s4",)
    man = compiled.implant_manifest
    assert man["machines"] == ["calc_s4"]
    assert man["host"] == "fake/host"
    assert man["adapter"] == "ChatAdapter"
    assert man["versions"]["dspy-implant"]
    assert man["versions"]["micromachines_commit"].startswith("ce65d7f")


def test_a_short_budget_stops_cleanly(tmp_path):
    compiled, _backend, _ = run(tmp_path, max_passes=2)
    rep = compiled.implant_report
    assert [p["label"] for p in rep["passes"]] == ["baseline", "pool"]
    assert rep["pruning"]["contributions"] == {"calc_s4": None}
    assert "ran out" in rep["pruning"]["note"]
    assert compiled.implants == ("calc_s4",)  # fired but not ablated: kept
    assert "arms" not in rep["final_check"]
    assert rep["final_check"]["paired"]["gain"] == 1.0
    assert rep["budget"]["passes_used"] == 2


def test_no_gain_keeps_no_implants(tmp_path):
    compiled, _, _ = run(tmp_path, word="NEVER-PROPOSED")
    rep = compiled.implant_report
    assert rep["pruning"]["pool_holdout_score"] == 0.0
    assert set(rep["pruning"]["dropped"]) == {"calc_s4", "sum_fn"}
    assert compiled.implants == ()
    assert rep["final_check"]["paired"]["gain"] == 0.0


def test_fallback_if_worse_returns_the_original(tmp_path, monkeypatch):
    from dspy_implant import harness

    real = harness.Harness.final_check

    def worse(self, original, compiled, **kw):  # pretend the compiled program lost on valset
        return real(self, compiled, original, **kw)

    monkeypatch.setattr(harness.Harness, "final_check", worse)
    compiled, _, _ = run(tmp_path, fallback_if_worse=True)
    assert compiled.implant_report["final_check"]["fallback"]
    assert compiled.implants == ()
    assert all("TRIGGER" not in text for text in compiled.implant_report["instructions"].values())


def test_no_valset_skips_the_final_check(tmp_path):
    compiled, _, _ = run(tmp_path, valset=False)
    assert "final_check" not in compiled.implant_report
    assert compiled.implants == ("calc_s4",)


def test_argument_checks(tmp_path):
    with pytest.raises(ValueError, match="rl_steps >= 1"):  # v0.3: freeze_host=False trains the host with RL
        ImplantOptimizer(exact, student_model=FakeBackend(), freeze_host=False)
    with pytest.raises(ValueError, match="need freeze_host=False"):
        ImplantOptimizer(exact, student_model=FakeBackend(), rl_steps=3)
    with pytest.raises(ValueError, match="holdout"):
        ImplantOptimizer(exact, student_model=FakeBackend(), holdout=0)
    with pytest.raises(ValueError, match="both in the 'calc' family"):
        ImplantOptimizer(exact, student_model=FakeBackend(), machines=["calc_s3", "calc_s4"])
    with pytest.raises(ValueError, match="writer_lm"):
        ImplantOptimizer(exact, student_model=FakeBackend()).compile(dspy.Predict("question -> answer"), trainset=sums(8))
    assert ImplantOptimizer(exact, student_model=FakeBackend()).pool == ("calc_s4", "sum_fn", "expr_n", "liesnat", "boolnat", "navnat", "time_n", "track_nat", "logic_nat")
