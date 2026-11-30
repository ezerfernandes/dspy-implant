"""The eval harness with a fake backend (no model): splits, budget, paired stats, metric forms and the run folder."""

import json

import dspy
import pytest
from dspy_wsp import stats
from dspy_wsp.forward import item_seed

from dspy_implant.harness import BudgetExhausted, Harness, score_with

from fakes import FakeBackend, sums

PROGRAM = dspy.Predict("question -> answer")


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


def make(tmp_path, n=10, **kw):
    kw.setdefault("run_dir", tmp_path / "run")
    return Harness(kw.pop("backend", FakeBackend()), kw.pop("metric", exact), sums(n), **kw)


# --- splits ----------------------------------------------------------------------------
@pytest.mark.parametrize(("holdout", "sizes"), [(0, (10, 0)), (0.3, (7, 3)), (4, (6, 4))])
def test_split_sizes(tmp_path, holdout, sizes):
    h = make(tmp_path, holdout=holdout, valset=sums(5, start=100))
    assert (len(h.practice), len(h.holdout), len(h.valset)) == (*sizes, 5)
    assert not set(h.practice) & set(h.holdout)
    assert list(h.valset) == [f"val_{i}" for i in range(5)]


def test_holdout_is_stratified_by_key(tmp_path):
    train = sums(6, group="a") + sums(4, start=50, group="b")
    h = Harness(FakeBackend(), exact, train, holdout=5, holdout_key=lambda ex: ex.group, run_dir=tmp_path / "run")
    assert sorted(h.holdout[i].group for i in h.holdout) == ["a", "a", "a", "b", "b"]


def test_ids_come_from_examples_like_weightspace(tmp_path):
    train = [dspy.Example(id="q7", question="What is 1 + 2?", answer="3").with_inputs("question"), *sums(2)]
    assert list(Harness(FakeBackend(), exact, train, run_dir=tmp_path / "run").practice) == ["q7", "train_1", "train_2"]


def test_bad_holdout_and_trainset(tmp_path):
    with pytest.raises(ValueError, match="holdout must leave both"):
        make(tmp_path, n=3, holdout=3)
    with pytest.raises(ValueError, match=r"[Ii]nputs"):  # dspy.Example.inputs() raises its own clear error
        Harness(FakeBackend(), exact, [dspy.Example(question="q", answer="a")], run_dir=tmp_path / "r2")


# --- passes and the budget --------------------------------------------------------------
def test_a_pass_scores_every_item_with_the_implants_attached(tmp_path):
    backend = FakeBackend()
    h = make(tmp_path, backend=backend, holdout=0.3)
    plain = h.score_pass(PROGRAM, (), label="plain")
    calc = h.score_pass(PROGRAM, ["calc_s4"], split="holdout", label="calc")
    assert backend.attached == [(), ("calc_s4",)]
    assert plain.score == 0.0
    assert calc.score == 1.0
    assert len(plain.rows) == 7
    assert len(calc.rows) == 3
    assert calc.summary["fired_share"] == 1.0
    assert plain.summary["fired_share"] == 0.0
    assert sorted(backend.seeds) == sorted(item_seed(0, i, 0) for i in list(h.practice) + list(h.holdout))
    only = h.score_pass(PROGRAM, (), ids=list(h.practice)[:2])
    assert [r["id"] for r in only.rows] == list(h.practice)[:2]


def test_budget_runs_out_cleanly(tmp_path):
    h = make(tmp_path, max_passes=2, valset=sums(3, start=100))
    h.score_pass(PROGRAM)
    h.score_pass(PROGRAM, ["calc_s4"])
    with pytest.raises(BudgetExhausted):
        h.score_pass(PROGRAM)
    assert sorted(p.name for p in (h.run_dir / "passes").iterdir()) == ["k001.jsonl", "k002.jsonl"]
    state = json.loads((h.run_dir / "state.json").read_text())
    assert state["budget"]["passes_used"] == 2
    assert len(state["passes"]) == 2
    h.final_check((PROGRAM, ()), (PROGRAM, ["calc_s4"]))  # the final check is not counted
    assert h.budget.passes_used == 2
    assert h.budget.passes_left == 0


def test_valset_is_hidden_from_scoring_passes(tmp_path):
    h = make(tmp_path, valset=sums(3, start=100))
    with pytest.raises(ValueError, match="hidden"):
        h.score_pass(PROGRAM, split="valset")


def test_concurrent_passes_keep_item_order(tmp_path):
    h = make(tmp_path, n=12, backend=FakeBackend(concurrency=4))
    res = h.score_pass(PROGRAM, ["calc_s4"])
    assert [r["id"] for r in res.rows] == list(h.practice)
    assert res.score == 1.0


# --- metrics ----------------------------------------------------------------------------
class Pred:
    answer = "3"


@pytest.mark.parametrize(("metric", "want"), [
    (lambda ex, pred: 1, (1.0, None)),
    (lambda ex, pred: True, (1.0, None)),
    (lambda ex, pred, trace: 0.5, (0.5, None)),
    (lambda ex, pred, trace=None, pred_name=None, pred_trace=None: dspy.Prediction(score=0.25, feedback="close"), (0.25, "close")),
    (lambda ex, pred: {"score": 0.75, "feedback": "ok"}, (0.75, "ok")),
])
def test_metric_return_forms(metric, want):
    assert score_with(metric, dspy.Example(answer="3"), Pred()) == want


def test_a_failing_metric_scores_zero_and_is_flagged(tmp_path):
    def broken(ex, pred):
        msg = "label"
        raise KeyError(msg)

    h = make(tmp_path, n=2, metric=broken)
    row = h.score_pass(PROGRAM).rows[0]
    assert row["score"] == 0.0
    assert row["metric_error"]
    assert row["feedback"].startswith("metric failed: KeyError")


# --- final check ------------------------------------------------------------------------
def test_final_check_paired_stats_match_dspy_wsp(tmp_path):
    def half(example, pred):  # item i: original scores 0, compiled scores 1 on even i and 0.5 on odd i
        i = int(example.question.split()[2])
        return 1.0 if pred.answer.strip() == example.answer and i % 2 == 0 else 0.5 if pred.answer.strip() == example.answer else 0.0

    h = make(tmp_path, valset=sums(6, start=0), metric=half)
    check = h.final_check((PROGRAM, ()), (PROGRAM, ["calc_s4"]))
    want = stats.paired({f"val_{i}": [0.0] for i in range(6)}, {f"val_{i}": [1.0 if i % 2 == 0 else 0.5] for i in range(6)})
    assert {k: check["paired"][k] for k in want} == want
    assert check["paired"]["gain"] == 0.75
    lo, hi = check["paired"]["ci95"]
    assert lo == pytest.approx(0.75 - 1.959963984540054 * want["se"])
    assert hi > 0.75
    assert check["chosen"] == "compiled"


def test_fallback_if_worse_returns_the_original(tmp_path):
    h = make(tmp_path, valset=sums(4, start=100))
    check = h.final_check((PROGRAM, ["calc_s4"]), (PROGRAM, ()), fallback_if_worse=True)
    assert check["paired"]["gain"] == -1.0
    assert check["fallback"]
    assert check["chosen"] == "original"
    assert not make(tmp_path, valset=sums(4, start=100), run_dir=tmp_path / "r2").final_check((PROGRAM, ["calc_s4"]), (PROGRAM, ()))["fallback"]


# --- run folder -------------------------------------------------------------------------
def test_records_are_written_to_the_run_dir(tmp_path):
    def graded(example, pred, trace=None, pred_name=None, pred_trace=None):
        ok = pred.answer.strip() == example.answer
        return dspy.Prediction(score=float(ok), feedback="correct" if ok else f"expected {example.answer}")

    h = make(tmp_path, n=3, metric=graded, valset=sums(2, start=100))
    h.score_pass(PROGRAM, ["calc_s4"], label="calc")
    h.write_selection({"implants": ["calc_s4"], "why": "test"})
    h.final_check((PROGRAM, ()), (PROGRAM, ["calc_s4"]))
    report = h.write_report({"note": "done"})
    run = h.run_dir
    rows = [json.loads(line) for line in (run / "passes" / "k001.jsonl").open()]
    assert len(rows) == 3
    r = rows[0]
    assert r["inputs"] == {"question": "What is 0 + 1?"}
    assert r["outputs"]["answer"] == "1"
    assert r["score"] == 1.0
    assert r["feedback"] == "correct"
    assert r["calls"][0]["completion"].startswith("[[ ## answer ## ]]")
    assert "What is 0 + 1?" in r["calls"][0]["prompt"]
    assert r["calls"][0]["writes"][0]["machine"] == "calc_s4"
    assert r["fired"]
    assert r["writes"] == 1
    assert json.loads((run / "selection.json").read_text())["implants"] == ["calc_s4"]
    assert (run / "gepa").is_dir()
    assert (run / "final_check" / "original.jsonl").exists()
    assert (run / "final_check" / "compiled.jsonl").exists()
    assert json.loads((run / "final_check" / "summary.json").read_text())["paired"]["gain"] == 1.0
    assert json.loads((run / "report.json").read_text()) == json.loads(json.dumps(report, default=str))
    assert report["note"] == "done"
    assert report["budget"]["passes_used"] == 1
    assert report["splits"] == {"practice": 3, "holdout": 0, "valset": 2}
    state = json.loads((run / "state.json").read_text())
    assert state["splits"]["practice"] == ["train_0", "train_1", "train_2"]
    assert state["passes"][0]["label"] == "calc"


def test_runs_use_chat_adapter_by_default(tmp_path):
    """DSPy 3.5 defaults to XMLAdapter; the harness pins ChatAdapter (the epic's choice) unless told otherwise."""
    assert make(tmp_path, n=2).score_pass(PROGRAM, ["calc_s4"]).score == 1.0
    res = make(tmp_path, n=2, run_dir=tmp_path / "xml", adapter=dspy.XMLAdapter()).score_pass(PROGRAM, ["calc_s4"])
    assert res.score == 0.0
    assert all("error" in r for r in res.rows)


def test_a_pass_that_cannot_start_costs_nothing(tmp_path):
    backend = FakeBackend()
    h = make(tmp_path, backend=backend, max_passes=1)

    def fail(names):
        msg = "cannot attach"
        raise RuntimeError(msg)

    backend.set_implants = fail
    with pytest.raises(RuntimeError, match="cannot attach"):
        h.score_pass(PROGRAM, ["calc_s4"])
    assert h.budget.passes_used == 0
    assert not list((h.run_dir / "passes").iterdir())
