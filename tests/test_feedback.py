"""Implant-aware GEPA feedback, on synthetic ImplantCall records (no model), plus RecordImplants with the fake backend."""

import copy

import dspy
import pytest
from dspy_wsp.forward import copy_program

from dspy_implant.backend import ImplantCall, ImplantWrite
from dspy_implant.feedback import ImplantFeedback, RecordImplants, implant_feedback
from dspy_implant.harness import Harness

from fakes import FakeBackend, sums

GOLD = dspy.Example(question="What is 582 × 193?", answer="112326").with_inputs("question")
REASONING = "We compute 582 * 193 ="


def call_with(answer: str, *, fired: bool = True) -> ImplantCall:
    """A ChainOfThought completion where calc_s4 wrote ' 112326' (OS, six digits) and ended it with the veto ('.')."""
    completion = f"[[ ## reasoning ## ]]\n{REASONING} 112326.\n\n[[ ## answer ## ]]\n{answer}\n\n[[ ## completed ## ]]"
    base = len("[[ ## reasoning ## ]]\n") + 9  # any offset: only consecutiveness matters
    toks = [(" ", "OS")] + [(d, d) for d in "112326"] + [(".", "OE")]
    writes = tuple(ImplantWrite(base + i, "calc_s4", sym, 1000 + i, t) for i, (t, sym) in enumerate(toks)) if fired else ()
    return ImplantCall(prompt="...", completion=completion, finish_reason="stop", input_tokens=200, output_tokens=40, writes=writes)


def pred_with(answer: str, *, fired: bool = True) -> dspy.Prediction:
    p = dspy.Prediction(reasoning=f"{REASONING} 112326.", answer=answer)
    p._implant_calls = [call_with(answer, fired=fired)]
    return p


def exact(gold, pred):
    return float(pred.answer.strip() == gold.answer)


def with_user_feedback(gold, pred, trace=None, pred_name=None, pred_trace=None):
    ok = pred.answer.strip() == gold.answer
    return dspy.Prediction(score=float(ok), feedback="Correct." if ok else f"Expected {gold.answer}, got {pred.answer.strip()}.")


def test_fired_and_copied():
    out = ImplantFeedback(exact, attached=["calc_s4"])(GOLD, pred_with("112326"))
    assert out.score == 1.0
    assert "Implant calc_s4 fired in the `reasoning` field after `We compute 582 * 193 =` and wrote `112326.`." in out.feedback
    assert "The `answer` field copied the implant's result (112326)." in out.feedback
    assert "No implant fired" not in out.feedback


def test_fired_but_the_answer_disagrees():
    out = ImplantFeedback(exact, attached=["calc_s4"])(GOLD, pred_with("112426"))
    assert out.score == 0.0
    assert "Implant calc_s4 fired in the `reasoning` field" in out.feedback
    assert "The implant's result was 112326, but the `answer` field says `112426`: the answer should copy the implant's result exactly." in out.feedback


def test_not_fired_lists_each_attached_machines_trigger():
    out = ImplantFeedback(exact, attached=["calc_s4", "sum_fn"])(GOLD, pred_with("112426", fired=False))
    assert out.feedback.startswith("No implant fired on this example")
    assert "- calc_s4 (calculator: a op b = -> exact digits (+ - * /, signed decimals)): Calculator: write the arithmetic as `a * b =`" in out.feedback
    assert "- sum_fn (signed integer sums with brackets" in out.feedback
    assert "start of an output field is not read" in out.feedback  # the spike's ' ]]\n' trap, told to the reflection LM


def test_the_users_feedback_is_kept_first():
    fb = ImplantFeedback(with_user_feedback, attached=["calc_s4"])
    wrong = fb(GOLD, pred_with("112426"))
    assert wrong.score == 0.0
    assert wrong.feedback.startswith("Expected 112326, got 112426.\n\nImplant calc_s4 fired")
    silent = fb(GOLD, pred_with("112426", fired=False))
    assert silent.feedback.startswith("Expected 112326, got 112426.\n\nNo implant fired")
    right = fb(GOLD, pred_with("112326"))
    assert right.score == 1.0
    assert right.feedback.startswith("Correct.\n\nImplant calc_s4 fired")


def test_gepa_signature_and_attached_callable():
    attached = ["calc_s4"]
    fb = ImplantFeedback(exact, attached=lambda: attached)
    out = fb(GOLD, pred_with("1", fired=False), None, "predict", None)
    assert isinstance(out, dspy.Prediction)
    assert "calc_s4" in out.feedback
    attached.clear()  # pruned away: nothing attached, nothing to suggest
    assert fb(GOLD, pred_with("1", fired=False)).feedback == "Score: 0.0."


def test_multiple_fires_use_the_last_result():
    c = call_with("7")
    extra = tuple(ImplantWrite(500 + i, "calc_s4", d, 0, d) for i, d in enumerate("7"))
    c = ImplantCall(**{**c.__dict__, "completion": c.completion.replace("[[ ## answer ## ]]\n7", "[[ ## answer ## ]]\nSo 3 + 4 = 7"), "writes": c.writes + extra})
    text = implant_feedback([c], ["calc_s4"], answer="So 3 + 4 = 7")
    assert text.count("Implant calc_s4 fired") == 2
    assert "copied the implant's result (7)" in text


# --- RecordImplants -----------------------------------------------------------------------
def test_record_implants_attaches_calls_inside_a_harness_pass(tmp_path):
    backend = FakeBackend()
    program = RecordImplants(dspy.Predict("question -> answer"), backend)
    h = Harness(backend, ImplantFeedback(exact, attached=lambda: backend.implants), sums(3), run_dir=tmp_path / "run")
    fired = h.score_pass(program, ["calc_s4"])
    assert fired.score == 1.0
    assert all("Implant calc_s4 fired" in r["feedback"] for r in fired.rows)
    assert all(len(r["calls"]) == 1 for r in fired.rows)  # the harness's outer recording still sees the calls
    silent = h.score_pass(program, [])
    assert all(r["feedback"] == "Score: 0.0." for r in silent.rows)  # nothing attached: no trigger list to suggest


def test_record_implants_shares_the_backend_when_copied():
    backend = FakeBackend()
    program = RecordImplants(dspy.ChainOfThought("question -> answer"), backend)
    for clone in (copy.deepcopy(program), program.deepcopy(), copy_program(program, backend.lm())):
        assert clone._backend is backend
        assert clone.program is not program.program
    assert len(program.named_predictors()) == 1


def test_nested_recording_keeps_the_outer_list():
    backend = FakeBackend()
    with backend.record_calls() as outer:
        with backend.record_calls() as inner:
            pass  # an empty inner list equals an empty outer one: it must still leave by identity
        with dspy.context(lm=backend.lm(), adapter=dspy.ChatAdapter()):
            dspy.Predict("question -> answer")(question="What is 1 + 2?")
    assert len(outer) == 1
    assert inner == []


@pytest.mark.parametrize("answer", ["112,326", "112 326", " 112326 ", "582 × 193 = 112326.", "112, 326"])
def test_copy_check_ignores_separators(answer):
    assert "copied the implant's result" in implant_feedback([call_with(answer)], ["calc_s4"], answer=answer)


@pytest.mark.parametrize("answer", ["1112326", "112326 + 1 = 112327", "12"])
def test_copy_check_compares_whole_numbers_not_substrings(answer):
    """An answer that merely contains the result's digits did not copy it: the feedback must report the disagreement."""
    text = implant_feedback([call_with(answer)], ["calc_s4"], answer=answer)
    assert "but the `answer` field says" in text
    assert "copied" not in text


def test_copy_check_reads_the_unicode_minus():
    from dspy_implant.feedback import _copied

    assert _copied("-333", "−333")
    assert _copied("-333", "123 − 456 = −333")
    assert not _copied("-333", "333")
    c = call_with("x")
    neg = ImplantCall(**{**c.__dict__, "writes": tuple(ImplantWrite(i, "calc_s4", d, 0, d) for i, d in enumerate("-333"))})
    assert "copied the implant's result (-333)" in implant_feedback([neg], ["calc_s4"], answer="−333")
