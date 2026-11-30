"""Contracts of the harness, the implant feedback, the scripted writer and the package's version, with no model."""

import importlib.metadata

import dspy
import pytest

import dspy_implant
from dspy_implant.arithmetic import ScriptedWriter, scripted_writer
from dspy_implant.backend import ImplantCall, ImplantWrite
from dspy_implant.feedback import ImplantFeedback, RecordImplants, implant_feedback
from dspy_implant.harness import Harness

from fakes import FakeBackend, sums

PROGRAM = dspy.Predict("question -> answer")


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


def harness(tmp_path, **kw):
    return Harness(kw.pop("backend", FakeBackend()), exact, kw.pop("trainset", sums(6)), run_dir=tmp_path / "run", **kw)


# --- harness preconditions -----------------------------------------------------------------
def test_the_trainset_must_be_non_empty_and_have_inputs(tmp_path):
    with pytest.raises(ValueError, match="non-empty trainset"):
        harness(tmp_path, trainset=[])
    with pytest.raises(ValueError, match="needs input fields"):
        harness(tmp_path, trainset=[dspy.Example(question="q", answer="a").with_inputs()])


def test_an_empty_selection_is_refused_without_spending_a_pass(tmp_path):
    h = harness(tmp_path, max_passes=2)
    with pytest.raises(ValueError, match="no items"):
        h.score_pass(PROGRAM, ids=[])
    assert h.budget.passes_used == 0
    assert not list((h.run_dir / "passes").iterdir())


def test_the_final_check_needs_a_valset(tmp_path):
    with pytest.raises(ValueError, match="needs a valset"):
        harness(tmp_path).final_check((PROGRAM, ()), (PROGRAM, ["calc_s4"]))


# --- harness postconditions ----------------------------------------------------------------
def test_scores_group_every_sample_under_its_item(tmp_path):
    h = harness(tmp_path, samples=3)
    res = h.score_pass(PROGRAM, ["calc_s4"])
    assert list(res.scores) == list(h.practice)  # every item, in order
    assert all(len(s) == 3 for s in res.scores.values())  # one score per sample
    flat = [x for s in res.scores.values() for x in s]
    assert res.score == pytest.approx(sum(flat) / len(flat)) == 1.0


def test_arms_without_a_pass_left_are_skipped_and_cost_nothing(tmp_path):
    h = harness(tmp_path, max_passes=1, valset=sums(3, start=100))
    h.score_pass(PROGRAM)
    check = h.final_check((PROGRAM, ()), (PROGRAM, ["calc_s4"]), arms={"prompt_only": (PROGRAM, ())})
    assert check["arms_skipped"] == {"prompt_only": "no pass left"}
    assert check["arms"] == {}
    assert h.budget.passes_used == 1
    assert not (h.run_dir / "final_check" / "prompt_only.jsonl").exists()
    assert check["paired"]["gain"] == 1.0  # the main comparison still ran


# --- feedback ------------------------------------------------------------------------------
class Nothing(dspy.Module):
    def forward(self, **kwargs):
        return None


def test_recording_a_program_that_returns_nothing_returns_nothing():
    backend = FakeBackend()
    assert RecordImplants(Nothing(), backend)(question="q") is None
    assert backend._local.call_stack == []  # the recording block was closed


def _fired_call(answer_text: str) -> ImplantCall:
    toks = [(" ", "OS"), ("4", "4"), ("2", "2")]
    writes = tuple(ImplantWrite(10 + i, "calc_s4", sym, i, t) for i, (t, sym) in enumerate(toks))
    return ImplantCall(prompt="p", completion=f"[[ ## reasoning ## ]]\nWe compute 6 * 7 = 42\n\n[[ ## answer ## ]]\n{answer_text}",
                       finish_reason="stop", input_tokens=1, output_tokens=1, writes=writes)


def test_an_answer_without_a_number_did_not_copy_the_result():
    text = implant_feedback([_fired_call("forty-two")], ["calc_s4"], answer="forty-two")
    assert "the implant's result was 42, but the `answer` field says `forty-two`" in text.lower()


def test_without_an_answer_field_only_the_fires_are_reported():
    text = implant_feedback([_fired_call("42")], ["calc_s4"], answer=None)
    assert text.startswith("Implant calc_s4 fired")
    assert "copied" not in text
    assert "answer` field says" not in text


def test_feedback_is_never_empty_even_with_nothing_to_say():
    """GEPA's reflection needs some feedback text: with no user feedback, no fire and no attached implant, the score is
    reported."""
    assert implant_feedback([], []) == ""
    out = ImplantFeedback(lambda gold, pred: 0.5, attached=())(dspy.Example(answer="1"), dspy.Prediction(answer="2"))
    assert out.score == 0.5
    assert out.feedback == "Score: 0.5."


# --- scripted writer -----------------------------------------------------------------------
@pytest.mark.parametrize("adapter", [dspy.ChatAdapter, dspy.XMLAdapter, dspy.JSONAdapter])
def test_the_scripted_instruction_parses_back_under_every_adapter(adapter):
    """Whatever format GEPA's proposer asks for, the field it reads back is exactly the scripted instruction."""
    instruction = "Write 'We compute A op B =' and stop; copy the result."
    with dspy.context(lm=scripted_writer(instruction), adapter=adapter()):
        out = dspy.Predict("current_instruction -> new_instruction")(current_instruction="old")
    assert out.new_instruction == instruction


def test_an_unformatted_request_round_trips_through_gepas_own_extractor():
    """A request in none of DSPy's adapter formats (GEPA's own proposer prompt) gets an answer that GEPA's extractor
    reads back as exactly the scripted instruction."""
    from dspy.lm15 import Message
    from gepa.strategies.instruction_proposal import InstructionProposalSignature

    class Request:
        system = None
        messages = (Message.user("Propose a better instruction for the assistant."),)

    writer = ScriptedWriter("Do X, then stop.")
    text = writer.complete(Request()).message.text
    assert InstructionProposalSignature.output_extractor(text) == {"new_instruction": "Do X, then stop."}
    assert writer.calls == 1


# --- package -------------------------------------------------------------------------------
def test_the_version_falls_back_when_the_package_is_not_installed(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert dspy_implant.__version__ == "0+unknown"
