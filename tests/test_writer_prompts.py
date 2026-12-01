"""The writer's task prompt for building machines (dspy_implant.writer_prompts)."""

import dspy
import pytest

from dspy_implant import verifier as vf
from dspy_implant import writer_prompts as wp
from dspy_implant.registry import default_machines
from dspy_implant.writer_tool import Config, ToolLimits

from fakes import sums

PROGRAM = dspy.ChainOfThought("question -> answer")


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


def prompt(**kw):
    fields = {
        "model_description": "Qwen/Qwen3-0.6B (chat).", "task_description": "Answer arithmetic questions.", "program": PROGRAM,
        "metric": exact, "best": Config(PROGRAM, ("calc_s4",)), "failures": "FAILURES HERE", "library": wp.describe_library(),
        "kernel_environment": "no internet, no GPU", "model_dir": "/host", "work_dir": "/run/work", "practice_file": "/run/work/practice.jsonl",
        "n_practice": 1234, "input_keys": ["question"], "label_keys": ["answer"], "timeout": 900, "max_output": 10_000, "max_code_runs": 300,
        "max_passes": 40, "tool_limits": ToolLimits(), "verify_limits": vf.Limits(),
    }
    return wp.build_task_prompt(**{**fields, **kw})


def test_the_prompt_covers_every_part_the_bead_asks_for():
    text = prompt()
    assert "$" not in text.replace("$DSPY", "")  # every placeholder was filled
    for heading in ("TASK.", "THE PROGRAM.", "HOW IT WILL BE MEASURED.", "THE CURRENT BEST CONFIGURATION.", "REMAINING FAILURES.",
                    "LIBRARY MACHINES.", "HOW A MACHINE WORKS.", "THE HDL", "A WORKED EXAMPLE", "THE VERIFICATION GATES.", "WHAT YOU HAVE.",
                    "HOW TO WORK.", "RULES.", "HOW THE SESSION RUNS."):
        assert heading in text, heading
    assert "Answer arithmetic questions." in text
    assert "FAILURES HERE" in text
    assert "def exact(example, pred):" in text  # the metric's source
    assert "- implants attached: calc_s4" in text
    assert wp.WORKED_EXAMPLE in text
    for field in ("syms:", "text:", "key:", "K:", "W:", "build:"):
        assert field in text, field
    assert "at most 50,000 ReLU units and 2,500,000 nonzero weights" in text
    assert "|w| <= 1.04858e+06" in text
    assert "At least 20 cases where it writes and 10 where it stays silent" in text
    assert "a budget of 40 forward passes" in text
    assert "You may run code up to 300 times" in text
    assert "At most 512 generations (items x n), or 256 per configuration" in text
    assert "/run/work/practice.jsonl (1,234 examples)" in text
    assert "EXPLAIN EVERY STEP" in text
    assert "choose_machines" in text


def test_explanations_and_the_task_description_are_optional():
    text = prompt(require_explanations=False, task_description=None, label_keys=[])
    assert "EXPLAIN EVERY STEP" not in text
    assert "Label fields: (none)." in text


def test_the_library_lists_every_default_machine_with_its_trigger():
    text = wp.describe_library()
    for name in default_machines():
        assert f"- {name}: " in text
    assert "Trigger: Calculator: write the arithmetic as `a * b =`" in text
    assert wp.describe_library(["calc_s4"]).count("\n") == 0


def test_a_machine_without_a_trigger_text_is_listed_without_one(monkeypatch):
    monkeypatch.setattr(wp, "trigger_text", lambda name: None)
    assert wp.describe_library(["calc_s4"]) == "- calc_s4: calculator: a op b = -> exact digits (+ - * /, signed decimals)."


def test_describe_best_shows_the_instructions_and_implants():
    program = dspy.Predict(dspy.Signature("question -> answer", "Answer with a number."))
    assert wp.describe_best(Config(program, ())) == "- step 'self' instructions: Answer with a number.\n- implants attached: none"


def test_describe_failures_lists_the_rows_below_one():
    practice = {f"train_{i}": ex for i, ex in enumerate(sums(3))}
    rows = [
        {"id": "train_0", "score": 1.0, "inputs": {"question": "What is 0 + 1?"}, "outputs": {"answer": "1"}},
        {"id": "train_1", "score": 0.0, "inputs": {"question": "What is 1 + 2?"}, "outputs": {"answer": "4"}, "feedback": "expected 3",
         "calls": [{"completion": "[[ ## answer ## ]]\n4" + "!" * 400}]},
        {"id": "train_2", "score": 0.0, "inputs": {"question": "What is 2 + 3?"}, "error": "ValueError: no answer"},
    ]
    text = wp.describe_failures(rows, practice)
    lines = text.splitlines()
    assert lines[0] == "2 of 3 runs scored below 1. The first 2:"
    assert lines[1] == '- train_1 (score 0): inputs {"question": "What is 1 + 2?"}; labels {"answer": "3"}; outputs {"answer": "4"}'
    assert lines[2] == "  feedback: expected 3"
    assert "  last completion: [[ ## answer ## ]]\n4!!!" in text
    assert text.count(" ...") == 1  # the long completion is cut
    assert '- train_2 (score 0): inputs {"question": "What is 2 + 3?"}; labels {"answer": "5"}; outputs ValueError: no answer' in text
    assert wp.describe_failures(rows[:1], practice).startswith("(none:")
    assert wp.describe_failures([{"id": "gone", "score": 0.0}], practice) == "1 of 1 runs scored below 1. The first 1:\n- gone (score 0): inputs {}; labels {}; outputs "


def test_describe_failures_shows_at_most_limit_rows():
    practice = {f"train_{i}": ex for i, ex in enumerate(sums(5))}
    rows = [{"id": f"train_{i}", "score": 0.0, "inputs": {}, "outputs": {}} for i in range(5)]
    assert wp.describe_failures(rows, practice, limit=2).count("\n- ") == 2


@pytest.mark.parametrize(("restarted", "why"), [
    (False, "The conversation was restarted to keep it short; the kernel and its variables are unchanged."),
    (True, "The run was resumed after an interruption: the kernel was restarted and its variables are lost (registered machines stay on disk)."),
])
def test_handoff(restarted, why):
    text = wp.handoff("THE TASK", "", "registered: none", "[budget]", kernel_restarted=restarted)
    assert text == f"HANDOFF. {why} Your task follows, unchanged.\n\nTHE TASK\n\nYOUR NOTEBOOK (notes.md):\n(empty)\n\nYOUR MACHINES:\nregistered: none\n\n[budget]"
