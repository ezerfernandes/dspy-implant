"""The arithmetic benchmark (generator, splits, metric) and examples/arithmetic.py's wiring, without a model."""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import dspy
import pytest
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events

from dspy_implant.arithmetic import SYMBOLS, make_examples, make_splits, metric, parse_integer, scripted_writer
from dspy_implant.backend import ImplantCall, ImplantWrite

from fakes import FakeBackend

ROOT = Path(__file__).resolve().parents[1]
QUESTION = re.compile(r"(\d+) (\+|plus|-|−|minus|×|\*|x|times|÷|/|divided by) (\d+)")
APPLY = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}
OP_OF = {sym: op for op, syms in SYMBOLS.items() for sym in syms}


def load_example():
    spec = importlib.util.spec_from_file_location("arithmetic_example", ROOT / "examples" / "arithmetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- generator and splits -------------------------------------------------------------
def test_generator_is_seeded_and_correct():
    a, b = make_examples(200, seed=1), make_examples(200, seed=1)
    assert [x.question for x in a] == [x.question for x in b]
    assert [x.question for x in a] != [x.question for x in make_examples(200, seed=2)]
    for ex in a:
        x, sym, y = QUESTION.search(ex.question).groups()
        op = OP_OF[sym]
        assert op == ex.op
        assert int(ex.answer) == APPLY[op](int(x), int(y))
        if op == "/":
            assert int(x) % int(y) == 0  # exact integer result
        else:
            assert 3 <= len(x) <= 5
            assert 3 <= len(y) <= 5
        assert set(ex.inputs().keys()) == {"question"}


def test_phrasing_and_symbols_vary():
    exs = make_examples(400, seed=0)
    syms = Counter(QUESTION.search(ex.question).group(2) for ex in exs)
    assert set(syms) == {s for group in SYMBOLS.values() for s in group}  # every symbol and word appears
    assert len({ex.question.split()[0] for ex in exs}) >= 4  # several phrasings
    assert set(Counter(ex.op for ex in exs)) == {"+", "-", "*", "/"}


def test_configurable_digits_and_ops():
    exs = make_examples(50, seed=3, digits=(2, 2), ops=("*",))
    assert all(ex.op == "*" and len(str(ex.a)) == 2 and len(str(ex.b)) == 2 for ex in exs)


def test_splits_are_disjoint():
    train, val = make_splits(300, 300, seed=0, digits=(1, 1), ops=("+",))  # a tiny space, so collisions are likely
    assert len(train) == 300
    assert len(val) == 300
    assert not {ex.question for ex in train} & {ex.question for ex in val}
    assert len({ex.question for ex in val}) == 300


# --- metric ---------------------------------------------------------------------------
@pytest.mark.parametrize(("answer", "value"), [("112326", 112326), ("112,326", 112326), ("112, 326", 112326), ("112 326", 112326),
                                           ("582 × 193 = 112326.", 112326), (" -333 ", -333), ("112326.0", None), ("none", None),
                                           ("12\n345", 345), ("−333", -333), ("123 − 456 = −333", -333), ("123 − 456 = -333", -333)])
def test_parse_integer(answer, value):
    assert parse_integer(answer) == value


def test_metric_scores_and_names_the_gold_value():
    ex = dspy.Example(question="What is 582 × 193?", answer="112326").with_inputs("question")
    right = metric(ex, dspy.Prediction(answer="582 × 193 = 112,326"))
    wrong = metric(ex, dspy.Prediction(answer="112326.0"))
    assert right.score == 1.0
    assert "112326" in right.feedback
    assert wrong.score == 0.0
    assert "the correct answer is 112326" in wrong.feedback
    assert "no integer" in wrong.feedback
    assert metric(ex, dspy.Prediction(answer="1")).feedback.startswith("Wrong: the correct answer is 112326, but the answer field gave 1")


# --- examples/arithmetic.py -------------------------------------------------------------
def test_cli_modes_and_device():
    mod = load_example()
    smoke = mod.parse_args(["--smoke"])
    assert (smoke.n_train, smoke.holdout, smoke.n_val, smoke.max_passes, smoke.machines) == (24, 8, 8, 3, ["calc_s4"])
    full = mod.parse_args(["--device", "cuda"])
    assert full.device == "cuda"
    assert full.machines == "all"
    assert full.holdout == 0.25
    assert full.max_passes == 30
    custom = mod.parse_args(["--smoke", "--machines", "calc_s4,expr_n", "--n-val", "40", "--digits", "2,3", "--holdout", "10"])
    assert custom.machines == ["calc_s4", "expr_n"]
    assert custom.n_val == 40
    assert custom.digits == (2, 3)
    assert custom.holdout == 10


def test_backend_gets_the_device(monkeypatch):
    mod = load_example()
    seen = {}
    monkeypatch.setattr("dspy_implant.ImplantBackend", lambda model, **kw: seen.update(model=model, **kw) or "backend")
    assert mod.make_backend(mod.parse_args(["--device", "cuda", "--dtype", "bfloat16"])) == "backend"
    assert seen["device"] == "cuda"
    assert seen["dtype"] == "bfloat16"
    assert seen["temperature"] == 0.0
    assert seen["batch_size"] == 8


def test_writer_selection(monkeypatch):
    mod = load_example()
    monkeypatch.delenv("DSPY_IMPLANT_WRITER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="No writer LM"):
        mod.make_writer(None)
    assert mod.make_writer("scripted")[1] == "scripted"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")  # never called here: only the LM object is built
    lm, name = mod.make_writer(None)
    assert name == "anthropic/claude-opus-5-5"
    assert lm.model == "anthropic/claude-opus-5-5"


class ArithEngine:
    """A fake student for any generated question: right only with calc_s4 attached and 'calculator' in the instructions."""

    def __init__(self, backend):
        self.backend = backend

    def complete(self, request):
        prompt = "\n".join(m.text or "" for m in request.messages)
        system = request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ()))
        x, sym, y = QUESTION.findall(prompt)[-1]
        value = APPLY[OP_OF[sym]](int(x), int(y))
        ok = "calc_s4" in self.backend.implants and "calculator" in system
        # answer with the output fields the prompt declares (DSPy 3.5's ChainOfThought calls its reasoning field 'plan')
        fields = [f for f in dict.fromkeys(re.findall(r"\[\[ ## (\w+) ## \]\]", system)) if f not in ("question", "completed", "answer")]
        text = "".join(f"[[ ## {f} ## ]]\nWorking.\n\n" for f in fields) + f"[[ ## answer ## ]]\n{value if ok else value + 1}\n\n[[ ## completed ## ]]"
        writes = (ImplantWrite(offset=3, machine="calc_s4", symbol=str(value)[0], token_id=0, token=str(value)[0]),) if ok else ()
        self.backend._record(ImplantCall(prompt=prompt, completion=text, finish_reason="stop", input_tokens=10, output_tokens=5, writes=writes))
        return Response(id=None, model="fake", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


def test_main_end_to_end_with_a_fake_student(tmp_path, monkeypatch, capsys):
    mod = load_example()
    backend = FakeBackend(concurrency=2)
    backend._lm = dspy.LM("fake/arith", engine=ArithEngine(backend), cache=False)
    monkeypatch.setattr(mod, "make_backend", lambda args: backend)
    summary = mod.main(["--smoke", "--writer-model", "scripted", "--run-dir", str(tmp_path / "run")])
    out = capsys.readouterr().out
    assert "paired gain +1.000" in out
    assert "excludes 0" in out
    assert "implants kept: ['calc_s4']" in out
    assert summary["valset_original"] == 0.0
    assert summary["valset_compiled"] == 1.0
    assert summary["ci_excludes_zero"]
    assert summary["sizes"] == {"practice": 16, "holdout": 8, "valset": 8}
    assert summary["writer"] == "scripted"
    assert json.loads((tmp_path / "run" / "summary.json").read_text()) == summary
    assert (tmp_path / "run" / "report.json").exists()


def test_scripted_writer_answers_gepa():
    lm = scripted_writer("Use the calculator.")
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        out = dspy.Predict("current_instruction -> new_instruction")(current_instruction="old")
    assert out.new_instruction == "Use the calculator."


def test_negative_answers_with_the_unicode_minus_score():
    ex = dspy.Example(question="What is 123 − 456?", answer="-333").with_inputs("question")
    assert metric(ex, dspy.Prediction(answer="123 − 456 = −333")).score == 1.0
    assert metric(ex, dspy.Prediction(answer="-333")).score == 1.0
    assert metric(ex, dspy.Prediction(answer="333")).score == 0.0
