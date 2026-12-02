"""The weekday task (dspy_implant.weekday): splits, metric, the scripted writer and its hand-written machine. No model."""

import random

import dspy
import pytest
import regex
from dspy.lm15 import Message, Request
from dspy_wsp.blocks import parse_reply
from micromachines.hdl import Lin, Net, compile_net, lsum

from dspy_implant import _writer_kernel as wk
from dspy_implant import machine_files as mf
from dspy_implant import weekday, writer_prompts


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


# --- data and metric -----------------------------------------------------------------------------------------------------
def test_make_examples_keeps_the_writer_smokes_questions():
    rng = random.Random(0)
    old = []  # examples/writer_smoke.py's generator before it moved here
    for _ in range(16):
        day, k = rng.randrange(7), rng.randrange(2, 60)
        old.append((f"Today is {weekday.DAYS[day]}. What day of the week will it be in {k} days?", weekday.DAYS[(day + k) % 7]))
    assert [(ex.question, ex.answer) for ex in weekday.make_examples(16, seed=0)] == old


def test_make_splits_never_repeats_a_question():
    train, val = weekday.make_splits(64, 300, seed=3)
    questions = [ex.question for ex in train + val]
    assert (len(train), len(val)) == (64, 300)
    assert len(set(questions)) == len(questions)
    assert [ex.question for ex in weekday.make_splits(64, 300, seed=3)[1]] == [ex.question for ex in val]  # seeded
    for ex in train + val:
        day, k = regex.match(r"Today is (\w+)\. What day of the week will it be in (\d+) days\?", ex.question).groups()
        assert ex.answer == weekday.DAYS[(weekday.DAYS.index(day) + int(k)) % 7]
        assert weekday.MIN_DAYS <= int(k) <= weekday.MAX_DAYS
        assert list(ex.inputs().keys()) == ["question"]


def test_make_splits_refuses_more_questions_than_exist():
    assert weekday.N_QUESTIONS == 406
    train, val = weekday.make_splits(6, 400)
    assert len({ex.question for ex in train + val}) == 406
    with pytest.raises(ValueError, match="only 406 distinct weekday questions"):
        weekday.make_splits(7, 400)


@pytest.mark.parametrize(("answer", "score", "gave"), [
    ("Friday", 1.0, None), ("FRIDAY.", 1.0, None), ("It will be Fridays.", 1.0, None), ("Tuesday + 17 = Friday", 1.0, None),
    ("Thursday", 0.0, "Thursday"), ("Friday or Saturday", 0.0, "Saturday"), ("Holiday", 0.0, "no day"), ("", 0.0, "no day"), (None, 0.0, "no day"),
])
def test_the_metric_takes_the_last_day_the_answer_names(answer, score, gave):
    ex = dspy.Example(question="Today is Tuesday. What day of the week will it be in 17 days?", answer="Friday").with_inputs("question")
    got = weekday.metric(ex, dspy.Prediction(answer=answer))
    assert got.score == score
    assert got.feedback.startswith("Correct: the answer is Friday." if score else f"Wrong: the answer is Friday, but the answer field gave {gave} (")


# --- the hand-written machine, without the host ----------------------------------------------------------------------------
class Pieces:
    """Qwen3's pre-tokenizer, one id per piece. On Qwen3 every day name (with or without a leading space), digit, ' +',
    '+', ' ', ' =' and '=' is one piece and one token, so the machine's symbols read as on the host."""

    SPLIT = regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

    def __init__(self):
        self.pieces = []

    def _id(self, piece):
        if piece not in self.pieces:
            self.pieces.append(piece)
        return self.pieces.index(piece)

    def __call__(self, text, *, add_special_tokens=False):  # the transformers call, keyword only here
        return {"input_ids": [self._id(p) for p in self.SPLIT.findall(text)]}

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


@pytest.fixture
def registered(tmp_path, capsys):
    api = wk.MachineAPI(Pieces(), tmp_path / "work")
    exec(weekday.MACHINE, {"Net": Net, "Lin": Lin, "lsum": lsum, "compile_net": compile_net,  # noqa: S102 - our own kernel cell
                           "register_machine": api.register_machine, "test_machine": api.test_machine})
    return api, capsys.readouterr().out


def test_the_machine_registers_and_matches_every_case(registered):
    api, out = registered
    assert "cases: 179 (163 where it writes, 16 where it stays silent); the machine matches all of them" in out
    report = api.test_machine("weekday_add")  # the saved cases, as the verifier's exactness gate reads them
    assert (len(report), report.ok) == (179, True)


@pytest.mark.parametrize(("context", "written"), [
    ("Tuesday + 17 =", " Friday"), ("We compute Sunday + 0 =", " Sunday"), ("Monday+99=", " Tuesday"), ("Saturday +5 =", " Thursday"),
    ("Tuesday + 17", ""), ("Tuesday + 117 =", ""), ("17 + Tuesday =", ""), ("Tuesday + 17 = Friday", ""),
])
def test_the_machine_writes_the_day_n_days_later_and_nothing_else(registered, context, written):
    api, _ = registered
    (row,) = api.test_machine("weekday_add", [context])
    assert (row["output"], row["ok"]) == (written, True)


def test_the_machine_fits_the_verifiers_size_limits(registered):
    from dspy_implant import verifier as vf

    api, _ = registered
    m = mf.read_machine(api.machines_dir, "weekday_add")
    stats = [mf.circuit_stats(s) for s in (m.stack1, m.stack2)]
    limits = vf.Limits()
    assert sum(s["units"] for s in stats) == 55
    assert sum(s["units"] for s in stats) <= limits.max_units
    assert sum(s["nonzero_weights"] for s in stats) <= limits.max_nonzero_weights


# --- the scripted writer ----------------------------------------------------------------------------------------------------
def ask(engine, text):
    return engine.complete(Request(model="scripted", messages=(Message.user(text),))).message.text


def test_task_start_is_how_the_session_prompt_opens():
    assert writer_prompts.TASK.template.startswith(weekday.TASK_START)


def test_the_scripted_writer_answers_gepa_with_the_instruction_and_the_session_from_its_script():
    engine = weekday.ScriptedWriter()
    assert weekday.SCRIPTED_INSTRUCTION in ask(engine, "Propose a new instruction. Reply with a JSON object.")
    replies = [ask(engine, f"{weekday.TASK_START}, the host: ... turn {i}") for i in range(5)]
    assert [parse_reply(r).kind for r in replies] == ["python", "forward", "python", "final", "final"]
    assert parse_reply(replies[0]).body == weekday.MACHINE
    assert parse_reply(replies[1]).body == '{"type": "verify", "machine": "weekday_add"}'
    assert parse_reply(replies[2]).body == f"choose_machines(['weekday_add'], instructions={weekday.SCRIPTED_INSTRUCTION!r})"
    assert replies[4] == "Done."
    assert (engine.session_turns, engine.calls) == (5, 1)
    assert all(parse_reply(r).explanation for r in replies[:3])  # the session runs a block only after an explanation


def test_scripted_writer_is_an_uncached_lm():
    lm = weekday.scripted_writer(session=["FINAL NOTES."])
    assert lm.cache is False
    assert isinstance(lm.engine, weekday.ScriptedWriter)
    assert lm.engine.session == ["FINAL NOTES."]
