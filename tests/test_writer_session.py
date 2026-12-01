"""The writer's machine-building session (dspy_implant.writer_session) with a scripted fake writer."""

import json
import os
from pathlib import Path

import dspy
import pytest
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events
from dspy_wsp.budget import Budget
from test_kernel_sandbox import bwrap_works

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant.harness import Harness
from dspy_implant.writer_session import MachineChoice, MachineSession, SessionSettings, read_notes, run_machine_session
from dspy_implant.writer_tool import Config

from fakes import sums
from tiny import make_tiny_model

TOY = (Path(__file__).parent / "toy_machines.py").read_text()
PROGRAM = dspy.Predict("question -> answer")
CASES = ["a x", "b x", "c a x", "c x", "x", "b"]


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


class ScriptedEngine:
    """A fake writer: it sends `replies` in order and keeps every conversation it was sent."""

    def __init__(self, replies, *, interrupt=False):
        self.replies = list(replies)
        self.interrupt = interrupt  # raise, like a lost connection, once the replies run out
        self.seen = []

    def complete(self, request):
        self.seen.append([(m.role, m.text or "") for m in request.messages])
        if not self.replies and self.interrupt:
            msg = "the connection was lost"
            raise ConnectionError(msg)
        text = self.replies.pop(0) if self.replies else "I am done."
        return Response(id=None, model="scripted", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


def scripted(replies, *, interrupt=False):
    engine = ScriptedEngine(replies, interrupt=interrupt)
    return dspy.LM("fake/scripted-writer", engine=engine, cache=False), engine


def python(explanation, code):
    return f"{explanation}\n```python\n{code}\n```"


def forward(explanation, request):
    return f"{explanation}\n```forward\n{json.dumps(request)}\n```"


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


# --- a full session: the real kernel, tool, verifier and the tiny host -------------------------------------------------
REGISTER = python("I define the copy machine and register it with its cases.", f"{TOY}\nregister_machine('copy', COPY_SPEC, copy_ref, {CASES!r})")
VERIFY = forward("Now I verify it on the host.", {"type": "verify", "machine": "copy"})
COMPARE = forward("I compare the best configuration with the machine attached.", {"type": "generate", "model": "both", "problems": "all", "implants": ["copy"]})
CHOOSE = python("I write my notes and choose the machine.",
                "open(WORK + '/notes.md', 'w').write('copy: verified')\nchoose_machines(['copy'], instructions='Write the letter, then x.')")
FINAL = "FINAL NOTES. The copy machine writes the letter before x, then z."


@pytest.fixture(scope="module")
def tiny_backend(tmp_path_factory):
    from dspy_implant import ImplantBackend

    return ImplantBackend(str(make_tiny_model(tmp_path_factory.mktemp("tiny") / "model")), device="cpu", dtype="float32", temperature=0.0,
                          max_tokens=4, cache_dir=False)


def session_run(backend, run_dir, replies, *, resume=False, max_turns=1000, interrupt=False):
    harness = Harness(backend, exact, sums(4), run_dir=run_dir)
    lm, engine = scripted(replies, interrupt=interrupt)
    sandbox = os.environ.get("DSPY_IMPLANT_TEST_SANDBOX") or ("auto" if bwrap_works() else "none")  # "none" for coverage runs under uv --with
    settings = SessionSettings(max_passes=5, max_code_runs=10, sandbox=sandbox, kernel_timeout=120,
                               max_turns=max_turns, verify_limits=vf.Limits(min_firing_cases=3, min_silent_cases=3))
    choice = run_machine_session(harness=harness, best=Config(PROGRAM, ()), metric=exact, writer_lm=lm, writer_dir=run_dir / "writer",
                                 failures="(none)", settings=settings, task_description="A toy task.", resume=resume)
    return choice, engine


def test_a_scripted_writer_runs_a_full_session(tiny_backend, tmp_path):
    choice, engine = session_run(tiny_backend, tmp_path / "run", [REGISTER, VERIFY, COMPARE, CHOOSE, FINAL])
    writer_dir = tmp_path / "run" / "writer"
    work = writer_dir / "work"
    assert choice == MachineChoice(["copy"], "Write the letter, then x.", FINAL, {})
    sent = [conversation[-1][1] for conversation in engine.seen]
    task = (writer_dir / "task_prompt.txt").read_text()
    assert sent[0] == task
    assert "A toy task." in task
    assert f"{work}/practice.jsonl (4 examples)" in task
    assert "registered copy: stack 1 has 1 ReLU units" in sent[1]
    assert "cases: 6 (3 where it writes, 3 where it stays silent)" in sent[1]
    assert "the machine matches all of them" in sent[1]
    assert sent[2].startswith("RESULT of forward pass 1:")
    assert '"passed": true' in sent[2]
    assert sent[3].startswith("RESULT of forward pass 2:")
    assert '"paired"' in sent[3]
    assert "chosen: ['copy']" in sent[4]
    assert sent[4].endswith("[forward passes used: 2 of 5; Python runs used: 2 of 10]")
    events = [json.loads(line)["kind"] for line in (writer_dir / "transcript.jsonl").read_text().splitlines()]
    assert events == ["python", "forward", "forward", "python", "final"]
    assert (writer_dir / "final_answer.md").read_text() == FINAL
    assert json.loads((writer_dir / "tool_state.json").read_text())["verified"]["copy"]["passed"]
    saved = json.loads((writer_dir / "choice.json").read_text())
    assert (saved["machines"], saved["rejected"], saved["writer_usage"]["calls"]) == (["copy"], {}, 5)
    assert read_notes(work) == "copy: verified"
    practice = [json.loads(line) for line in (work / "practice.jsonl").read_text().splitlines()]
    assert practice[0] == {"id": "train_0", "inputs": {"question": "What is 0 + 1?"}, "labels": {"answer": "1"}}


def test_an_interrupted_session_resumes_with_its_verified_machines(tiny_backend, tmp_path):
    run_dir = tmp_path / "run"
    from dspy.utils.exceptions import LMUnexpectedError

    with pytest.raises(LMUnexpectedError, match="the connection was lost"):
        session_run(tiny_backend, run_dir, [REGISTER, VERIFY], interrupt=True)
    for name in [n for n in mf.SPECS if n not in mf.LIBRARY]:  # a new process: nothing installed
        del mf.SPECS[name]
    choice, engine = session_run(tiny_backend, run_dir, [CHOOSE, FINAL], resume=True)
    assert choice.machines == ["copy"]  # verified before the interruption, still attachable after it
    handoff = engine.seen[0][0][1]
    assert handoff.startswith("HANDOFF. The run was resumed after an interruption")
    assert "YOUR MACHINES:\nregistered: copy\npassed verify (attachable): copy" in handoff
    assert "[forward passes used: 1 of 5; Python runs used: 1 of 10]" in handoff


# --- the loop's rules, with a fake kernel and tool ----------------------------------------------------------------------
class FakeKernel:
    def __init__(self):
        self.ran = []

    def run(self, code):
        self.ran.append(code)
        return f"ran {len(self.ran)}"


class FakeTool:
    budget = None

    def __init__(self, work):
        self.work = Path(work)
        self.verified = {}
        self.requests = []
        self.restored = None

    def handle(self, body, k):
        self.requests.append((body, k))
        if "refuse" in body:
            return "FORWARD REQUEST FAILED (not counted): no", False
        return f"RESULT of forward pass {k}", True

    def describe(self):
        return "registered: copy\npassed verify (attachable): copy"

    def verified_machines(self):
        return [n for n, ok in self.verified.items() if ok]

    def verified_machine(self, name):
        return f"machine {name}" if self.verified.get(name) else None

    def state(self):
        return {"verified": dict(self.verified)}

    def restore(self, state):
        self.restored = state


def make_session(tmp_path, replies, *, passes=3, code_runs=5, **kw):
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    lm, engine = scripted(replies)
    tool, kernel = FakeTool(work), FakeKernel()
    session = MachineSession(writer_lm=lm, kernel=kernel, tool=tool, budget=Budget(max_passes=passes, max_code_runs=code_runs),
                             run_dir=tmp_path / "writer", work_dir=work, task_prompt="THE TASK", **kw)
    return session, engine, tool, kernel


def sent(engine):
    return [conversation[-1][1] for conversation in engine.seen]


def test_a_tool_with_its_own_budget_is_refused(tmp_path):
    tool = FakeTool(tmp_path)
    tool.budget = Budget()
    with pytest.raises(ValueError, match="budget=None"):
        MachineSession(writer_lm=None, kernel=None, tool=tool, budget=Budget(), run_dir=tmp_path, work_dir=tmp_path, task_prompt="t")


def test_blocks_need_an_explanation(tmp_path):
    session, engine, _, kernel = make_session(tmp_path, ["```python\nx = 1\n```", "Setting x.\n```python\nx = 1\n```"], max_turns=2)
    session.run()
    assert sent(engine)[1].startswith("This block was not run: explain in plain English")
    assert kernel.ran == ["x = 1"]
    session, engine, _, kernel = make_session(tmp_path / "b", ["```python\nx = 1\n```"], max_turns=1, require_explanations=False)
    session.run()
    assert kernel.ran == ["x = 1"]


def test_an_invalid_reply_is_sent_back(tmp_path):
    session, engine, *_ = make_session(tmp_path, ["Two.\n```python\na\n```\n```python\nb\n```"], max_turns=2)
    session.run()
    assert "exactly one ```python or ```forward block" in sent(engine)[1]


def test_the_writer_cannot_stop_before_choosing_until_nudged_enough(tmp_path):
    session, engine, *_ = make_session(tmp_path, ["done", "done", "done", "really done"], max_nudges=3)
    assert session.run() == "really done"
    assert all(m.startswith("The session continues until you have chosen your machines or all 3 forward passes are used (3 left).")
               for m in sent(engine)[1:])
    assert session.turn == 4


def test_the_writer_may_stop_once_it_has_chosen(tmp_path):
    session, *_ = make_session(tmp_path, ["done"])
    (tmp_path / "work" / "choice.json").write_text(json.dumps({"machines": [], "instructions": None}))
    assert session.run() == "done"
    assert session.turn == 1


def test_forward_passes_are_counted_only_when_they_ran_and_end_with_a_hint(tmp_path):
    replies = [forward("a", {"refuse": 1}), forward("b", {"x": 1}), forward("c", {"x": 2}), forward("d", {"x": 3}), forward("e", {"x": 4}), "done"]
    session, engine, tool, _ = make_session(tmp_path, replies, passes=2)
    session.run()
    msgs = sent(engine)
    assert msgs[1].startswith("FORWARD REQUEST FAILED (not counted)")
    assert [k for _, k in tool.requests] == [1, 1, 2]
    assert "That was your last forward pass. Make your final choice: call choose_machines" in msgs[3]
    assert msgs[4].startswith("No forward passes are left. Make your final choice")
    assert session.done
    assert session.budget.passes_used == 2


def test_python_runs_have_their_own_budget(tmp_path):
    session, engine, _, kernel = make_session(tmp_path, [python("a", "1"), python("b", "2"), python("c", "3")], code_runs=1, max_turns=3)
    session.run()
    assert kernel.ran == ["1"]
    assert sent(engine)[2].startswith("No Python runs are left (all 1 used)")


def test_max_turns_ends_the_session(tmp_path):
    session, *_ = make_session(tmp_path, [python("a", "1")] * 5, max_turns=3)
    assert session.run() == "(the session reached max_turns without a final answer)"
    assert session.done


def test_a_handoff_restarts_the_conversation_with_the_notes_and_the_machines(tmp_path):
    session, engine, *_ = make_session(tmp_path, [python("a", "1"), python("b", "2"), python("c", "3")], handoff_every=2, max_turns=3)
    (tmp_path / "work" / "notes.md").write_text("my findings")
    session.run()
    third = engine.seen[2]
    assert len(third) == 1  # a fresh conversation
    text = third[0][1]
    assert text.startswith("HANDOFF. The conversation was restarted to keep it short; the kernel and its variables are unchanged.")
    assert "THE TASK" in text
    assert "YOUR NOTEBOOK (notes.md):\nmy findings" in text
    assert "YOUR MACHINES:\nregistered: copy\npassed verify (attachable): copy" in text
    assert text.endswith("OUTPUT of Python run 2 of at most 5:\n```\nran 2\n```\n[forward passes used: 0 of 3; Python runs used: 2 of 5]")


def test_resume_continues_with_a_handoff_and_restores_the_tools_state(tmp_path):
    session, _, tool, _ = make_session(tmp_path, [python("a", "1")], max_turns=1)
    tool.verified = {"copy": True}
    session.run()
    session.done = False
    session.save_state()
    again, engine, tool2, _ = make_session(tmp_path, ["done"], max_nudges=0)
    assert again.run(resume=True) == "done"
    assert tool2.restored == {"verified": {"copy": True}}
    assert engine.seen[0][0][1].startswith("HANDOFF. The run was resumed after an interruption: the kernel was restarted")
    assert again.turn == 2
    finished, engine, *_ = make_session(tmp_path, [], max_nudges=0)
    assert finished.run(resume=True) == "done"  # already finished: nothing is asked
    assert engine.seen == []


def test_resume_without_saved_state_starts_fresh(tmp_path):
    session, engine, tool, _ = make_session(tmp_path, ["done"], max_nudges=0)
    session.run(resume=True)
    assert engine.seen[0][0][1] == "THE TASK"
    assert tool.restored is None


# --- reading the work folder: never through a link -------------------------------------------------------------------
def test_read_notes_never_follows_a_link(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("PRIVATE KEY")
    (tmp_path / "notes.md").symlink_to(secret)
    assert read_notes(tmp_path).startswith("(notes.md was not read: notes.md is a link rather than a file")
    assert "PRIVATE" not in read_notes(tmp_path)
    (tmp_path / "notes.md").unlink()
    assert read_notes(tmp_path) == ""
    (tmp_path / "notes.md").write_text("x" * 50)
    assert read_notes(tmp_path, limit=10) == "x" * 10
    (tmp_path / "notes.md").write_bytes(b"y" * ((1 << 20) + 1))
    assert read_notes(tmp_path).startswith("(notes.md was not read: notes.md has 1,048,577 bytes")


def test_the_choice_keeps_only_verified_unchanged_machines(tmp_path):
    session, _, tool, _ = make_session(tmp_path, [])
    tool.verified = {"good": True, "changed": False}
    (tmp_path / "work" / "choice.json").write_text(json.dumps({"machines": ["good", "changed", "never", "good"], "instructions": {"predict": "Do it."}}))
    session.final_answer = "notes"
    choice = session.choice()
    assert choice == MachineChoice(["good"], {"predict": "Do it."}, "notes", {
        "changed": "registered again (or unreadable) since it passed verify", "never": "it never passed verify"})
    assert choice.loaded == {"good": "machine good"}


@pytest.mark.parametrize("content", ["{", "[]", '{"machines": "good"}', '{"machines": [1]}'])
def test_a_malformed_choice_counts_as_no_choice(tmp_path, content):
    session, _, tool, _ = make_session(tmp_path, [])
    tool.verified = {"good": True}
    (tmp_path / "work" / "choice.json").write_text(content)
    assert session.choice().machines == []
    assert session._read_choice() is None


def test_a_linked_choice_is_not_read_and_bad_instructions_are_dropped(tmp_path):
    session, _, tool, _ = make_session(tmp_path, [])
    tool.verified = {"good": True}
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"machines": ["good"]}))
    (tmp_path / "work" / "choice.json").symlink_to(elsewhere)
    assert session.choice().machines == []
    (tmp_path / "work" / "choice.json").unlink()
    (tmp_path / "work" / "choice.json").write_text(json.dumps({"machines": ["good"], "instructions": 7}))
    assert session.choice().instructions is None


def test_resume_without_tool_state_restores_nothing(tmp_path):
    session, *_ = make_session(tmp_path, [python("a", "1")], max_turns=1)
    session.run()
    session.done = False
    session.save_state()
    (tmp_path / "writer" / "tool_state.json").unlink()  # e.g. a crash between the two state files
    again, _, tool, _ = make_session(tmp_path, ["done"], max_nudges=0)
    again.run(resume=True)
    assert tool.restored is None


def test_turns_that_run_nothing_still_stop_at_the_turn_cap_and_a_higher_cap_resumes(tmp_path):
    invalid = "Two blocks.\n```python\na\n```\n```python\nb\n```"
    session, engine, _, kernel = make_session(tmp_path, [invalid] * 10, max_turns=4)
    assert session.run() == "(the session reached max_turns without a final answer)"
    assert (len(engine.seen), kernel.ran, session.budget.passes_used, session.budget.code_runs_used) == (4, [], 0, 0)
    same, engine, *_ = make_session(tmp_path, ["done"], max_turns=4)
    assert same.run(resume=True) == "(the session reached max_turns without a final answer)"  # the same cap ends it at once
    assert engine.seen == []
    higher, engine, *_ = make_session(tmp_path, ["done"], max_turns=10, max_nudges=0)
    assert higher.run(resume=True) == "done"
    assert engine.seen[0][0][1].startswith("HANDOFF. The run was resumed")
    assert higher.turn == 5


def test_the_turn_cap_defaults_to_twice_the_passes_and_runs():
    assert SessionSettings(max_passes=8, max_code_runs=60).turn_cap() == 136
    assert SessionSettings(max_passes=8, max_code_runs=60, max_turns=20).turn_cap() == 20



def test_a_session_that_ended_with_an_empty_final_reply_stays_finished(tmp_path):
    session, *_ = make_session(tmp_path, [""], max_nudges=0)
    assert session.run() == ""
    assert (tmp_path / "writer" / "final_answer.md").read_text() == ""
    again, engine, *_ = make_session(tmp_path, ["more"], max_turns=50)
    assert again.run(resume=True) == ""
    assert engine.seen == []  # a higher cap does not re-open a session that the writer finished
