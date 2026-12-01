"""The writer's forward tool (dspy_implant.writer_tool): request validation, the budget, paired output and verify."""

import json

import dspy
import pytest
from dspy_wsp.budget import Budget
from toy_machines import COPY_SPEC, copy_ref

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant.harness import Harness
from dspy_implant.writer_tool import FAILED, Config, ImplantForwardTool, ToolLimits

from fakes import FakeBackend, sums

PROGRAM = dspy.Predict("question -> answer")
WORD = "calculator"  # the fake calculator fires only when the instructions contain it


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


class FakeVerifier:
    """Verdicts on demand: passes unless the machine is in `failing`; a pass installs the machine as the real verifier does."""

    def __init__(self, machines_dir):
        self.machines_dir = machines_dir
        self.failing = set()
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)
        m = mf.read_machine(self.machines_dir, name)
        passed = name not in self.failing
        if passed:
            mf.install(name, m.data, m.stack1, m.stack2)
        gates = [vf.Gate(g, passed=passed or g != "silence", detail="ok" if passed or g != "silence" else "it writes 3 times") for g in vf.GATES]
        return vf.Verdict(name, m.fingerprint, gates, m)


@pytest.fixture
def setup(tmp_path):
    backend = FakeBackend(require_word=WORD)
    harness = Harness(backend, exact, sums(6), run_dir=tmp_path / "run", seed=3)
    machines = tmp_path / "work" / "machines"
    verifier = FakeVerifier(machines)
    tool = ImplantForwardTool(harness=harness, best=Config(PROGRAM, ()), machines_dir=machines, work_dir=tmp_path / "work", verify=verifier)
    return tool, backend, verifier, tmp_path / "work"


def run(tool, request, k=1):
    out, counted = tool.handle(json.dumps(request) if isinstance(request, dict) else request, k)
    result = json.loads(out.split("```\n")[1].split("\n```")[0]) if counted else None
    return out, counted, result


def save_copy(work, name="copy"):
    mf.save_machine(work / "machines", name, mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "src", [])


# --- validation: refused requests cost nothing -------------------------------------------------------------------------
@pytest.mark.parametrize(("request_", "message"), [
    ("{not json", "invalid JSON"),
    ("[1, 2]", "one JSON object"),
    ({"type": "teacher_forced"}, '"type" must be "generate" or "verify"'),
    ({"type": "generate", "problems": "all", "temperature": 1}, "unknown fields ['temperature']"),
    ({"type": "generate", "problems": "all", "model": "edited"}, '"model" must be "candidate", "best" or "both"'),
    ({"type": "generate", "problems": []}, '"problems" must be "all" or a non-empty list'),
    ({"type": "generate"}, '"problems" must be "all" or a non-empty list'),
    ({"type": "generate", "problems": ["train_0", "nope"]}, "unknown practice ids: ['nope']"),
    ({"type": "generate", "problems": "all", "n": 0}, '"n" must be a positive integer'),
    ({"type": "generate", "problems": "all", "n": True}, '"n" must be a positive integer'),
    ({"type": "generate", "problems": "all", "n": 100}, "600 generations requested; at most 512"),
    ({"type": "generate", "problems": "all", "n": 50, "model": "both"}, '300 generations requested; at most 256 per configuration with "both"'),
    ({"type": "generate", "problems": "all", "model": "best", "implants": []}, '"best" runs the current best configuration'),
    ({"type": "generate", "problems": "all", "implants": "calc_s4"}, '"implants" must be a list of machine names'),
    ({"type": "generate", "problems": "all", "implants": ["nope"]}, "'nope' is not a library machine, and no machine of that name has passed verify"),
    ({"type": "generate", "problems": "all", "implants": ["calc"]}, "machine 'calc' cannot be attached"),
    ({"type": "generate", "problems": "all", "implants": ["calc_s4", "calc_s3"]}, "both in the 'calc' family"),
    ({"type": "generate", "problems": "all", "instructions": ""}, '"instructions" must be a non-empty text'),
    ({"type": "generate", "problems": "all", "instructions": {"other": "x"}}, "unknown predictors ['other']"),
    ({"type": "verify", "machine": "Bad-Name"}, "lowercase letters"),
    ({"type": "verify", "machine": "copy", "extra": 1}, "unknown fields ['extra']"),
    ({"type": "verify", "machine": "absent"}, "no registered machine named 'absent'; registered: none"),
])
def test_bad_requests_are_refused_and_not_counted(setup, request_, message):
    tool, backend, _, _ = setup
    out, counted, _ = run(tool, request_)
    assert not counted
    assert out.startswith(FAILED)
    assert message in out
    assert backend.attached == []


def test_instructions_as_text_need_a_single_predictor_program(setup):
    tool, *_ = setup
    tool.best = Config(_TwoSteps(), ())
    out, counted, _ = run(tool, {"type": "generate", "problems": "all", "instructions": "Be brief."})
    assert not counted
    assert "this program has 2 predictors (['first', 'second'])" in out


class _TwoSteps(dspy.Module):
    def __init__(self):
        super().__init__()
        self.first = dspy.Predict("question -> draft")
        self.second = dspy.Predict("draft -> answer")

    def forward(self, question):
        return self.second(draft=self.first(question=question).draft)


def test_a_backend_failure_is_not_counted(setup, monkeypatch):
    tool, backend, _, _ = setup

    def broken(names):
        msg = "out of memory"
        raise RuntimeError(msg)

    monkeypatch.setattr(backend, "set_implants", broken)
    out, counted, _ = run(tool, {"type": "generate", "problems": "all"})
    assert (counted, out) == (False, f"{FAILED}RuntimeError: out of memory")


# --- generate ---------------------------------------------------------------------------------------------------------
def test_generate_runs_the_candidate_and_records_calls_and_writes(setup):
    tool, backend, _, work = setup
    out, counted, result = run(tool, {"type": "generate", "problems": ["train_0", "train_1"], "implants": ["calc_s4"],
                                      "instructions": f"Use the {WORD}."}, k=4)
    assert counted
    assert out.startswith("RESULT of forward pass 4:\n```\n")
    assert (result["model"], result["generations"], result["implants"]) == ("candidate", 2, {"candidate": ["calc_s4"]})
    assert (result["score"], result["fired_share"]) == (1.0, 1.0)
    assert result["files"] == [str(work / "gen_4.jsonl")]
    rows = [json.loads(line) for line in (work / "gen_4.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["train_0", "train_1"]
    assert rows[0]["calls"][0]["writes"][0]["machine"] == "calc_s4"
    assert rows[0]["fired"]
    assert backend.attached == [("calc_s4",)]


def test_generate_best_runs_the_current_configuration(setup):
    tool, backend, _, _ = setup
    tool.best = Config(PROGRAM, ("calc_s4",))
    _, counted, result = run(tool, {"type": "generate", "problems": "all", "model": "best", "n": 2})
    assert counted
    assert (result["generations"], result["graded"], result["implants"]) == (12, 12, {"best": ["calc_s4"]})
    assert result["score"] == 0.0  # the calculator needs the instruction word, which the best program lacks
    assert backend.attached == [("calc_s4",)]


def test_both_compares_the_candidate_with_the_best_on_the_same_seeds(setup):
    tool, backend, _, work = setup
    _, counted, result = run(tool, {"type": "generate", "model": "both", "problems": "all", "implants": ["calc_s4"],
                                    "instructions": f"Use the {WORD}."}, k=2)
    assert counted
    assert result["best"]["score"] == 0.0
    assert result["candidate"]["score"] == 1.0
    paired = result["paired"]
    assert (paired["items"], paired["gain"], paired["improved"], paired["worsened"]) == (6, 1.0, 6, 0)
    assert paired["ci95"] == [1.0, 1.0]
    assert result["files"] == [str(work / "gen_2_best.jsonl"), str(work / "gen_2_candidate.jsonl")]
    assert backend.seeds[:6] == backend.seeds[6:]  # each item ran with the same seed in both configurations
    assert backend.attached == [(), ("calc_s4",)]


def test_the_candidate_defaults_to_the_best_implants(setup):
    tool, _, _, _ = setup
    tool.best = Config(PROGRAM, ("calc_s4",))
    _, _, result = run(tool, {"type": "generate", "problems": ["train_0"]})
    assert result["implants"] == {"candidate": ["calc_s4"]}


def test_instructions_go_to_the_named_predictor_and_leave_the_best_program_alone(setup):
    _tool, _, _, _ = setup
    two = _TwoSteps()
    new = ImplantForwardTool._with_instructions(two, {"second": "Answer in one word."})
    assert new.second.signature.instructions == "Answer in one word."
    assert two.second.signature.instructions != "Answer in one word."
    assert new.first.signature.instructions == two.first.signature.instructions


def test_a_request_can_come_from_a_file_in_the_work_folder(setup, tmp_path):
    tool, _, _, work = setup
    (work / "req.json").write_text(json.dumps({"type": "generate", "problems": ["train_0"]}))
    _, counted, result = run(tool, {"file": "req.json"})
    assert counted
    assert result["generations"] == 1
    (tmp_path / "outside.json").write_text(json.dumps({"type": "generate", "problems": ["train_0"]}))
    for name, message in (("../outside.json", "must name a plain file directly in the work folder"), (3, "must name a plain file"),
                          ("absent.json", "there is no file 'absent.json'")):
        out, counted, _ = run(tool, {"file": name})
        assert not counted
        assert message in out
    (work / "link.json").symlink_to(tmp_path / "outside.json")  # a valid request, but outside: never read through a link
    out, counted, _ = run(tool, {"file": "link.json"})
    assert (counted, "link.json is a link rather than a file" in out) == (False, True)
    (work / "bad.json").write_text("{")
    assert "not valid JSON" in run(tool, {"file": "bad.json"})[0]
    (work / "nested.json").write_text(json.dumps({"file": "req.json"}))
    assert "one JSON request object" in run(tool, {"file": "nested.json"})[0]


def test_results_never_go_through_a_link_the_writer_planted(setup, tmp_path):
    """The writer's sandboxed code can write its work folder and predict the pass number: a link it plants where a result
    will go must be replaced, never followed to a file outside the sandbox."""
    tool, _, _, work = setup
    save_copy(work)
    precious = tmp_path / "precious.txt"
    precious.write_text("PRECIOUS")
    for name in ("gen_1.jsonl", "gen_2_best.jsonl", "gen_2_candidate.jsonl", "verify_3.json"):
        (work / name).symlink_to(precious)
    assert run(tool, {"type": "generate", "problems": "all"}, k=1)[1]
    assert run(tool, {"type": "generate", "model": "both", "problems": "all"}, k=2)[1]
    assert run(tool, {"type": "verify", "machine": "copy"}, k=3)[1]
    assert precious.read_text() == "PRECIOUS"
    for name in ("gen_1.jsonl", "gen_2_best.jsonl", "gen_2_candidate.jsonl", "verify_3.json"):
        assert not (work / name).is_symlink()
    assert len((work / "gen_1.jsonl").read_text().splitlines()) == 6
    assert json.loads((work / "verify_3.json").read_text())["name"] == "copy"
    assert not list(work.glob(".*.tmp"))


# --- the budget -------------------------------------------------------------------------------------------------------
def test_with_a_budget_each_pass_costs_one_unit_and_refused_requests_cost_nothing(setup):
    tool, *_ = setup
    tool.budget = Budget(max_passes=2, max_code_runs=0)
    out, counted, _ = run(tool, {"type": "generate", "problems": ["train_0"]})
    assert counted
    assert out.endswith("[forward passes used: 1 of 2]")
    assert not run(tool, {"type": "generate", "problems": ["nope"]})[1]
    assert tool.budget.passes_used == 1
    assert run(tool, {"type": "generate", "problems": ["train_0"], "model": "both"})[1]  # "both" is one pass
    assert tool.budget.passes_used == 2
    out, counted, _ = run(tool, {"type": "generate", "problems": ["train_0"]})
    assert (counted, out) == (False, f"{FAILED}no forward passes are left")
    assert tool.budget.passes_used == 2


def test_without_a_budget_the_caller_counts(setup):
    tool, *_ = setup
    for k in range(1, 4):
        assert run(tool, {"type": "generate", "problems": ["train_0"]}, k=k)[1]
    assert tool.budget is None


def test_custom_limits(setup):
    tool, *_ = setup
    tool.limits = ToolLimits(max_generations=3, max_generations_both=1)
    assert "6 generations requested; at most 3" in run(tool, {"type": "generate", "problems": "all"})[0]
    assert run(tool, {"type": "generate", "problems": ["train_0", "train_1", "train_2"]})[1]


# --- verify and writer-built machines ---------------------------------------------------------------------------------
def test_verify_records_a_passing_machine_which_generate_can_then_attach(setup):
    tool, backend, _verifier, work = setup
    save_copy(work)
    _out, counted, result = run(tool, {"type": "verify", "machine": "copy"}, k=5)
    assert counted
    assert (result["machine"], result["passed"]) == ("copy", True)
    assert result["report"][0].startswith("verify copy: PASSED")
    assert result["file"] == str(work / "verify_5.json")
    assert json.loads((work / "verify_5.json").read_text())["passed"] is True
    assert tool.verified_machines() == ["copy"]
    _, counted, result = run(tool, {"type": "generate", "problems": ["train_0"], "implants": ["copy", "calc_s4"]})
    assert counted
    assert backend.attached == [("copy", "calc_s4")]


def test_a_failing_machine_cannot_be_attached(setup):
    tool, _, verifier, work = setup
    save_copy(work)
    verifier.failing.add("copy")
    _, counted, result = run(tool, {"type": "verify", "machine": "copy"})
    assert counted  # the verifier ran: the pass counts even though the machine failed
    assert result["passed"] is False
    assert "  silence: FAILED: it writes 3 times" in result["report"]
    out, counted, _ = run(tool, {"type": "generate", "problems": ["train_0"], "implants": ["copy"]})
    assert not counted
    assert "no machine of that name has passed verify" in out


def test_a_machine_that_failed_verify_again_is_no_longer_attachable(setup):
    tool, _, verifier, work = setup
    save_copy(work)
    assert run(tool, {"type": "verify", "machine": "copy"})[2]["passed"]
    verifier.failing.add("copy")
    assert not run(tool, {"type": "verify", "machine": "copy"})[2]["passed"]
    assert tool.verified_machines() == []


def test_a_machine_registered_again_after_verify_must_be_verified_again(setup):
    tool, _, _, work = setup
    save_copy(work)
    assert run(tool, {"type": "verify", "machine": "copy"})[1]
    mf.save_machine(work / "machines", "copy", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "src", [{"context": "a x", "expected": "a z"}])
    out, counted, _ = run(tool, {"type": "generate", "problems": ["train_0"], "implants": ["copy"]})
    assert not counted
    assert "'copy' changed since it passed verify (it was registered again); verify it again" in out
    assert tool.verified_machines() == []
    (work / "machines" / "copy" / "spec.json").write_text("{")
    out, _, _ = run(tool, {"type": "generate", "problems": ["train_0"], "implants": ["copy"]})
    assert "'copy' cannot be read" in out
    assert tool.verified_machines() == []


def test_verify_drops_the_backends_cached_build(setup):
    tool, backend, _, work = setup
    save_copy(work)
    backend._machines = {"copy": "old build", "calc_s4": "kept"}
    run(tool, {"type": "verify", "machine": "copy"})
    assert backend._machines == {"calc_s4": "kept"}


# --- on the tiny host, with the real verifier ---------------------------------------------------------------------------
def test_verify_and_generate_on_a_real_backend(tmp_path):
    from dspy_implant import ImplantBackend
    from dspy_implant import _writer_kernel as wk

    from tiny import make_tiny_model

    backend = ImplantBackend(str(make_tiny_model(tmp_path / "tiny")), device="cpu", dtype="float32", temperature=0.0, max_tokens=4, cache_dir=False)
    work = tmp_path / "work"
    wk.MachineAPI(backend.tokenizer, work).register_machine("copy", COPY_SPEC, copy_ref, ["a x", "b x", "c a x", "c x", "x", "b"])
    del mf.SPECS["copy"]
    harness = Harness(backend, exact, sums(2), run_dir=tmp_path / "run")
    tool = ImplantForwardTool(harness=harness, best=Config(PROGRAM, ()), machines_dir=work / "machines", work_dir=work,
                              verify_limits=vf.Limits(min_firing_cases=3, min_silent_cases=3))
    _, counted, result = run(tool, {"type": "verify", "machine": "copy"})
    assert counted
    assert result["passed"], result["report"]
    _, counted, result = run(tool, {"type": "generate", "problems": "all", "model": "both", "implants": ["copy"]})
    assert counted
    assert backend.implants == ("copy",)
    assert result["paired"]["items"] == 2


def test_a_writer_machine_in_the_best_configuration_is_frozen(setup):
    tool, _, verifier, work = setup
    save_copy(work)
    assert run(tool, {"type": "verify", "machine": "copy"})[1]
    verified = tool.verified_machine("copy")
    assert verified.fingerprint == tool.verified["copy"].fingerprint
    tool.best = Config(PROGRAM, ("copy",))  # e.g. the session promoted it
    mf.save_machine(work / "machines", "copy", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "v2", [{"context": "a x", "expected": "a z"}])
    out, counted, _ = run(tool, {"type": "verify", "machine": "copy"})
    assert not counted
    assert "'copy' is part of the current best configuration; register the new version under a new name" in out
    assert verifier.calls == ["copy"]  # the second verify never ran
    assert tool.verified_machine("copy") is verified
    assert tool.verified_machine("other") is None
    _, counted, result = run(tool, {"type": "generate", "problems": ["train_0"], "model": "best"})
    assert counted  # "best" still runs the verified version from SPECS
    assert result["implants"] == {"best": ["copy"]}


# --- for the session: describe, state and restore ------------------------------------------------------------------------
def test_describe_lists_registered_verified_and_changed_machines(setup):
    tool, _, _, work = setup
    assert tool.describe() == "registered: none\npassed verify (attachable): none"
    save_copy(work)
    save_copy(work, "other")
    run(tool, {"type": "verify", "machine": "copy"})
    run(tool, {"type": "verify", "machine": "other"})
    save_copy(work, "other")  # registered again with the same bytes: still verified
    assert tool.describe() == "registered: copy, other\npassed verify (attachable): copy, other"
    mf.save_machine(work / "machines", "other", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "src", [{"context": "x", "expected": ""}])
    assert tool.describe() == ("registered: copy, other\npassed verify (attachable): copy\n"
                               "registered again (or unreadable) since they passed verify, so not attachable: other")


def test_state_and_restore_bring_back_only_unchanged_verified_machines(setup, tmp_path):
    tool, _, verifier, work = setup
    save_copy(work)
    save_copy(work, "other")
    save_copy(work, "gone")
    for name in ("copy", "other", "gone"):
        run(tool, {"type": "verify", "machine": name})
    state = json.loads(json.dumps(tool.state()))
    assert set(state["verified"]) == {"copy", "other", "gone"}
    mf.save_machine(work / "machines", "other", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "src", [{"context": "x", "expected": ""}])
    import shutil

    shutil.rmtree(work / "machines" / "gone")
    state["verified"]["failed"] = {**state["verified"]["copy"], "passed": False}
    for name in ("copy", "other", "gone"):
        mf.SPECS.pop(name, None)
    fresh = ImplantForwardTool(harness=tool.harness, best=tool.best, machines_dir=work / "machines", work_dir=work, verify=verifier)
    fresh.restore(state)
    assert list(fresh.verified) == ["copy"]
    assert "copy" in mf.SPECS
    assert fresh.verified["copy"].passed
    assert fresh.verified_machine("copy").fingerprint == state["verified"]["copy"]["fingerprint"]
    assert run(fresh, {"type": "generate", "problems": ["train_0"], "implants": ["copy"]})[1]
    fresh.restore({})
    assert list(fresh.verified) == ["copy"]


def test_verdicts_are_restored_only_on_the_host_they_were_verified_on(setup, caplog):
    tool, backend, verifier, work = setup
    backend.host_key = "qwen@main:aaaa"
    save_copy(work)
    run(tool, {"type": "verify", "machine": "copy"})
    state = json.loads(json.dumps(tool.state()))
    assert state["host"] == "qwen@main:aaaa"
    mf.SPECS.pop("copy")
    backend.host_key = "qwen@main:bbbb"  # resumed with another dtype or revision: the reader, head and silence checks may not hold
    fresh = ImplantForwardTool(harness=tool.harness, best=tool.best, machines_dir=work / "machines", work_dir=work, verify=verifier)
    fresh.restore(state)
    assert fresh.verified == {}
    assert "copy" not in mf.SPECS
    assert "verified on host qwen@main:aaaa, this is qwen@main:bbbb" in caplog.text
    backend.host_key = "qwen@main:aaaa"
    fresh.restore(state)
    assert list(fresh.verified) == ["copy"]
