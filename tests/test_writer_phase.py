"""The writer phase of compile (step 4c, dspy_implant.writer_phase): new machines join, GEPA and pruning run again, and
the machines are saved with the program. A fake backend and a fake session stand in for the host and the writer."""

import json
import re

import dspy
import pytest
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events
from dspy_wsp.backends.base import LOADED_BACKENDS
from dspy_wsp.kernel import KernelError
from toy_machines import COPY_SPEC

from dspy_implant import ImplantOptimizer, ImplantProgram, load_compiled
from dspy_implant import machine_files as mf
from dspy_implant import writer_phase as wp
from dspy_implant.backend import ImplantCall, ImplantWrite
from dspy_implant.registry import TRIGGERS, resolve_machines
from dspy_implant.writer_session import MachineChoice, SessionSettings

from fakes import FakeBackend, fake_writer, sums
from tiny import make_tiny_model

WORD = "ADDER"  # the fake host answers right only with a writer-built 'adder' attached and this word in its instructions
INSTRUCTION = f"Write the sum after {WORD}. Answer with the number only."


def exact(example, pred):
    return float(pred.answer.strip() == example.answer)


@pytest.fixture(autouse=True)
def restore_registries():
    from micromachines import DESCRIPTION

    before = (set(mf.SPECS), set(TRIGGERS), set(DESCRIPTION))
    yield
    for names, registry in zip(before, (mf.SPECS, TRIGGERS, DESCRIPTION), strict=True):
        for name in set(registry) - names:
            del registry[name]


# --- a fake host that only a writer-built machine can fix ---------------------------------------------------------------
class AdderEngine:
    def __init__(self, backend):
        self.backend = backend

    def complete(self, request):
        prompt = "\n".join(m.text or "" for m in request.messages)
        system = request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ()))
        a, b = map(int, re.findall(r"What is (\d+) \+ (\d+)\?", prompt)[-1])
        adder = next((n for n in self.backend.implants if n.startswith("adder_")), None)
        fires = adder is not None and WORD in system
        ans = a + b if fires else a + b + 1
        writes = (ImplantWrite(offset=1, machine=adder, symbol="OA", token_id=0, token=str(ans)[0]),) if fires else ()
        text = f"[[ ## answer ## ]]\n{ans}\n\n[[ ## completed ## ]]"
        self.backend._record(ImplantCall(prompt=prompt, completion=text, finish_reason="stop", input_tokens=10, output_tokens=5, writes=writes))
        return Response(id=None, model="fake", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


class AdderBackend(FakeBackend):
    def __init__(self):
        super().__init__(concurrency=2)
        self._lm = dspy.LM("fake/adder", engine=AdderEngine(self), cache=False)
        self._machines = {}

    def set_implants(self, names):
        super().set_implants(resolve_machines(names))  # unknown names are refused, as ImplantBackend refuses them


class FakeSession:
    """Stands in for run_machine_session: the 'writer' registers and verifies one machine and chooses it."""

    def __init__(self, name="adder", instructions=INSTRUCTION, chosen=None):
        self.name, self.instructions, self.chosen = name, instructions, chosen
        self.calls = []

    def __call__(self, *, harness, best, metric, writer_lm, writer_dir, failures, settings, task_description):
        self.calls.append({"best": best, "failures": failures, "settings": settings, "task_description": task_description})
        machines = writer_dir / "work" / "machines"
        mf.save_machine(machines, self.name, mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "# the writer's cells\n", [])
        m = mf.read_machine(machines, self.name)
        mf.install(self.name, m.data, m.stack1, m.stack2)  # as the session's verify does, under the writer's own name
        chosen = self.chosen if self.chosen is not None else [self.name]
        return MachineChoice(chosen, self.instructions, "notes", {}, dict.fromkeys(chosen, m))


def compile_with_writer(tmp_path, monkeypatch, session, *, max_passes=10, **kw):
    monkeypatch.setattr(wp, "run_machine_session", session)
    backend = AdderBackend()
    writer, _ = fake_writer(INSTRUCTION)
    opt = ImplantOptimizer(exact, writer_lm=writer, student_model=backend, machines=["sum_fn"], max_passes=max_passes, holdout=4,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 30, "reflection_minibatch_size": 2},
                           allow_new_machines=True, sandbox="none", writer_kwargs={"max_passes": 3, "gepa_metric_calls": 20}, **kw)
    compiled = opt.compile(dspy.Predict("question -> answer"), trainset=sums(12), valset=sums(6, start=100))
    return compiled, backend


def test_a_verified_writer_machine_joins_the_pool_and_wins(tmp_path, monkeypatch):
    session = FakeSession()
    compiled, _backend = compile_with_writer(tmp_path, monkeypatch, session)
    rep = compiled.implant_report
    w = rep["writer"]
    (joined,) = w["new_machines"]
    fingerprint = w["new_machines"][joined]["fingerprint"]
    assert joined == f"adder_{fingerprint[:8]}"
    assert w["new_machines"][joined]["from"] == "adder"
    assert rep["pruning"]["dropped"]["sum_fn"].startswith("never fired")
    assert w["failures_pass"]["practice_score"] == 0.0
    assert session.calls[0]["best"].implants == ()
    assert "8 of 8 runs scored below 1" in session.calls[0]["failures"]
    assert session.calls[0]["settings"].max_passes == 3
    assert session.calls[0]["settings"].sandbox == "none"
    assert w["session"]["chosen"] == ["adder"]
    assert w["gepa"]["budget"] == {"max_metric_calls": 20}
    assert w["gepa"]["instructions_before"] == {"self": INSTRUCTION}  # the second GEPA starts from the writer's instructions
    assert (tmp_path / "run" / "gepa_writer").is_dir()
    assert w["pool"] == [joined]
    assert w["pruning"]["contributions"] == {joined: 1.0}
    assert w["kept"] == [joined]
    assert compiled.implants == (joined,)
    assert rep["final_check"]["paired"]["gain"] == 1.0
    assert "adder" not in mf.SPECS  # the session's own names are gone; the content name stays
    assert joined in mf.SPECS
    assert TRIGGERS[joined].text.startswith("Writer-built machine: copies the letter before x, then writes z.")
    assert INSTRUCTION in TRIGGERS[joined].text
    folder = tmp_path / "run" / "machines" / joined
    assert sorted(p.name for p in folder.iterdir()) == ["cases.json", "circuit.npz", "source.py", "spec.json"]
    assert (folder / "source.py").read_text() == "# the writer's cells\n"
    labels = [p["label"] for p in rep["passes"]]
    assert labels[:3] == ["baseline", "pool", "writer:failures"]
    assert f"without:{joined}" in labels
    assert labels[-3:] == ["arm:library_only", "arm:prompt_only", "arm:implants_only"]  # step 4's result first
    assert rep["final_check"]["arms"]["library_only"]["summary"]["score"] == 0.0  # sum_fn never fired: step 4 = prompt only
    vs = w["vs_library_only"]
    assert (vs["gain"], vs["items"], vs["improved"], vs["worsened"]) == (1.0, 6, 6, 0)
    assert vs["ci95"] == [1.0, 1.0]


def test_the_saved_program_carries_its_writer_machines(tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession())
    (joined,) = compiled.implants
    saved = wp.saved_machines(compiled.implants)  # what dump_state embeds (the fake engine itself cannot be saved)
    state = {"implant": {"writer_machines": saved}}
    assert list(saved) == [joined]
    assert set(saved[joined]["files"]) == {"spec.json", "circuit.npz"}
    assert saved[joined]["trigger"] == TRIGGERS[joined].text
    json.dumps(state, default=str)
    spec = mf.SPECS.pop(joined)
    TRIGGERS.pop(joined)
    assert wp.install_saved(saved, allow_unsafe_lm_state=True) == [joined]
    assert mf.SPECS[joined]["key"] == spec["key"]
    assert TRIGGERS[joined].text == saved[joined]["trigger"]


def test_no_chosen_machine_leaves_the_program_unchanged(tmp_path, monkeypatch):
    compiled, _backend = compile_with_writer(tmp_path, monkeypatch, FakeSession(chosen=[]))
    w = compiled.implant_report["writer"]
    assert w["note"] == "the writer chose no verified machine: the program and its implants are unchanged"
    assert w["new_machines"] == {}
    assert compiled.implants == ()
    assert wp.saved_machines(compiled.implants) == {}


def test_max_new_machines_caps_the_machines_that_join(tmp_path, monkeypatch):
    class TwoMachines(FakeSession):
        def __call__(self, **kw):
            choice = super().__call__(**kw)
            machines = kw["writer_dir"] / "work" / "machines"
            spec = {**COPY_SPEC, "description": "a second machine"}
            mf.save_machine(machines, "other", mf.spec_data(spec), *COPY_SPEC["build"](), "", [])
            choice.machines.append("other")
            choice.loaded["other"] = mf.read_machine(machines, "other")
            return choice

    compiled, _ = compile_with_writer(tmp_path, monkeypatch, TwoMachines(), max_new_machines=1)
    w = compiled.implant_report["writer"]
    assert len(w["new_machines"]) == 1
    assert w["session"]["beyond_max_new_machines"] == ["other"]


def test_unusable_writer_instructions_are_reported_and_gepa_starts_from_the_optimized_program(tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(instructions={"nope": "x"}))
    assert "unknown predictors ['nope']" in compiled.implant_report["writer"]["instructions_not_used"]


@pytest.mark.parametrize(("max_passes", "left"), [(2, 0), (3, 1)])  # baseline + pool use two passes; sum_fn never fires
def test_the_writer_phase_is_skipped_with_fewer_than_two_passes_left(tmp_path, monkeypatch, max_passes, left):
    session = FakeSession()
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, session, max_passes=max_passes)
    assert compiled.implant_report["writer"] == {"note": (
        f"{left} scoring pass(es) left: the writer phase needs 2 (the failures pass and the second pruning's pool pass), so it was "
        "skipped and no writer call was made")}
    assert session.calls == []


def test_a_failing_session_still_restores_the_backend(tmp_path, monkeypatch):
    class Broken(FakeSession):
        def __call__(self, **kw):
            machines = kw["writer_dir"] / "work" / "machines"
            mf.save_machine(machines, "adder", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "", [])
            mf.install("adder", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"]())  # verified, then the session died
            self.backend = kw["harness"].backend
            self.backend.set_implants(["adder"])
            msg = "the writer's kernel died"
            raise RuntimeError(msg)

    broken = Broken()
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, broken)  # the compile goes on with step 4's result
    w = compiled.implant_report["writer"]
    assert w["error"] == "RuntimeError: the writer's kernel died"
    assert w["note"].startswith("the writer session failed: step 4's program and implants are kept")
    assert compiled.implants == ()
    assert "adder" not in mf.SPECS


# --- settings -----------------------------------------------------------------------------------------------------------
def test_writer_settings_from_the_optimizer_arguments():
    s = wp.WriterSettings.from_kwargs(max_new_machines=3, max_code_runs=50, sandbox="none",
                                      writer_kwargs={"max_passes": 7, "kernel_timeout": 60, "gepa_metric_calls": 11, "task_description": "t"})
    assert (s.max_new_machines, s.gepa_metric_calls, s.task_description) == (3, 11, "t")
    assert s.session == SessionSettings(max_passes=7, max_code_runs=50, sandbox="none", kernel_timeout=60)
    assert s.session.turn_cap() == 2 * (7 + 50)  # the hard cap on writer calls, derived when not given
    capped = wp.WriterSettings.from_kwargs(max_new_machines=1, max_code_runs=50, sandbox="none", writer_kwargs={"max_turns": 9})
    assert capped.session.turn_cap() == 9


@pytest.mark.parametrize(("kw", "error", "message"), [
    ({"max_new_machines": 0}, ValueError, "at least 1"),
    ({"writer_kwargs": {"temperature": 1}}, ValueError, r"unknown writer_kwargs \['temperature'\]"),
    ({"sandbox": "maybe"}, ValueError, "sandbox must be 'auto' or 'none'"),
])
def test_bad_writer_settings_are_refused(kw, error, message):
    args = {"max_new_machines": 2, "max_code_runs": 10, "sandbox": "none", "writer_kwargs": None, **kw}
    with pytest.raises(error, match=message):
        wp.WriterSettings.from_kwargs(**args)


def test_sandbox_auto_is_checked_when_the_optimizer_is_built(monkeypatch):
    from dspy_wsp import kernel as wsp_kernel

    monkeypatch.setattr(wsp_kernel.shutil, "which", lambda name: None)
    monkeypatch.setattr(wsp_kernel.sys, "platform", "linux")
    with pytest.raises(KernelError, match="needs bubblewrap"):
        ImplantOptimizer(exact, writer_lm=fake_writer("x")[0], student_model=FakeBackend(), allow_new_machines=True)


def test_allow_new_machines_needs_a_writer():
    with pytest.raises(ValueError, match="allow_new_machines needs writer_lm"):
        ImplantOptimizer(exact, student_model=FakeBackend(), allow_new_machines=True, sandbox="none")
    assert ImplantOptimizer(exact, student_model=FakeBackend()).writer_settings is None


# --- names, adoption and saved machines -----------------------------------------------------------------------------------
def loaded(name="adder", **spec):
    return mf.parse_machine(name, mf.machine_bytes(name, mf.spec_data({**COPY_SPEC, **spec}), *COPY_SPEC["build"]()))


def test_content_names_are_short_valid_and_differ_with_the_content():
    assert wp.content_name("adder", "0123456789abcdef") == "adder_01234567"
    assert wp.content_name("x" * 40, "f" * 64) == "x" * 31 + "_ffffffff"
    a, b = loaded(), loaded(description="something else")
    assert wp.content_name("adder", a.fingerprint) != wp.content_name("adder", b.fingerprint)


def test_adopt_installs_under_content_names_and_registers_triggers():
    m = loaded()
    choice = MachineChoice(["adder"], {"predict": "x"}, "", {}, {"adder": m})
    ((joined, got),) = wp.adopt(choice, max_new=2)
    assert got is m
    assert joined in mf.SPECS
    assert TRIGGERS[joined].text == "Writer-built machine: copies the letter before x, then writes z."  # dict instructions are not quoted
    assert wp.adopt(choice, max_new=0) == []
    wp.register_trigger("bare_12345678", "", "  ")
    assert TRIGGERS["bare_12345678"].text == "Writer-built machine: a machine built by the writer LM."


def test_saved_machines_skips_library_and_unknown_names():
    m = loaded()
    mf.install("adder_00000000", m.data, m.stack1, m.stack2)
    saved = wp.saved_machines(["calc_s4", "missing", "adder_00000000"])
    assert list(saved) == ["adder_00000000"]
    assert saved["adder_00000000"]["trigger"] is None
    assert wp.install_saved({}, allow_unsafe_lm_state=False) == []
    assert wp.install_saved(None, allow_unsafe_lm_state=False) == []


def test_install_saved_needs_the_unsafe_flag_and_checks_the_data():
    m = loaded()
    mf.install("adder_00000000", m.data, m.stack1, m.stack2)
    saved = wp.saved_machines(["adder_00000000"])
    del mf.SPECS["adder_00000000"]
    with pytest.raises(ValueError, match=r"holds writer-built machines \(adder_00000000\).*allow_unsafe_lm_state=True"):
        wp.install_saved(saved, allow_unsafe_lm_state=False)
    assert "adder_00000000" not in mf.SPECS
    for broken in ({"files": {"spec.json": "!!"}}, {"files": {"spec.json": "e30=", "circuit.npz": "not base64!"}}, {}):
        with pytest.raises(mf.MachineError, match="is malformed"):
            wp.install_saved({"adder_00000000": broken}, allow_unsafe_lm_state=True)
    tampered = json.loads(json.dumps(saved))
    tampered["adder_00000000"]["files"]["spec.json"] = "e30="  # {} : not a spec
    with pytest.raises(mf.MachineError, match="does not describe machine"):
        wp.install_saved(tampered, allow_unsafe_lm_state=True)


# --- a real save/load round trip on the tiny host ----------------------------------------------------------------------
def test_a_program_with_a_writer_machine_survives_save_and_load(tmp_path):
    from dspy_wsp.forward import copy_program

    from dspy_implant import ImplantBackend

    m = loaded()
    choice = MachineChoice(["adder"], "Write a letter, then x.", "", {}, {"adder": m})
    ((joined, _),) = wp.adopt(choice, max_new=1)
    tiny = make_tiny_model(tmp_path / "tiny")
    LOADED_BACKENDS.clear()
    backend = ImplantBackend(str(tiny), implants=[joined], device="cpu", dtype="float32", temperature=0.0, max_tokens=4, cache_dir=False)
    program = ImplantProgram(copy_program(dspy.Predict("question -> answer"), backend.lm()), backend, implants=[joined])
    program.save(tmp_path / "program.json")
    assert [w.machine for w in backend.generate("a x").writes][:1] == [joined]
    del mf.SPECS[joined]  # a new process: the machine is known only from the saved file
    TRIGGERS.pop(joined)
    LOADED_BACKENDS.clear()
    with pytest.raises(ValueError, match="holds writer-built machines"):
        load_compiled(tmp_path / "program.json", dspy.Predict("question -> answer"), allow_unsafe_lm_state=False)
    again = load_compiled(tmp_path / "program.json", dspy.Predict("question -> answer"))
    assert again.implants == (joined,)
    assert again._backend is not backend
    assert again._backend.implants == (joined,)
    writes = again._backend.generate("a x").writes
    assert [(w.machine, w.token) for w in writes][:2] == [(joined, "a"), (joined, "z")]
    assert TRIGGERS[joined].text.endswith("Write a letter, then x.")
    from micromachines import DESCRIPTION

    from dspy_implant.registry import describe

    assert DESCRIPTION[joined] == describe(joined) == "copies the letter before x, then writes z"
    fresh = ImplantProgram(dspy.Predict("question -> answer"), again._backend)
    del mf.SPECS[joined]
    LOADED_BACKENDS.clear()
    fresh.load(tmp_path / "program.json", allow_unsafe_lm_state=True)
    assert fresh.implants == (joined,)
    assert joined in mf.SPECS
    LOADED_BACKENDS.clear()


def test_without_writer_instructions_the_second_gepa_starts_from_the_optimized_program(tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(instructions=None))
    w = compiled.implant_report["writer"]
    assert w["gepa"]["instructions_before"] == compiled.implant_report["gepa"]["instructions_after"]
    assert "instructions_not_used" not in w


def test_an_unreadable_source_is_noted_in_the_saved_folder(tmp_path, monkeypatch):
    class LinkedSource(FakeSession):
        def __call__(self, **kw):
            choice = super().__call__(**kw)
            source = kw["writer_dir"] / "work" / "machines" / self.name / "source.py"
            source.unlink()
            source.symlink_to(tmp_path / "elsewhere.py")  # planted by the writer's code
            return choice

    compiled, _ = compile_with_writer(tmp_path, monkeypatch, LinkedSource())
    (joined,) = compiled.implant_report["writer"]["new_machines"]
    assert (tmp_path / "run" / "machines" / joined / "source.py").read_text() == "# (the source was not readable)\n"


def test_forgetting_the_sessions_machines_works_without_a_build_cache(tmp_path):
    from types import SimpleNamespace

    mf.save_machine(tmp_path, "adder", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"](), "", [])
    mf.install("adder", mf.spec_data(COPY_SPEC), *COPY_SPEC["build"]())
    phase = wp.WriterPhase(harness=None, backend=SimpleNamespace(), metric=None, writer_lm=None, settings=None, gepa=None, gepa_kwargs={},
                           prune=None)
    phase._forget_session_machines(tmp_path)
    assert "adder" not in mf.SPECS


def test_a_saved_machine_without_a_trigger_text_installs(tmp_path):
    m = loaded()
    mf.install("adder_00000000", m.data, m.stack1, m.stack2)
    saved = wp.saved_machines(["adder_00000000"])
    del mf.SPECS["adder_00000000"]
    assert wp.install_saved(saved, allow_unsafe_lm_state=True) == ["adder_00000000"]
    assert "adder_00000000" not in TRIGGERS



# --- falling back to step 4 ------------------------------------------------------------------------------------------
def test_a_new_machine_that_does_not_survive_leaves_step_4s_program_and_implants(tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(name="copy"))  # the fake host only answers to adder_*
    rep = compiled.implant_report
    w = rep["writer"]
    (joined,) = w["new_machines"]
    assert w["note"] == "no new machine survived the second pruning: step 4's program and implants are kept"
    assert joined in w["pruning"]["dropped"]
    assert w["kept"] == []
    assert w["gepa"]["instructions_before"] == {"self": INSTRUCTION}  # the second GEPA ran and is reported ...
    assert rep["instructions"] == rep["gepa"]["instructions_after"]  # ... but step 3's instructions stand
    assert compiled.implants == ()
    selection = json.loads((tmp_path / "run" / "selection.json").read_text())
    assert selection["implants"] == []
    assert selection["note"] == w["note"]


@pytest.mark.parametrize(("max_passes", "arms", "skipped"), [
    (5, [], ["library_only"]),  # baseline, pool, failures, second pool and its ablation use all five passes
    (6, ["library_only"], []),  # one pass left: the library-only arm comes first and the optional pair is dropped
    (7, ["library_only"], []),  # two left: still not enough for all three
    (8, ["library_only", "prompt_only", "implants_only"], []),
])
def test_the_library_only_arm_comes_first_within_the_pass_budget(tmp_path, monkeypatch, max_passes, arms, skipped):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(), max_passes=max_passes)
    rep = compiled.implant_report
    assert compiled.implants == tuple(rep["writer"]["kept"])
    assert list(rep["final_check"].get("arms", {})) == arms
    assert list(rep["final_check"].get("arms_skipped", {})) == skipped
    vs = rep["writer"]["vs_library_only"]
    assert (vs is None) == (not arms)
    assert vs is None or vs["gain"] == 1.0


def test_no_library_only_arm_when_the_writer_phase_keeps_step_4s_result(tmp_path, monkeypatch):
    compiled, _ = compile_with_writer(tmp_path, monkeypatch, FakeSession(name="copy"))  # the new machine is pruned again
    rep = compiled.implant_report
    assert set(rep["final_check"]["arms"]) == {"prompt_only", "implants_only"}
    assert "vs_library_only" not in rep["writer"]


def test_library_arm_only_for_a_kept_new_machine():
    step4 = ("step 4's program", ("calc_s4",))
    assert wp.library_arm(*step4, {"new_machines": {"adder_01": {}}, "kept": ["calc_s4", "adder_01"]}) == {"library_only": step4}
    assert wp.library_arm(*step4, {"new_machines": {"adder_01": {}}, "kept": ["calc_s4"]}) == {}  # pruned again
    assert wp.library_arm(*step4, {"new_machines": {}}) == {}  # no machine chosen
    assert wp.library_arm(*step4, {"note": "skipped"}) == {}


def test_paired_vs_library_pairs_the_rows_by_item(tmp_path):
    folder = tmp_path / "final_check"
    folder.mkdir()
    for which, scores in (("compiled", [1, 1, 0, 1]), ("library_only", [0, 1, 0, 0])):
        (folder / f"{which}.jsonl").write_text("".join(json.dumps({"id": f"val_{i}", "sample": 0, "score": s}) + "\n" for i, s in enumerate(scores)))
    p = wp.paired_vs_library(tmp_path, {"arms": {"library_only": {}}})
    assert (p["gain"], p["items"], p["improved"], p["worsened"]) == (0.5, 4, 2, 0)
    assert p["ci95"][0] < 0.5 < p["ci95"][1]
    assert wp.paired_vs_library(tmp_path, {"arms": {"prompt_only": {}}}) is None
    assert wp.paired_vs_library(tmp_path, None) is None


def test_a_second_pruning_without_a_pool_score_leaves_step_4s_result(tmp_path):
    from dspy_implant.harness import Harness

    backend = AdderBackend()
    h = Harness(backend, exact, sums(6), holdout=2, max_passes=5, run_dir=tmp_path / "run")
    program = dspy.Predict("question -> answer")
    calls = []

    def gepa(start, kwargs):
        calls.append(("gepa", kwargs["max_metric_calls"]))
        return "second gepa's program", {}

    def prune(optimized, pool):
        calls.append(("prune", pool))
        return (), {"note": "no pass left to score the pool: no implant kept", "contributions": {}, "dropped": {}}

    phase = wp.WriterPhase(harness=h, backend=backend, metric=exact, writer_lm=None, settings=wp.WriterSettings(), gepa=gepa, gepa_kwargs={},
                           prune=prune, run_session=FakeSession())
    out, kept, report = phase.run(program, ("sum_fn",))
    assert (out, kept) == (program, ("sum_fn",))
    assert report["note"] == "the second pruning had no pass left to score the pool: step 4's program and implants are kept"
    assert [c[0] for c in calls] == ["gepa", "prune"]
    assert backend.implants == ("sum_fn",)
