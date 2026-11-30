"""Saving and reloading compiled programs, on the tiny model (no download). A stub machine stands in for a real one;
`build_machine` is patched so a reloaded backend rebuilds it the same way."""

import json

import dspy
import pytest
import torch
from dspy_wsp.backends.base import LOADED_BACKENDS
from micromachines import SPECS, make_out_dirs

from dspy_implant import ImplantBackend, ImplantProgram, load_compiled

from test_backend import KW, StubMachine
from tiny import make_tiny_model

INSTRUCTIONS = "Write x, then copy what the machine writes."


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(autouse=True)
def stub_machine(monkeypatch):
    """A 'stub' machine (fires after 'x', writes 'z') that any backend, including a reloaded one, builds the same way."""
    monkeypatch.setitem(SPECS, "stub", {"out": ["Z"]})

    def build(model, tok, name, **kw):
        x, z = tok.convert_tokens_to_ids("x"), tok.convert_tokens_to_ids("z")
        with torch.enable_grad():
            direction = make_out_dirs(model, [z])[0]
        return StubMachine(model.get_input_embeddings().weight[x].detach(), direction)

    monkeypatch.setattr("dspy_implant.backend.build_machine", build)
    LOADED_BACKENDS.clear()
    yield
    LOADED_BACKENDS.clear()


def compiled_program(tiny_dir, **kw):
    backend = ImplantBackend(str(tiny_dir), implants=["stub"], **{**KW, **kw})
    program = dspy.ChainOfThought("question -> answer")
    program.predict.signature = program.predict.signature.with_instructions(INSTRUCTIONS)
    from dspy_wsp.forward import copy_program

    return ImplantProgram(copy_program(program, backend.lm()), backend, implants=["stub"]), backend


def test_save_records_what_a_reload_needs(tiny_dir, tmp_path):
    compiled, backend = compiled_program(tiny_dir)
    backend.set_implants([])  # the program's own implants are saved, not whatever the backend has attached now
    compiled.save(tmp_path / "program.json")
    state = json.loads((tmp_path / "program.json").read_text())
    assert state["implant"]["implants"] == ["stub"]
    assert state["implant"]["adapter"] == "ChatAdapter"
    assert state["implant"]["host"] == str(tiny_dir)
    assert state["implant"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert state["implant"]["veto"] == "auto"
    assert state["predict"]["signature"]["instructions"] == INSTRUCTIONS
    saved = state["predict"]["lm"]["engine"]
    assert saved["class"] == "dspy_implant.backend:ImplantEngine"
    assert saved["state"]["backend"]["implants"] == ["stub"]
    assert saved["state"]["backend"]["model"] == str(tiny_dir)
    assert saved["state"]["backend"]["dtype"] == "float32"
    assert "dependency_versions" in state["metadata"]


def test_load_compiled_rebuilds_the_backend_and_its_implants(tiny_dir, tmp_path):
    compiled, backend = compiled_program(tiny_dir)
    compiled.save(tmp_path / "program.json")
    want = backend.generate("a b x")
    LOADED_BACKENDS.clear()
    loaded = load_compiled(tmp_path / "program.json", dspy.ChainOfThought("question -> answer"))
    assert isinstance(loaded, ImplantProgram)
    assert loaded._backend is not backend
    assert loaded._backend.implants == ("stub",)
    assert loaded.implants == ("stub",)
    assert isinstance(loaded._adapter, dspy.ChatAdapter)
    assert loaded.program.predict.signature.instructions == INSTRUCTIONS
    got = loaded._backend.generate("a b x")
    assert (got.completion, got.writes) == (want.completion, want.writes)
    assert got.fired


def test_a_plain_program_load_rebuilds_the_backend(tiny_dir, tmp_path):
    compiled, _ = compiled_program(tiny_dir)
    compiled.save(tmp_path / "program.json")
    LOADED_BACKENDS.clear()
    program = dspy.ChainOfThought("question -> answer")
    program.load(tmp_path / "program.json", allow_unsafe_lm_state=True)
    backend = program.predict.lm.engine.backend
    assert isinstance(backend, ImplantBackend)
    assert backend.implants == ("stub",)
    assert program.predict.signature.instructions == INSTRUCTIONS


def test_backend_overrides_apply_before_the_build(tiny_dir, tmp_path):
    compiled, _ = compiled_program(tiny_dir)
    compiled.save(tmp_path / "program.json")
    LOADED_BACKENDS.clear()
    loaded = load_compiled(tmp_path / "program.json", dspy.ChainOfThought("question -> answer"), max_tokens=3, batch_size=4)
    assert loaded._backend.max_tokens == 3
    assert loaded._backend.batch_size == 4


def test_loading_needs_allow_unsafe_lm_state(tiny_dir, tmp_path):
    compiled, _ = compiled_program(tiny_dir)
    compiled.save(tmp_path / "program.json")
    with pytest.raises(ValueError, match="allow_unsafe_lm_state=True"):
        load_compiled(tmp_path / "program.json", dspy.ChainOfThought("question -> answer"), allow_unsafe_lm_state=False)


def test_a_tensor_veto_cannot_be_saved(tiny_dir, tmp_path):
    compiled, _ = compiled_program(tiny_dir, veto=torch.ones(64))
    with pytest.raises(Exception, match="tensor"):
        compiled.save(tmp_path / "program.json")


def test_implant_program_load_rebinds_the_backend_and_restores_its_settings(tiny_dir, tmp_path):
    compiled, backend = compiled_program(tiny_dir)
    compiled.implant_manifest = {"machines": ["stub"]}
    compiled._adapter = dspy.JSONAdapter()
    compiled.save(tmp_path / "program.json")
    LOADED_BACKENDS.clear()
    fresh = ImplantProgram(dspy.ChainOfThought("question -> answer"), None)
    fresh.load(tmp_path / "program.json", allow_unsafe_lm_state=True)
    assert isinstance(fresh._backend, ImplantBackend)
    assert fresh._backend is not backend
    assert fresh._backend.implants == ("stub",)
    assert fresh.implants == ("stub",)
    assert isinstance(fresh._adapter, dspy.JSONAdapter)
    assert fresh.implant_manifest == {"machines": ["stub"]}
    assert fresh.program.predict.signature.instructions == INSTRUCTIONS


def test_the_cached_veto_path_is_recorded(tiny_dir, tmp_path):
    from dspy_implant.veto import veto_path

    compiled, backend = compiled_program(tiny_dir, cache_dir=tmp_path / "cache")
    compiled.save(tmp_path / "a.json")
    assert json.loads((tmp_path / "a.json").read_text())["implant"]["veto_cache"] is None  # nothing solved yet
    path = veto_path(tmp_path / "cache", backend.host_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"v": torch.zeros(64)}, path)
    compiled.save(tmp_path / "b.json")
    assert json.loads((tmp_path / "b.json").read_text())["implant"]["veto_cache"] == str(path)


def test_unknown_adapters_are_refused(tiny_dir, tmp_path):
    from dspy_implant.optimizer import adapter_from_name

    assert isinstance(adapter_from_name("XMLAdapter"), dspy.XMLAdapter)
    with pytest.raises(ValueError, match="unknown adapter 'configure'"):
        adapter_from_name("configure")
    compiled, _ = compiled_program(tiny_dir)
    compiled.save(tmp_path / "program.json")
    state = json.loads((tmp_path / "program.json").read_text())
    state["implant"]["adapter"] = "configure"
    (tmp_path / "evil.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="unknown adapter"):
        load_compiled(tmp_path / "evil.json", dspy.ChainOfThought("question -> answer"))


def test_load_compiled_needs_an_implant_program(tmp_path):
    program = dspy.Predict("question -> answer")
    program.lm = dspy.LM("openai/not-called")  # a plain LM: nothing to rebuild implants on (no request is made)
    program.save(tmp_path / "plain.json")
    with pytest.raises(ValueError, match="does not hold an ImplantBackend LM"):
        load_compiled(tmp_path / "plain.json", dspy.Predict("question -> answer"))
