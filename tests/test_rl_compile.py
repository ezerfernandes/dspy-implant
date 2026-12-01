"""ImplantOptimizer.compile with freeze_host=False on the tiny model: the RL phase between pruning and the final check,
its arms, the kept host, and saving and reloading the compiled program with it.

A stub machine stands in for a real one and `build_machine` is patched so a reloaded backend rebuilds it the same way
(as in test_saving). Pruning is patched to keep the stub: these tests are about the RL wiring, not about whether the
tiny random host writes the stub's trigger."""

import json

import dspy
import pytest
import torch
from dspy_wsp.backends.base import LOADED_BACKENDS
from micromachines import SPECS, make_out_dirs

from dspy_implant import ImplantBackend, ImplantOptimizer, load_compiled
from dspy_implant.rl.phase import RLPhase

from fakes import fake_writer
from test_backend import KW, StubMachine
from tiny import make_tiny_model

pytest.importorskip("peft")  # LoRA, the default host training mode, is in the `rl` extra
RL_KWARGS ={"prompts_per_step": 2, "group_size": 2, "max_tokens": 4, "lora_rank": 2, "lr": 1e-2}


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(autouse=True)
def stub_machine(monkeypatch):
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


def has_z(example, pred):
    return float("z" in str(getattr(pred, "answer", "")))


def examples(n, start=0):
    return [dspy.Example(question=f"item {i} a b x", answer="z").with_inputs("question") for i in range(start, start + n)]


def compile_rl(tiny_dir, tmp_path, monkeypatch, *, keep=("stub",), max_passes=12, **kw):
    monkeypatch.setattr(ImplantOptimizer, "_prune", lambda self, optimized, h: (tuple(keep), {"patched": True}))
    backend = ImplantBackend(str(tiny_dir), **{**KW, "max_tokens": 4, "batch_size": 2})
    writer, _ = fake_writer("Write x.")
    opt = ImplantOptimizer(has_z, writer_lm=writer, student_model=backend, machines=["stub"], max_passes=max_passes, holdout=2,
                           run_dir=tmp_path / "run", gepa_kwargs={"max_metric_calls": 4, "reflection_minibatch_size": 2},
                           freeze_host=False, rl_steps=2, rl_kwargs=RL_KWARGS, **kw)
    compiled = opt.compile(dspy.ChainOfThought("question -> answer"), trainset=examples(6), valset=examples(3, start=100))
    return compiled, backend


def test_compile_trains_rl_and_rl_alone_and_keeps_the_rl_host(tiny_dir, tmp_path, monkeypatch):
    compiled, backend = compile_rl(tiny_dir, tmp_path, monkeypatch)
    rep = compiled.implant_report
    rl = rep["rl"]
    assert set(rl["runs"]) == {"rl", "rl_alone"}
    assert rl["runs"]["rl"]["implants"] == ["stub"]
    assert rl["runs"]["rl_alone"]["implants"] == []
    for name in ("rl", "rl_alone"):
        lines = (tmp_path / "run" / "rl" / f"{name}.jsonl").read_text().splitlines()
        assert [json.loads(line)["step"] for line in lines] == [1, 2]
    assert rl["config"]["steps"] == 2
    assert rl["config"]["mode"] == "lora"
    assert rl["kept"] == "rl"
    assert (tmp_path / "run" / "rl" / "host" / "rl" / "adapter_config.json").exists()
    assert rl["host_adapter"] == str(tmp_path / "run" / "rl" / "host" / "rl")
    assert backend.host_adapter == rl["host_adapter"] == rep["manifest"]["host_adapter"]
    assert not any("lora" in n for n, _ in backend.model.named_parameters())  # merged into the host
    assert json.loads((tmp_path / "run" / "rl" / "summary.json").read_text())["kept"] == "rl"
    assert not hasattr(backend, "rl_host")  # the host versions are gone once a host is kept
    # final check: every arm on its own host, and the paired comparison against RL alone
    fc = rep["final_check"]
    assert list(fc["arms"]) == ["rl_alone", "frozen_host", "rl_implants_off", "prompt_only", "implants_only"]
    vs = rl["vs_rl_alone"]
    assert set(vs) >= {"gain", "se", "ci95"}
    assert compiled.implants == ("stub",)


def test_the_arms_run_on_their_host_versions(tiny_dir, tmp_path, monkeypatch):
    seen = []
    use = RLPhase.final_check_programs

    def spy(self, original, optional_arms):
        out = use(self, original, optional_arms)
        seen.append((out[0][0].host_version, out[1][0].host_version, {k: (v[0].host_version, v[1]) for k, v in out[2].items()}))
        return out

    monkeypatch.setattr(RLPhase, "final_check_programs", spy)
    compile_rl(tiny_dir, tmp_path, monkeypatch)
    (original, compiled, arms), = seen
    assert (original, compiled) == (None, "rl")
    assert arms == {"rl_alone": ("rl_alone", ()), "frozen_host": (None, ("stub",)), "rl_implants_off": ("rl", ()),
                    "prompt_only": (None, ()), "implants_only": (None, ("stub",))}


def test_the_compiled_program_saves_and_reloads_with_its_trained_host(tiny_dir, tmp_path, monkeypatch):
    compiled, backend = compile_rl(tiny_dir, tmp_path, monkeypatch)
    compiled.save(tmp_path / "program.json")
    state = json.loads((tmp_path / "program.json").read_text())
    assert state["predict"]["lm"]["engine"]["state"]["backend"]["host_adapter"] == backend.host_adapter
    ids = backend.tokenizer("a b x c", add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        want = backend.model(input_ids=ids).logits
    LOADED_BACKENDS.clear()
    loaded = load_compiled(tmp_path / "program.json", dspy.ChainOfThought("question -> answer"))
    assert loaded._backend is not backend
    assert loaded._backend.host_adapter == backend.host_adapter
    assert loaded.implants == ("stub",)
    with torch.no_grad():
        assert torch.allclose(loaded._backend.model(input_ids=ids).logits, want, atol=1e-5)
    assert loaded._backend.generate("a b x c").completion == backend.generate("a b x c").completion
    assert loaded._backend.host_key == backend.host_key == compiled.implant_report["rl"]["host_key"]


def test_a_saved_program_whose_trained_host_is_gone_fails_loudly(tiny_dir, tmp_path, monkeypatch):
    import shutil

    compiled, backend = compile_rl(tiny_dir, tmp_path, monkeypatch)
    compiled.save(tmp_path / "program.json")
    shutil.rmtree(backend.host_adapter)
    LOADED_BACKENDS.clear()
    with pytest.raises(ValueError, match="holds no trained host"):  # never a silent fall-back to the base host
        load_compiled(tmp_path / "program.json", dspy.ChainOfThought("question -> answer"))


def test_the_report_names_the_trained_host(tiny_dir, tmp_path, monkeypatch):
    base_key = ImplantBackend(str(tiny_dir), **KW).host_key
    compiled, backend = compile_rl(tiny_dir, tmp_path, monkeypatch)
    rl = compiled.implant_report["rl"]
    assert rl["host_key"] == backend.host_key != base_key
    assert rl["veto"] is None  # the stub has no veto (calc_s4's is measured on the base and RL hosts)


def test_no_kept_implant_trains_one_host_and_says_so(tiny_dir, tmp_path, monkeypatch):
    compiled, _ = compile_rl(tiny_dir, tmp_path, monkeypatch, keep=())
    rl = compiled.implant_report["rl"]
    assert set(rl["runs"]) == {"rl"}
    assert rl["vs_rl_alone"] is None
    assert any("RL alone" in n for n in rl["notes"])
    assert "rl_alone" not in compiled.implant_report["final_check"]["arms"]


def test_rl_alone_needs_a_pass_left(tiny_dir, tmp_path, monkeypatch):
    compiled, _ = compile_rl(tiny_dir, tmp_path, monkeypatch, max_passes=1)  # the baseline (pruning is patched): no pass left for arms
    rl = compiled.implant_report["rl"]
    assert rl["vs_rl_alone"] is None
    assert any("max_passes" in n for n in rl["notes"])


def test_a_fallback_keeps_the_base_host(tiny_dir, tmp_path, monkeypatch):
    from dspy_implant.harness import Harness

    final_check = Harness.final_check

    def worse(self, *args, **kwargs):
        check = final_check(self, *args, **kwargs)
        return {**check, "fallback": True, "chosen": "original"}

    monkeypatch.setattr(Harness, "final_check", worse)
    compiled, backend = compile_rl(tiny_dir, tmp_path, monkeypatch)
    rl = compiled.implant_report["rl"]
    assert rl["kept"] is None
    assert rl["host_adapter"] is None
    assert backend.host_adapter is None
    assert backend.init_kwargs()["host_adapter"] is None
    assert compiled.implants == ()
