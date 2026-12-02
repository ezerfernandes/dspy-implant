"""The v0.3 RL core on the tiny model: config, Dr.GRPO advantages, completion log-probs with implants attached, host
versions (LoRA, decoder-only, full) and their saving, the program replay, and the training loop."""

import json

import dspy
import pytest
import torch

from dspy_implant import ImplantBackend
from dspy_implant.implants import host_fingerprint
from dspy_implant.rl.grpo import SEED_STRIDE, RLConfig, completion_logprobs, group_advantages, rollout_seed, train_version
from dspy_implant.rl.host import HostVersions
from dspy_implant.rl.program import ProgramReplay

from test_backend import KW, add_stub
from tiny import make_tiny_model

pytest.importorskip("peft")  # LoRA, the default host training mode, is in the `rl` extra


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture
def backend(tiny_dir):
    return ImplantBackend(str(tiny_dir), **{**KW, "batch_size": 4})


def ids(backend, text):
    return backend.tokenizer(text, add_special_tokens=False)["input_ids"]


def logits(backend, text):
    with torch.no_grad():
        return backend.model(input_ids=torch.tensor([ids(backend, text)])).logits


# --- config and advantages ------------------------------------------------------------
def test_config_defaults_follow_the_reference_recipe():
    c = RLConfig.from_kwargs(10)
    assert (c.steps, c.group_size, c.temperature, c.mode, c.learning_rate) == (10, 8, 1.0, "lora", 1e-5)
    assert RLConfig.from_kwargs(3, {"mode": "full"}).learning_rate == 1e-6
    assert RLConfig.from_kwargs(3, {"lr": 3e-5}).learning_rate == 3e-5
    d = RLConfig.from_kwargs(3, {"lora_targets": ["q_proj"]}).to_dict()
    assert d["lora_targets"] == ["q_proj"]
    assert d["learning_rate"] == 1e-5


@pytest.mark.parametrize(("steps", "kwargs", "match"), [
    (5, {"rollouts": 3}, "unknown rl_kwargs"),
    (5, {"steps": 3}, "unknown rl_kwargs"),
    (0, {}, "steps=0"),
    (5, {"group_size": 1}, "group_size=1"),
    (5, {"temperature": 0.0}, "temperature"),
    (5, {"mode": "qlora"}, "unknown RL mode"),
])
def test_config_rejects_bad_settings(steps, kwargs, match):
    with pytest.raises(ValueError, match=match):
        RLConfig.from_kwargs(steps, kwargs)


def test_rollout_seeds_of_different_updates_never_overlap():
    batches = 64  # e.g. 64 prompts x G 16 at rollout_batch 16; ImplantBackend.sample seeds batch k with seed + k
    assert batches < SEED_STRIDE
    used = [{rollout_seed(seed, step) + k for k in range(batches)} for seed in (0, 1) for step in range(1, 50)]
    assert len(set().union(*used)) == sum(map(len, used))


def test_group_advantages_are_dr_grpo():
    assert group_advantages([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]) == [
        [0.5, -0.5, 0.5, -0.5], None, None, [0.75, -0.25, -0.25, -0.25]]


# --- log-probs ------------------------------------------------------------------------
def test_completion_logprobs_match_the_model_and_ignore_padding(backend):
    rows = [(ids(backend, "a b c"), ids(backend, "d e")), (ids(backend, "f"), ids(backend, "g h i j"))]
    got = completion_logprobs(backend.model, rows, temperature=1.0, pad_id=backend.tokenizer.pad_token_id)
    for (p, c), lp in zip(rows, got, strict=True):
        full = torch.log_softmax(logits(backend, backend.tokenizer.decode(p + c)).float()[0], -1)
        want = torch.stack([full[len(p) - 1 + t, tok] for t, tok in enumerate(c)])
        assert torch.allclose(lp.detach(), want, atol=1e-5)
    half = completion_logprobs(backend.model, rows[:1], temperature=2.0, pad_id=0)[0]
    assert not torch.allclose(half.detach(), got[0].detach())  # the temperature divides the logits


def test_completion_logprobs_see_the_implants(backend, monkeypatch):
    add_stub(backend, monkeypatch)
    z = backend.tokenizer.convert_tokens_to_ids("z")
    row = [(ids(backend, "a b x"), [z])]
    off = completion_logprobs(backend.model, row, temperature=1.0, pad_id=0)[0]
    backend.set_implants(["stub"])
    on = completion_logprobs(backend.model, row, temperature=1.0, pad_id=0)[0]
    assert on.item() > off.item()  # the stub's write after 'x' pushes 'z' up in the loss forward too


# --- host versions --------------------------------------------------------------------
def nudge(params):
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 0.5)


def test_lora_versions_switch_in_place_and_keep_one(backend, tiny_dir, tmp_path):
    base = logits(backend, "a b c")
    host = HostVersions(backend, mode="lora", lora_rank=4)
    nudge(host.add("rl"))
    host.freeze("rl")
    rl = logits(backend, "a b c")
    nudge(host.add("alone"))
    host.freeze("alone")
    alone = logits(backend, "a b c")
    assert not torch.equal(rl, base)
    assert not torch.equal(alone, rl)
    host.use(None)
    assert torch.equal(logits(backend, "a b c"), base)
    host.use("rl")
    assert torch.equal(logits(backend, "a b c"), rl)
    assert not any(p.requires_grad for p in backend.model.parameters())
    base_key, base_cache = backend.host_key, backend.cache_key
    backend._veto = torch.randn(64)  # the veto this host was trained with
    folder = host.keep("rl", tmp_path / "host")
    assert torch.allclose(logits(backend, "a b c"), rl, atol=1e-5)  # merged into the base weights
    assert backend.init_kwargs()["host_adapter"] == folder == backend.host_adapter
    assert not any("lora" in n for n, _ in backend.model.named_parameters())
    assert backend.host_key != base_key  # the backend now names the trained host
    assert backend.cache_key == base_cache
    reloaded = ImplantBackend(str(tiny_dir), host_adapter=folder, **{**KW, "veto": "auto"})
    assert torch.allclose(logits(reloaded, "a b c"), rl, atol=1e-5)
    assert reloaded.host_key == backend.host_key
    assert torch.equal(reloaded._veto, backend._veto)  # saved next to the adapter, not fitted again


def test_lora_rl_starts_from_the_base_host(backend, tiny_dir, tmp_path):
    host = HostVersions(backend, mode="lora", lora_rank=4)
    nudge(host.add("rl"))
    host.freeze("rl")
    folder = host.keep("rl", tmp_path / "host")
    trained = ImplantBackend(str(tiny_dir), host_adapter=folder, **KW)
    with pytest.raises(ValueError, match="starts from the base model"):  # a second adapter would reload without the first
        HostVersions(trained, mode="lora")
    assert HostVersions(trained, mode="decoder").mode == "decoder"  # whole tensors stack fine


def test_lora_may_not_touch_what_the_implants_read_or_write(backend):
    for target in (["q_proj", "lm_head"], ["embed_tokens"], ["model.norm"]):
        with pytest.raises(ValueError, match="attention and MLP projections only"):
            HostVersions(backend, mode="lora", lora_targets=target)


def test_keeping_the_base_host_drops_every_version(backend):
    base = logits(backend, "a b c")
    host = HostVersions(backend, mode="lora", lora_rank=4)
    nudge(host.add("rl"))
    host.freeze("rl")
    assert host.keep(None) is None
    assert torch.equal(logits(backend, "a b c"), base)
    assert backend.init_kwargs()["host_adapter"] is None


@pytest.mark.parametrize("mode", ["decoder", "full"])
def test_tensor_versions_switch_save_and_reload(backend, tiny_dir, tmp_path, monkeypatch, mode):
    from micromachines import SPECS

    base, fp, base_cache = logits(backend, "a b c"), host_fingerprint(backend.model), backend.cache_key
    host = HostVersions(backend, mode=mode)
    params = host.add("rl")
    assert params
    assert all(p.requires_grad for p in params)
    nudge(params)
    host.freeze("rl")
    rl = logits(backend, "a b c")
    host.use(None)
    assert torch.equal(logits(backend, "a b c"), base)
    host.use("rl")
    assert torch.equal(logits(backend, "a b c"), rl)
    assert (host_fingerprint(backend.model) == fp) == (mode == "decoder")  # only a full fine-tune moves norm and head
    folder = host.keep("rl", tmp_path / "host")
    assert backend.cache_key == base_cache  # machines built after keep use the write directions training used
    built = []
    monkeypatch.setitem(SPECS, "stub", {"out": ["Z"]})
    monkeypatch.setattr("dspy_implant.backend.build_machine", lambda model, tok, name, **kw: built.append(kw["host_key"]) or object())
    monkeypatch.setattr("dspy_implant.backend.ImplantSet", lambda model, nets, gate=None: None)
    reloaded = ImplantBackend(str(tiny_dir), host_adapter=folder, implants=["stub"], **KW)
    assert torch.equal(logits(reloaded, "a b c"), rl)
    assert reloaded.cache_key == base_cache
    assert built == [base_cache]  # even after a full fine-tune: the program rebuilt is the one that was evaluated


def test_a_version_name_is_used_once(backend):
    host = HostVersions(backend, mode="lora", lora_rank=4)
    host.add("rl")
    with pytest.raises(ValueError, match="exists already"):
        host.add("rl")
    with pytest.raises(ValueError, match="no host version"):
        host.use("other")


# --- program replay -------------------------------------------------------------------
def exact(example, pred, trace=None):
    return float(str(pred.answer).strip() == example.answer)


def test_replay_renders_the_program_prompt_and_scores_parsed_completions(backend):
    program = dspy.ChainOfThought("question -> answer")
    from dspy_wsp.forward import copy_program

    bound = copy_program(program, backend.lm())  # predictors bound to the real LM, as in compile
    replay = ProgramReplay(bound, backend, exact, dspy.ChatAdapter())
    ex = dspy.Example(question="what is a?", answer="b").with_inputs("question")
    prompt = replay.prompt(ex)
    assert "what is a?" in prompt
    assert "[[ ## answer ## ]]" in prompt
    good = "[[ ## plan ## ]]\nthink\n\n[[ ## answer ## ]]\nb\n\n[[ ## completed ## ]]"
    assert replay.score(ex, good) == 1.0
    assert replay.score(ex, good.replace("\nb\n", "\nc\n")) == 0.0
    assert replay.score(ex, "no fields at all") == 0.0
    with backend.record_calls() as calls:
        replay.score(ex, good)
    assert calls == []  # nothing ran on the real host


def test_replay_refuses_multi_predictor_programs(backend):
    class Two(dspy.Module):
        def __init__(self):
            super().__init__()
            self.a = dspy.Predict("question -> draft")
            self.b = dspy.Predict("draft -> answer")

    with pytest.raises(NotImplementedError, match="single-predictor"):
        ProgramReplay(Two(), backend, exact, dspy.ChatAdapter())


# --- training ---------------------------------------------------------------------------
class ZReplay:
    """Prompt = the question; reward = the share of 'z' words in the completion (graded, so groups have spread)."""

    def prompt(self, example):
        return example.question

    def score(self, example, completion):
        words = completion.split()
        return sum(w == "z" for w in words) / len(words) if words else 0.0


def train(backend, monkeypatch, tmp_path, *, implants, steps=3, **kw):
    add_stub(backend, monkeypatch)
    examples = [dspy.Example(question=q).with_inputs("question") for q in ("a b x", "c x", "d e f x", "g x")]
    config = RLConfig.from_kwargs(steps, {"prompts_per_step": 2, "group_size": 4, "max_tokens": 3, "lr": 1e-2, "lora_rank": 4,
                                          "micro_batch": 3, **kw})
    host = HostVersions(backend, mode=config.mode, lora_rank=config.lora_rank)
    summary = train_version(backend=backend, replay=ZReplay(), examples=examples, implants=implants, config=config, host=host, name="rl",
                            log_path=tmp_path / "steps.jsonl")
    return summary, host


def test_train_version_updates_the_version_and_logs_each_step(backend, monkeypatch, tmp_path):
    base = logits(backend, "a b x")
    summary, host = train(backend, monkeypatch, tmp_path, implants=["stub"])
    assert summary["steps"] == 3
    assert len(summary["history"]) == 3
    lines = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert lines == summary["history"]
    rec = lines[0]
    assert set(rec) >= {"reward", "groups_without_spread", "rows_trained", "loss", "grad_norm", "fired_share", "writes_per_completion",
                        "completion_tokens", "truncated", "rollout_s", "train_s"}
    assert rec["fired_share"] == 1.0  # every prompt ends in 'x', so the stub writes into every completion
    assert any(r["rows_trained"] for r in lines)
    assert backend.implants == ("stub",)
    backend.set_implants([])  # compare hosts, not the stub's write
    host.use("rl")
    assert not torch.equal(logits(backend, "a b x"), base)
    host.use(None)
    assert torch.equal(logits(backend, "a b x"), base)
    assert not any(p.requires_grad for p in backend.model.parameters())


def test_train_version_without_implants_is_rl_alone(backend, monkeypatch, tmp_path):
    summary, _ = train(backend, monkeypatch, tmp_path, implants=[], steps=1)
    assert summary["implants"] == []
    assert summary["history"][0]["fired_share"] == 0.0
    assert backend.implants == ()


def test_train_version_is_reproducible(tiny_dir, monkeypatch, tmp_path):
    runs = []
    for k in range(2):
        b = ImplantBackend(str(tiny_dir), **{**KW, "batch_size": 4})
        summary, _ = train(b, monkeypatch, tmp_path / str(k), implants=["stub"], steps=2)
        runs.append([(r["reward"], round(r["loss"], 6)) for r in summary["history"]])
    assert runs[0] == runs[1]


def test_train_version_trains_decoder_tensors(backend, monkeypatch, tmp_path):
    base = logits(backend, "a b x")
    summary, host = train(backend, monkeypatch, tmp_path, implants=["stub"], steps=2, mode="decoder", lr=1e-2, gradient_checkpointing=False)
    assert any(r["rows_trained"] for r in summary["history"])
    backend.set_implants([])
    host.use("rl")
    assert not torch.equal(logits(backend, "a b x"), base)
