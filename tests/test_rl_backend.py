"""v0.3 additions to ImplantBackend for RL, on the tiny model: generated token ids on every call, batched sampling with
the implants attached (`sample`), and a trained host loaded on top of the base model (`host_adapter`)."""

import pytest
import torch

from dspy_implant import ImplantBackend
from dspy_implant.implants import host_fingerprint

from test_backend import KW, add_stub
from tiny import make_tiny_model

PROMPTS = ["a b x", "c d e f", "g h"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture
def backend(tiny_dir):
    return ImplantBackend(str(tiny_dir), **KW)


def test_only_rollouts_carry_their_token_ids(backend):
    # the harness logs every call with dataclasses.asdict: program calls keep their records small
    assert backend.generate("a b x").token_ids == ()
    assert all(c.token_ids == () for c in backend.generate_batch(PROMPTS))
    (call,), = backend.sample(["a b x"], n=1, temperature=1.0, seed=0, max_tokens=5)
    assert len(call.token_ids) == call.output_tokens
    assert backend.tokenizer.decode(list(call.token_ids), skip_special_tokens=True) == call.completion


def test_sample_returns_n_completions_per_prompt(backend):
    groups = backend.sample(PROMPTS, n=3, temperature=1.0, seed=0, max_tokens=6)
    assert [len(g) for g in groups] == [3, 3, 3]
    for prompt, group in zip(PROMPTS, groups, strict=True):
        for c in group:
            assert c.prompt == prompt
            assert 0 < len(c.token_ids) <= 6
            assert backend.tokenizer.decode(list(c.token_ids), skip_special_tokens=True) == c.completion


def test_sample_is_reproducible_with_a_seed(backend):
    def texts(seed):
        return [[c.completion for c in g] for g in backend.sample(PROMPTS, n=4, temperature=1.0, seed=seed, max_tokens=6, batch_rows=5)]

    assert texts(1) == texts(1)
    assert texts(1) != texts(2)


def test_sample_at_temperature_zero_is_greedy(backend):
    want = [c.completion for c in backend.generate_batch(PROMPTS, max_tokens=6)]
    groups = backend.sample(PROMPTS, n=2, temperature=0.0, max_tokens=6)
    assert [[c.completion for c in g] for g in groups] == [[w, w] for w in want]


def test_sample_drives_the_implants_and_records_their_writes(backend, monkeypatch):
    add_stub(backend, monkeypatch)
    backend.set_implants(["stub"])
    groups = backend.sample(["a b x", "c d"], n=4, temperature=1.0, seed=3, max_tokens=4, batch_rows=3)
    for c in groups[0]:  # the stub reads the prompt's last 'x' and writes into the first completion position
        assert (c.writes[0].offset, c.writes[0].machine, c.writes[0].token_id) == (0, "stub", c.token_ids[0])
    assert all(not c.writes or c.writes[0].offset > 0 for c in groups[1])  # no 'x' before the completion
    assert backend._implants._row_lens is None  # left-padded row starts do not outlive the batch (a later unpadded read is unaffected)
    # The tiny host's stub write wins the argmax by a small margin only (the final RMSNorm caps it), so it decides the
    # sampled token once the distribution is sharp. calc_s4 on Qwen3 forces its tokens at T=1 (docs/notes/rl-grpo-spike.md).
    z = backend.tokenizer.convert_tokens_to_ids("z")
    sharp = backend.sample(["a b x"], n=4, temperature=0.05, top_k=0, top_p=1.0, seed=3, max_tokens=2, batch_rows=3)
    assert all(c.token_ids[0] == z for c in sharp[0])


def test_sample_does_not_record_calls(backend):
    with backend.record_calls() as calls:
        backend.sample(["a b"], n=2, temperature=1.0, seed=0, max_tokens=3)
    assert calls == []


# --- host_adapter ---------------------------------------------------------------------
def lora_adapter(tiny_dir, path, seed=0):
    """A LoRA adapter for the tiny model with nonzero weights (peft initializes B to zero by default)."""
    pytest.importorskip("peft")  # the `rl` extra
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(str(tiny_dir), dtype=torch.float32)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False))
    peft_model.save_pretrained(path)
    return peft_model.merge_and_unload().eval()


def logits(model, text, tok):
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_host_adapter_loads_a_lora_adapter_on_the_base_host(tiny_dir, tmp_path, backend):
    merged = lora_adapter(tiny_dir, tmp_path / "adapter")
    trained = ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "adapter", **KW)
    tok = trained.tokenizer
    assert torch.equal(logits(trained.model, "a b x c", tok), logits(merged, "a b x c", tok))
    assert not torch.equal(logits(trained.model, "a b x c", tok), logits(backend.model, "a b x c", tok))
    assert trained.init_kwargs()["host_adapter"] == str(tmp_path / "adapter")
    assert not any(p.requires_grad for p in trained.model.parameters())
    # LoRA on attention/MLP projections leaves the final norm and LM head alone: cached write directions stay valid
    assert host_fingerprint(trained.model) == host_fingerprint(backend.model)


def test_host_adapter_loads_saved_host_tensors(tiny_dir, tmp_path, backend):
    from safetensors.torch import save_file

    name = "model.layers.0.mlp.down_proj.weight"
    new = backend.model.get_parameter(name).detach().clone() * 2
    (tmp_path / "host").mkdir()
    save_file({name: new}, tmp_path / "host" / "host_weights.safetensors")
    trained = ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "host", **KW)
    assert torch.equal(trained.model.get_parameter(name), new)
    assert not torch.equal(logits(trained.model, "a b", trained.tokenizer), logits(backend.model, "a b", backend.tokenizer))


@pytest.mark.parametrize("folder", ["empty", "missing"])
def test_host_adapter_fails_loudly_without_a_trained_host(tiny_dir, tmp_path, folder):
    if folder == "empty":
        (tmp_path / folder).mkdir()
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        ImplantBackend(str(tiny_dir), host_adapter=tmp_path / folder, **KW)


def test_no_host_adapter_by_default(backend):
    assert backend.init_kwargs().get("host_adapter") is None
    assert backend.host_key == backend.cache_key  # the v0.1 key: existing caches and saved programs still match


def test_a_trained_host_has_its_own_host_key_but_shares_the_caches(tiny_dir, tmp_path, backend):
    lora_adapter(tiny_dir, tmp_path / "a", seed=0)
    lora_adapter(tiny_dir, tmp_path / "b", seed=1)
    a = ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "a", **KW)
    b = ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "b", **KW)
    assert len({backend.host_key, a.host_key, b.host_key}) == 3  # "these weights": v0.2's restore and saved verdicts rely on it
    assert a.cache_key == b.cache_key == backend.cache_key  # write directions and veto: the final norm and LM head are the base's
    assert a.host_key == ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "a", **KW).host_key


def test_a_trained_host_keeps_the_veto_it_was_trained_with(tiny_dir, tmp_path, monkeypatch):
    from dspy_implant.rl.host import HOST_VETO

    lora_adapter(tiny_dir, tmp_path / "a")
    v = torch.randn(64)
    torch.save({"v": v, "source": "base"}, tmp_path / "a" / HOST_VETO)

    def no_fit(*args, **kwargs):
        msg = "a trained host must not fit a new veto"
        raise AssertionError(msg)

    monkeypatch.setattr("dspy_implant.veto.load_or_solve_veto", no_fit)
    trained = ImplantBackend(str(tiny_dir), host_adapter=tmp_path / "a", **{**KW, "veto": "auto"})
    assert torch.equal(trained._veto, v)
    assert trained.init_kwargs()["veto"] == "auto"  # a saved program still says "auto": the folder supplies the veto
