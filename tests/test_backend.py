"""Fast ImplantBackend tests on a tiny random Qwen3 model. A stub machine stands in for a real micromachine: it fires
on the token after it reads 'x' and makes the host write 'z'."""

import numpy as np
import pytest
import torch
from dspy_wsp.backends.hf import HFBackend
from micromachines import SPECS, make_out_dirs

from dspy_implant import ImplantBackend, ImplantCall, ImplantEngine, ImplantWrite
from dspy_implant import implants as implants_mod

from tiny import make_tiny_model

KW = {"device": "cpu", "dtype": "float32", "temperature": 0.0, "max_tokens": 10, "cache_dir": False}


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def plain(tiny_dir):
    return HFBackend(str(tiny_dir), device="cpu", dtype="float32", temperature=0.0, max_tokens=10)


@pytest.fixture
def backend(tiny_dir):
    return ImplantBackend(str(tiny_dir), **KW)


class StubMachine(torch.nn.Module):
    """The parts of micromachines.Micromachine that ImplantSet uses. One output symbol, 'Z'."""

    def __init__(self, trigger_emb, direction, gain=1e4):
        super().__init__()
        self.name, self.gain = "stub", gain
        self.register_buffer("trigger", trigger_emb.float())
        self.register_buffer("out_dirs", direction[None].float())

    def symbols(self, emb):
        return (emb.float() == self.trigger).all(-1, keepdim=True).float()

    def prime_sym(self, sym):
        self.state = (sym[:, -1:].clone(),)  # Micromachine keeps a (B, ...) decode state; batched priming stacks it
        return sym

    def step(self, emb):
        e = self.symbols(emb)[:, None]
        return (e @ self.out_dirs) * self.gain, e[:, 0]


def add_stub(backend, monkeypatch, trigger="x"):
    """Register a stub machine named 'stub' that fires after `trigger` and writes 'z'."""
    monkeypatch.setitem(SPECS, "stub", {"out": ["Z"]})
    tok, model = backend.tokenizer, backend.model
    x, z = tok.convert_tokens_to_ids(trigger), tok.convert_tokens_to_ids("z")
    with torch.enable_grad():
        direction = make_out_dirs(model, [z])[0]
    machine = StubMachine(model.get_input_embeddings().weight[x].detach(), direction)
    backend._machines["stub"] = machine
    return machine


@pytest.fixture
def stub(backend, monkeypatch):
    return add_stub(backend, monkeypatch)


def words(call):
    return call.completion.split()


def test_no_implants_matches_hfbackend(backend, plain):
    for prompt in ("a b c", "x z x", "d e f g h"):
        a, b = plain.generate(prompt), backend.generate(prompt)
        assert (a.completion, a.output_tokens, a.finish_reason) == (b.completion, b.output_tokens, b.finish_reason)
        assert isinstance(b, ImplantCall)
        assert b.writes == ()
    # seeded sampling takes the same path too
    a = plain.generate("a b c", temperature=1.0, top_p=1.0, top_k=0, seed=7)
    b = backend.generate("a b c", temperature=1.0, top_p=1.0, top_k=0, seed=7)
    assert a.completion == b.completion


def test_stub_fires_after_its_trigger_and_records_the_write(backend, plain, stub):
    backend.set_implants(["stub"])
    assert backend.implants == ("stub",)
    call = backend.generate("a b x")
    toks = words(call)
    assert toks[0] == "z"
    assert call.writes[0] == ImplantWrite(offset=0, machine="stub", symbol="Z", token_id=backend.tokenizer.convert_tokens_to_ids("z"), token="z")
    # a write exactly where the previous token is the trigger, and nowhere else
    want = [k for k in range(len(toks)) if (k == 0 or toks[k - 1] == "x")]
    assert [w.offset for w in call.writes] == want
    assert all(toks[w.offset] == "z" for w in call.writes)
    # the plain model does something else here, so the write mattered
    assert words(plain.generate("a b x"))[0] != "z"


def test_decoding_feeds_every_generated_token_to_the_implant(backend, stub):
    """Prompt 'a x': the write forces 'z'. If the model ever writes 'x' itself, the next token must be written too,
    which only happens if decode steps (not just the prompt) reach the implant."""
    backend.set_implants(["stub"])
    machine = backend._machines["stub"]
    seen = []
    orig = machine.step
    machine.step = lambda emb: (seen.append(emb.clone()), orig(emb))[1]
    call = backend.generate("a x", max_tokens=6)
    # one step per generated token that is followed by another forward pass: all but the last
    assert len(seen) == call.output_tokens - 1
    emb = backend.model.get_input_embeddings().weight
    ids = backend.tokenizer(call.completion, add_special_tokens=False)["input_ids"]
    assert all(torch.equal(e[0], emb[t]) for e, t in zip(seen, ids, strict=False))


def test_silent_implant_leaves_teacher_forced_reads_bit_identical(backend, stub):
    quiet = ["a b c d e", "f g h i j k"]
    backend.set_implants([])
    base, _ = backend.teacher_forced([*quiet, "a x b"], token_logprobs=True, topk=4)
    backend.set_implants(["stub"])
    with_stub, _ = backend.teacher_forced([*quiet, "a x b"], token_logprobs=True, topk=4)
    for key in ("token_logprobs", "topk_ids", "topk_logprobs"):
        np.testing.assert_array_equal(base[key][:2], with_stub[key][:2])
    # in the text with the trigger, the token after 'x' is now 'z'-favoured: its log-prob of 'b' changes, the rest does not
    lp0, lp1 = base["token_logprobs"][2], with_stub["token_logprobs"][2]
    np.testing.assert_array_equal(lp0[:2], lp1[:2])
    assert lp0[2] != lp1[2]


def test_norm_call_outside_a_decoder_pass_sees_no_stale_write(backend, stub):
    """A write belongs to the decoder pass that computed it. A later direct call of the final norm (check_head makes one
    while building a machine for set_implants) must not pick up a leftover write from an earlier generate or read."""
    norm = backend.model.model.norm
    h = torch.randn(4, 1, backend.model.config.hidden_size)
    with torch.no_grad():
        clean = norm(h)
        backend.set_implants(["stub"])
        backend.generate("a x", max_tokens=1)  # the prompt pass fires: its write is for the first new token
        assert torch.equal(norm(h), clean)
        backend.teacher_forced(["a x b"])
        assert torch.equal(norm(h), clean)


def test_concurrent_calls_match_sequential_ones(backend, stub):
    """DSPy runs LM calls on several threads. The implants' decode state is shared, so calls must not interleave."""
    from concurrent.futures import ThreadPoolExecutor

    backend.set_implants(["stub"])
    prompts = ["a b x", "c d e", "x f g", "h x i", "j k l m", "a x x"] * 3
    sequential = [backend.generate(p) for p in prompts]
    with ThreadPoolExecutor(6) as pool:
        concurrent = list(pool.map(backend.generate, prompts))
    assert [(c.completion, c.writes) for c in concurrent] == [(c.completion, c.writes) for c in sequential]


def test_set_implants_builds_each_machine_once_and_detaches(backend, monkeypatch):
    monkeypatch.setitem(SPECS, "stub", {"out": ["Z"]})
    built = []

    def fake_build(model, tok, name, **kw):
        built.append(name)
        return StubMachine(torch.zeros(model.config.hidden_size), torch.zeros(model.config.hidden_size))

    monkeypatch.setattr("dspy_implant.backend.build_machine", fake_build)
    decoder = backend.model.model
    backend.set_implants(["stub"])
    assert len(decoder._forward_pre_hooks) == 1
    assert len(decoder.norm._forward_pre_hooks) == 1
    backend.set_implants([])
    assert backend.implants == ()
    assert not decoder._forward_pre_hooks
    assert not decoder.norm._forward_pre_hooks
    backend.set_implants(["stub"])
    assert built == ["stub"]
    assert backend.init_kwargs()["implants"] == ["stub"]


def test_set_implants_rejects_unknown_and_duplicate_names(backend):
    with pytest.raises(ValueError, match="unknown machine"):
        backend.set_implants(["no_such_machine"])
    with pytest.raises(ValueError, match="listed twice"):
        backend.set_implants(["calc_s3", "calc_s3"])
    assert backend.implants == ()


def test_host_is_frozen(backend):
    backend.set_weights({})
    with pytest.raises(ValueError, match="frozen"):
        backend.set_weights({"model.norm.weight": np.zeros(64, np.float32)})
    assert backend.editable_names() == []
    assert not any(p.requires_grad for p in backend.model.parameters())


def test_defaults(tiny_dir):
    b = ImplantBackend(str(tiny_dir), **KW)
    assert b.chat_template_kwargs == {"enable_thinking": False}
    assert b.zero_os is False
    assert b.implants == ()
    b = ImplantBackend(str(tiny_dir), chat_template_kwargs={"enable_thinking": True}, **KW)
    assert b.chat_template_kwargs == {"enable_thinking": True}


def test_lm_runs_on_the_backend_and_records_implant_calls(backend, monkeypatch):
    # the tiny tokenizer has no chat template: the prompt renders as 'user: a b\nassistant:', whose 'assistant:' is <unk>
    add_stub(backend, monkeypatch, trigger="<unk>")
    lm = backend.lm()
    assert isinstance(lm.engine, ImplantEngine)
    assert lm.engine.backend is backend
    backend.set_implants(["stub"])
    with backend.record_calls() as calls:
        out = lm("a b")
    assert len(calls) == 1
    assert isinstance(calls[0], ImplantCall)
    assert calls[0].prompt.endswith("assistant:")
    assert calls[0].writes[0].offset == 0
    assert calls[0].writes[0].token == "z"
    assert out[0].split()[0] == "z"


def test_veto_replaces_the_end_write_and_optionally_the_space():
    from micromachines import Micromachine

    outs, n_sym = SPECS["calc_s4"]["out"], len(SPECS["calc_s4"]["syms"])
    d = 8
    for zero_os in (False, True):
        m = Micromachine("calc_s4", torch.zeros(n_sym, d), torch.zeros(n_sym), torch.ones(len(outs), d), gain=10.0)
        v = torch.arange(d, dtype=torch.float32)
        implants_mod.apply_veto(m, v, zero_os=zero_os)
        assert torch.equal(m.out_dirs[outs.index("OE")], v / 10.0)
        assert torch.equal(m.out_dirs[outs.index("OS")], torch.zeros(d) if zero_os else torch.ones(d))
        assert torch.equal(m.out_dirs[outs.index("5")], torch.ones(d))


def test_out_dirs_are_cached_on_disk(backend, tmp_path, monkeypatch):
    ids = [3, 5]
    first = implants_mod.solve_out_dirs(backend.model, ids, host_key="k", cache_dir=tmp_path)
    assert len(list(tmp_path.glob("out_dirs-*.pt"))) == 1

    def boom(*a, **k):
        msg = "should have come from the cache"
        raise AssertionError(msg)

    monkeypatch.setattr("micromachines.make_out_dirs", boom)
    again = implants_mod.solve_out_dirs(backend.model, ids, host_key="k", cache_dir=tmp_path)
    assert torch.equal(first, again)
    with pytest.raises(AssertionError, match="cache"):
        implants_mod.solve_out_dirs(backend.model, ids, host_key="another host", cache_dir=tmp_path)


def test_recording_blocks_nest(backend):
    with backend.record_calls() as outer:
        with backend.record_calls() as empty:
            pass  # equal to the outer list while both are empty: must leave by identity
        with backend.record_calls() as inner:
            backend.generate("a b c")
        backend.generate("d e")
    assert len(inner) == 1
    assert len(outer) == 2
    assert empty == []
    assert outer[0] is inner[0]
    backend.generate("f")  # no block open: nothing recorded, no error


def test_the_host_defaults_to_float32(tiny_dir):
    """HFBackend's "auto" would load Qwen3-0.6B in bfloat16; implants were verified in fp32, so that is the default."""
    kw = {k: v for k, v in KW.items() if k != "dtype"}
    b = ImplantBackend(str(tiny_dir), **kw)
    assert next(b.model.parameters()).dtype == torch.float32
    assert b.init_kwargs()["dtype"] == "float32"
    b16 = ImplantBackend(str(tiny_dir), dtype="bfloat16", **kw)
    assert next(b16.model.parameters()).dtype == torch.bfloat16
