"""Contracts of dspy_implant.implants on a tiny real host: linking a micromachines spec (reader and write directions),
the write-must-win check, the write-direction cache, and the preconditions of the decode hooks.

The host is a tiny random Qwen3 whose word-level vocabulary holds every token of the `boolnat` spec, so a real
micromachines spec links to it end to end (WordLevel merges the spec's spaced and unspaced variants of a word into one
token; the reader stays exact on the vocabulary, which is what these tests check).
"""

import pytest
import torch
from micromachines import SPECS, symbol_token_ids

from dspy_implant import implants as implants_mod
from dspy_implant.backend import ImplantBackend
from dspy_implant.implants import ImplantSet, build_machine, check_head, default_cache_dir

from test_backend import KW
from tiny import WORDS, make_tiny_model

NAME = "boolnat"


def spec_words(name: str) -> list[str]:
    words = set()
    for text in SPECS[name]["text"].values():
        for alt in text if isinstance(text, (list, tuple)) else [text]:
            words.add(alt.strip())
    return sorted(words) + [w for w in WORDS if w not in words]


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    return ImplantBackend(str(make_tiny_model(tmp_path_factory.mktemp("tinybool"), words=spec_words(NAME))), **KW)


@pytest.fixture(scope="module")
def net(host):
    return build_machine(host.model, host.tokenizer, NAME, host_key="tiny", cache_dir=None)


def out_token_ids(host) -> list[int]:
    """The token each output symbol writes (the first, for a symbol with several)."""
    ids = symbol_token_ids(host.tokenizer, NAME)
    return [ids[t][0] if isinstance(ids[t], list) else ids[t] for t in SPECS[NAME]["out"]]


def test_the_reader_flags_exactly_each_symbols_tokens(host, net):
    """Postcondition of linking: on every vocabulary row the reader's flags are exactly 0/1, and symbol s is on for
    precisely the tokens that stand for s."""
    emb = host.model.get_input_embeddings().weight.detach()
    flags = net.symbols(emb)
    assert set(flags.unique().tolist()) <= {0.0, 1.0}
    ids = symbol_token_ids(host.tokenizer, NAME)
    for i, sym in enumerate(SPECS[NAME]["syms"]):
        want = set(ids[sym] if isinstance(ids[sym], list) else [ids[sym]])
        assert set(torch.nonzero(flags[:, i])[:, 0].tolist()) == want, sym


def test_every_write_wins_the_hosts_argmax_on_unseen_states(host, net):
    """Postcondition of linking: each output direction, added at the machine's gain before the host's final norm, makes
    the host emit that output's token, whatever the residual state (here states check_head never saw)."""
    model = host.model
    out_ids = out_token_ids(host)
    h = torch.randn(256, 1, model.config.hidden_size, generator=torch.Generator().manual_seed(123)) * 10
    with torch.no_grad():
        for i, tid in enumerate(out_ids):
            winners = model.lm_head(model.model.norm(h + net.out_dirs[i] * net.gain))[:, 0].argmax(-1)
            assert (winners == tid).all(), SPECS[NAME]["out"][i]


def test_check_head_rejects_a_write_that_does_not_win(host, net):
    """Precondition enforced before a machine is attached: a write that loses the argmax is refused, naming the symbol."""
    saved = net.out_dirs.clone()
    try:
        net.out_dirs[1] = 0  # 'VF' now writes nothing, so it cannot win
        with pytest.raises(RuntimeError, match="'VF' does not win"):
            check_head(host.model, net, out_token_ids(host))
    finally:
        net.out_dirs.copy_(saved)


def test_check_head_leaves_the_global_rng_alone(host, net):
    """Invariant: seeded sampling depends on the global RNG, so checking a machine must not consume it."""
    before = torch.get_rng_state()
    margins = check_head(host.model, net, out_token_ids(host))
    assert torch.equal(before, torch.get_rng_state())
    assert set(margins) == set(SPECS[NAME]["out"])
    assert min(margins.values()) > 0


def test_write_directions_are_cached_only_where_asked(host, tmp_path, monkeypatch):
    """cache_dir=None writes no file anywhere; a cache_dir gets one file, and a rebuild reads it back unchanged instead of
    solving again."""
    monkeypatch.setenv("DSPY_IMPLANT_CACHE", str(tmp_path / "default"))
    build_machine(host.model, host.tokenizer, NAME, host_key="tiny", cache_dir=None)
    assert not (tmp_path / "default").exists()

    cache = tmp_path / "cache"
    first = build_machine(host.model, host.tokenizer, NAME, host_key="tiny", cache_dir=cache)
    assert len(list(cache.glob("out_dirs-*.pt"))) == 1
    assert not list(cache.glob("*.tmp*"))

    def no_solving(*a, **k):
        msg = "the cached write directions should have been used"
        raise AssertionError(msg)

    monkeypatch.setattr("micromachines.make_out_dirs", no_solving)
    again = build_machine(host.model, host.tokenizer, NAME, host_key="tiny", cache_dir=cache)
    assert torch.equal(first.out_dirs, again.out_dirs)


def test_default_cache_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DSPY_IMPLANT_CACHE", str(tmp_path / "here"))
    assert default_cache_dir() == tmp_path / "here"
    monkeypatch.delenv("DSPY_IMPLANT_CACHE")
    monkeypatch.setattr(implants_mod.Path, "home", classmethod(lambda cls: tmp_path))
    assert default_cache_dir() == tmp_path / ".cache" / "dspy-implant"


def test_attached_implants_need_token_ids(host, net):
    """Precondition of the decode hook: implants read token ids, so a forward pass given only embeddings is refused."""
    attached = ImplantSet(host.model, {NAME: net})
    try:
        ids = host.tokenizer("True and False =", return_tensors="pt", add_special_tokens=False)["input_ids"]
        with pytest.raises(ValueError, match="token ids"), torch.no_grad():
            host.model(inputs_embeds=host.model.get_input_embeddings()(ids))
    finally:
        attached.detach()
    assert not host.model.model._forward_pre_hooks
    assert not host.model.model.norm._forward_pre_hooks


def test_attached_implants_step_one_token_at_a_time(host, net):
    """Precondition of the decode hook: after cached tokens, each pass may add exactly one token (the implants' state
    advances per token); a multi-token continuation is refused instead of being misread."""
    attached = ImplantSet(host.model, {NAME: net})
    try:
        ids = host.tokenizer("True and False = not True", return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            past = host.model(input_ids=ids[:, :3], use_cache=True).past_key_values
            with pytest.raises(NotImplementedError, match="one token at a time"):
                host.model(input_ids=ids[:, 3:5], past_key_values=past, use_cache=True)
    finally:
        attached.detach()
