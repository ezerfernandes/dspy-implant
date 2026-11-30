"""The ported veto solver, its cache, and the backend's veto="auto". Tiny random model with digit tokens."""

import json

import pytest
import torch

from dspy_implant import ImplantBackend
from dspy_implant import veto as veto_mod

from test_backend import KW, add_stub
from tiny import WORDS, make_tiny_model

DIGITS = [str(d) for d in range(10)]


@pytest.fixture(scope="module")
def tiny_digits(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tinyd"), words=WORDS + DIGITS)


@pytest.fixture(scope="module")
def backend(tiny_digits):
    return ImplantBackend(str(tiny_digits), **KW)


def number_texts():
    # word-level tokens: each digit is its own token, so '1 2' is a two-digit number followed by a word
    return [" ".join(["a", "1", "2", "b", "3", "c", "4", "5", "6", "d", "e", "7", "f", "8", "9", "g", "0", "h"] * 3) for _ in range(4)]


def test_solve_veto_makes_digits_lose_at_number_endings(backend):
    v, report = veto_mod.solve_veto(backend.model, backend.tokenizer, number_texts(), steps=300, batch=32)
    assert v.shape == (backend.model.config.hidden_size,)
    assert report["number_endings"] == 4 * 3 * 6  # six numbers per repetition: 12, 3, 456, 7, 89, 0
    assert report["train"]["no_digit"] == 1.0
    assert report["held_out"]["no_digit"] >= 0.9
    rng = torch.get_rng_state()
    veto_mod.solve_veto(backend.model, backend.tokenizer, number_texts(), steps=5, batch=8)
    assert torch.equal(rng, torch.get_rng_state())  # the fit never touches the global RNG


def test_veto_is_cached_per_host(backend, tmp_path, monkeypatch):
    v = veto_mod.load_or_solve_veto(backend.model, backend.tokenizer, host_key="h1", cache_dir=tmp_path, texts=number_texts(), log=lambda *a: None)
    saved = torch.load(veto_mod.veto_path(tmp_path, "h1"))
    assert torch.equal(saved["v"], v)
    assert saved["host"] == "h1"
    assert "held_out" in saved["report"]

    def boom(*a, **k):
        msg = "should have come from the cache"
        raise AssertionError(msg)

    monkeypatch.setattr(veto_mod, "solve_veto", boom)
    assert torch.equal(veto_mod.load_or_solve_veto(backend.model, backend.tokenizer, host_key="h1", cache_dir=tmp_path), v)
    with pytest.raises(AssertionError, match="cache"):
        veto_mod.load_or_solve_veto(backend.model, backend.tokenizer, host_key="h2", cache_dir=tmp_path, texts=number_texts())


def test_gsm8k_texts_follow_solve_veto_py(tmp_path):
    rows = [{"question": f"Q{i}?", "answer": f"It is <<2*{i}={2 * i}>>{2 * i} apples.\n#### {2 * i}"} for i in range(6)]
    (tmp_path / "gsm8k_train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert veto_mod.gsm8k_texts(tmp_path, rows=(2, 4)) == ["Question: Q2?\nAnswer: It is 4 apples.\n", "Question: Q3?\nAnswer: It is 6 apples.\n"]


def test_auto_veto_solves_with_implants_detached_and_reattaches_them(backend, monkeypatch):
    add_stub(backend, monkeypatch)
    backend.set_implants(["stub"])
    decoder = backend.model.model
    seen = {}

    def fake(model, tok, *, host_key, cache_dir, **kw):
        seen["hooks"] = len(decoder._forward_pre_hooks) + len(decoder.norm._forward_pre_hooks)
        seen["host"] = host_key
        return torch.ones(model.config.hidden_size)

    monkeypatch.setattr(veto_mod, "load_or_solve_veto", fake)
    v = backend._auto_veto()
    assert torch.equal(v, torch.ones(backend.model.config.hidden_size))
    assert seen["hooks"] == 0
    assert seen["host"] == backend.host_key
    assert backend.implants == ("stub",)
    assert len(decoder._forward_pre_hooks) == 1
    backend.set_implants([])


def test_veto_argument_forms(tiny_digits, tmp_path):
    assert ImplantBackend(str(tiny_digits), **KW).init_kwargs()["veto"] == "auto"
    path = tmp_path / "v.pt"
    torch.save({"v": torch.arange(4.0)}, path)
    b = ImplantBackend(str(tiny_digits), veto=str(path), **KW)
    assert torch.equal(b._veto, torch.arange(4.0))
    assert not b._veto_auto
    assert b.init_kwargs()["veto"] == str(path)
    b = ImplantBackend(str(tiny_digits), veto=None, **KW)
    assert b._veto is None
    assert not b._veto_auto
