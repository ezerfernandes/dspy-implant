"""Contracts of dspy_implant.veto around the fit: the GSM8K download happens once and leaves only the finished file, the
fit needs number endings, and where (and whether) the solved veto is persisted. No network: the download is faked."""

import io
import json

import pytest
import torch

from dspy_implant import veto as veto_mod
from dspy_implant.backend import ImplantBackend
from test_backend import KW
from tiny import WORDS, make_tiny_model

ROWS = [{"question": f"Q{i}?", "answer": f"Take <<{i}*2={2 * i}>>{2 * i} apples.\n#### {2 * i}"} for i in range(6)]


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_gsm8k_is_downloaded_once_and_only_the_finished_file_remains(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return FakeResponse("\n".join(json.dumps(r) for r in ROWS).encode())

    monkeypatch.setattr(veto_mod.urllib.request, "urlopen", fake_urlopen)
    cache = tmp_path / "nested" / "cache"  # created on demand
    first = veto_mod.gsm8k_texts(cache, rows=(1, 3))
    again = veto_mod.gsm8k_texts(cache, rows=(1, 3))
    assert calls == [veto_mod.GSM8K_TRAIN_URL]  # pinned URL, fetched once
    assert first == again == ["Question: Q1?\nAnswer: Take 2 apples.\n", "Question: Q2?\nAnswer: Take 4 apples.\n"]
    assert sorted(p.name for p in cache.iterdir()) == ["gsm8k_train.jsonl"]  # no temporary file left behind


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    return ImplantBackend(str(make_tiny_model(tmp_path_factory.mktemp("tinyd"), words=WORDS + [str(d) for d in range(10)])), **KW)


def test_the_fit_needs_number_endings(backend):
    """Precondition: the veto is fit on hidden states at the ends of numbers; texts without digits give it nothing."""
    with pytest.raises(ValueError, match="no number endings"):
        veto_mod.solve_veto(backend.model, backend.tokenizer, ["a b c d", "e f g"], steps=2, batch=2)


@pytest.fixture
def fake_fit(monkeypatch):
    """Record where the GSM8K texts are fetched to and replace the fit with a fixed vector."""
    seen = {}

    def texts(cache_dir):
        seen["dir"] = cache_dir
        seen["existed_during_fetch"] = cache_dir.exists()
        return ["1 2 a"]

    monkeypatch.setattr(veto_mod, "gsm8k_texts", texts)
    monkeypatch.setattr(veto_mod, "solve_veto", lambda model, tok, texts: (torch.full((4,), 2.0), {"number_endings": 1}))
    return seen


def test_without_a_cache_nothing_is_persisted(backend, fake_fit):
    v = veto_mod.load_or_solve_veto(backend.model, backend.tokenizer, host_key="h", cache_dir=None, log=lambda *a: None)
    assert torch.equal(v, torch.full((4,), 2.0))
    assert fake_fit["existed_during_fetch"] and not fake_fit["dir"].exists()  # a temporary folder, removed afterwards


def test_with_a_cache_the_data_and_the_veto_are_kept_for_this_host(backend, fake_fit, tmp_path):
    v = veto_mod.load_or_solve_veto(backend.model, backend.tokenizer, host_key="h", cache_dir=tmp_path, log=lambda *a: None)
    assert fake_fit["dir"] == tmp_path
    saved = torch.load(veto_mod.veto_path(tmp_path, "h"))
    assert torch.equal(saved["v"], v) and saved["host"] == "h" and saved["report"] == {"number_endings": 1}
    assert veto_mod.veto_path(tmp_path, "h") != veto_mod.veto_path(tmp_path, "another host")
