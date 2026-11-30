"""Fast tests of batched decoding on the tiny random Qwen3 model (see tests/tiny.py and tests/test_backend.py)."""

import threading

import pytest
import torch

from dspy_implant import ImplantBackend

from test_backend import KW, add_stub
from tiny import make_tiny_model

PROMPTS = ["a b c", "x", "d e f g h i j", "a x", "k l", "m n o x", "p", "b c d e f x"]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny"))


def make(tiny_dir, **kw):
    return ImplantBackend(str(tiny_dir), **{**KW, **kw})


def same(a, b):
    return (a.completion, a.output_tokens, a.finish_reason, a.input_tokens, a.writes) == (b.completion, b.output_tokens, b.finish_reason, b.input_tokens, b.writes)


@pytest.mark.parametrize("with_stub", [False, True])
def test_batched_rows_match_one_at_a_time(tiny_dir, monkeypatch, with_stub):
    b = make(tiny_dir)
    if with_stub:
        add_stub(b, monkeypatch)
        b.set_implants(["stub"])
    single = [b.generate(p) for p in PROMPTS]
    batched = b.generate_batch(PROMPTS)
    assert all(same(x, y) for x, y in zip(single, batched, strict=True))
    if with_stub:
        assert sum(c.fired for c in batched) >= 4  # every prompt ending in 'x' fires at offset 0


def test_implants_never_read_padding(tiny_dir, monkeypatch):
    b = make(tiny_dir)
    stub = add_stub(b, monkeypatch)
    b.set_implants(["stub"])
    pad_emb = b.model.get_input_embeddings().weight[b.tokenizer.pad_token_id]
    read = []
    orig = stub.symbols
    stub.symbols = lambda emb: (read.append(emb.detach().reshape(-1, emb.shape[-1]).clone()), orig(emb))[1]
    b.generate_batch(["a", "b c d e f g h", "x"])  # very different lengths: lots of left padding
    rows = torch.cat(read)
    assert not (rows == pad_emb).all(-1).any()
    # each row's prime read exactly its own tokens
    assert [r.shape[0] for r in read[:3]] == [1, 7, 1]


def test_concurrent_greedy_calls_are_decoded_together(tiny_dir):
    b = make(tiny_dir, batch_size=4, batch_wait=2.0)
    expected = {p: b._generate_rows([p], [10], [()], {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}, None)[0] for p in PROMPTS[:4]}
    sizes = []
    orig = b._generate_rows
    b._generate_rows = lambda prompts, *a, **k: (sizes.append(len(prompts)), orig(prompts, *a, **k))[1]
    results, recorded = {}, {}

    def run(p):
        with b.record_calls() as calls:
            results[p] = b.generate(p)
        recorded[p] = list(calls)

    threads = [threading.Thread(target=run, args=(p,)) for p in PROMPTS[:4]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sizes == [4]
    assert all(same(results[p], expected[p]) for p in PROMPTS[:4])
    assert all(recorded[p] == [results[p]] for p in PROMPTS[:4])  # each thread records its own call


def test_each_row_keeps_its_own_max_tokens_and_stop(tiny_dir):
    b = make(tiny_dir, batch_size=2, batch_wait=2.0)
    sizes = []
    orig = b._generate_rows
    b._generate_rows = lambda prompts, *a, **k: (sizes.append(len(prompts)), orig(prompts, *a, **k))[1]
    out = {}
    # the tiny model repeats the prompt's last word ('d e f' -> 'f f f ...'), so ' f f' cuts that row after its first 'f'
    jobs = [("a b c", {"max_tokens": 3}), ("d e f", {"max_tokens": 8, "stop": (" f f",)})]
    threads = [threading.Thread(target=lambda p=p, kw=kw: out.__setitem__(p, b.generate(p, **kw))) for p, kw in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sizes == [2]  # the two calls really were decoded as one batch
    solo = make(tiny_dir)
    for p, kw in jobs:
        assert same(out[p], solo.generate(p, **kw))
    assert out["a b c"].output_tokens == 3
    assert out["a b c"].finish_reason == "length"
    assert out["d e f"].completion == "f"
    assert out["d e f"].finish_reason == "stop"
    assert out["d e f"].output_tokens == 8


def test_sampled_calls_run_alone_with_their_seed(tiny_dir):
    b = make(tiny_dir, batch_size=4)
    sizes = []
    orig = b._generate_rows
    b._generate_rows = lambda prompts, *a, **k: (sizes.append(len(prompts)), orig(prompts, *a, **k))[1]
    x = b.generate("a b", temperature=1.0, top_p=1.0, top_k=0, seed=3)
    y = b.generate("a b", temperature=1.0, top_p=1.0, top_k=0, seed=3)
    assert sizes == [1, 1]
    assert x.completion == y.completion


def test_a_failed_batch_raises_in_every_caller(tiny_dir):
    b = make(tiny_dir, batch_size=2, batch_wait=0.01)

    def boom(*a, **k):
        msg = "decode failed"
        raise RuntimeError(msg)

    b._generate_rows = boom
    with pytest.raises(RuntimeError, match="decode failed"):
        b.generate("a b")
    assert b.concurrency == 2
    assert b.init_kwargs()["batch_size"] == 2
