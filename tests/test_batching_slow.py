"""Batched decoding on Qwen/Qwen3-0.6B (fp32, CPU): batched greedy rows are token-identical to batch-1 calls. Run with
--run-slow. Uses the calculator's cached write directions (see tests/test_backend_slow.py)."""

import os
import threading

import pytest

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

MODEL = "Qwen/Qwen3-0.6B"

QUESTIONS = ["Name a primary color.", "What is the capital of Italy?", "Write a haiku about rain.", "Give a synonym for happy.",
             "Explain gravity in one sentence.", "List three fruits.", "How many legs does a spider have?", "Say hello in French.",
             "What is 582 × 193?", "What is 12 + 30?"]
# prompts whose completion starts with a calculator trigger (the model's own reasoning is forced up to 'a op b =')
TRIGGERS = ["[[ ## reasoning ## ]]\nWe compute 582 * 193 =", "[[ ## reasoning ## ]]\nWe compute 59283 × 914 =", "[[ ## reasoning ## ]]\nSo 7341*86=",
            "[[ ## reasoning ## ]]\nThe total is 45 + 12 =", "[[ ## reasoning ## ]]\nFirst, 21 / 7 =", "[[ ## reasoning ## ]]\nWe compute 964 × 494 ="]


@pytest.fixture(scope="module")
def backend():
    from dspy_implant import ImplantBackend

    return ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=32, batch_size=8)


@pytest.fixture(scope="module")
def prompts(backend):
    chat = [backend.render_chat([{"role": "user", "content": q}], add_generation_prompt=True) for q in QUESTIONS]
    calc = [backend.render_chat([{"role": "user", "content": "Show your work."}], add_generation_prompt=True) + t for t in TRIGGERS]
    mixed = [p for pair in zip(chat, calc + chat[len(calc):], strict=True) for p in pair][:16]  # interleave lengths and kinds
    assert len(mixed) == 16
    return mixed


def key(c):
    return c.completion, c.output_tokens, c.finish_reason, c.writes


@pytest.mark.parametrize("implants", [(), ("calc_s3",)])
def test_batched_greedy_rows_match_batch_one(backend, prompts, implants):
    backend.set_implants(implants)
    single = [backend._generate_rows([p], [32], [()], {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}, None)[0] for p in prompts]
    batched = backend.generate_batch(prompts[:8]) + backend.generate_batch(prompts[8:])
    assert [key(c) for c in batched] == [key(c) for c in single]
    if implants:
        assert sum(c.fired for c in single) >= 5  # the trigger prompts fire


def test_concurrent_generate_calls_batch_and_match(backend, prompts):
    backend.set_implants(["calc_s3"])
    expected = {p: key(c) for p, c in zip(prompts[:8], backend.generate_batch(prompts[:8]), strict=True)}
    got = {}
    threads = [threading.Thread(target=lambda p=p: got.__setitem__(p, key(backend.generate(p)))) for p in prompts[:8]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == expected
