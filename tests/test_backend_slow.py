"""ImplantBackend on the real host, Qwen/Qwen3-0.6B (chat), in fp32 on CPU. Run with --run-slow.

The first run downloads the model (~1.2 GB) and solves the calculator's write directions (~10 minutes on a slow CPU);
the solution is cached under $DSPY_IMPLANT_CACHE or ~/.cache/dspy-implant, so later runs take about a minute.
"""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

MODEL = "Qwen/Qwen3-0.6B"
KW = {"device": DEVICE, "dtype": "float32", "temperature": 0.0, "max_tokens": 24}

# demo.py's prompt from micromachines: the model writes its own 'a * b =' and the calculator writes the digits
CALC_PROMPT = ("Q: What is 48 * 27?\nA: 48 * 27 = 1296.\n\n"
               "Q: What is 7341 * 86?\nA: 7341 * 86 = 631326.\n\n"
               "Q: What is 59283 * 914?\nA: 59283 * 914 =")
QUIET_TEXT = "The museum opens at nine. Visitors walk through the halls, read the labels, and leave by the garden gate."
QUESTIONS = ["Name a primary color.", "Write one word that rhymes with cat.", "What is the capital of Italy?",
             "Give a synonym for happy.", "Finish the sentence: The sky is"]


@pytest.fixture(scope="module")
def backend():
    from dspy_implant import ImplantBackend

    return ImplantBackend(MODEL, **KW)


@pytest.fixture(scope="module")
def plain():
    from dspy_wsp.backends.hf import HFBackend

    return HFBackend(MODEL, chat_template_kwargs={"enable_thinking": False}, **KW)


def chat(b, q):
    return b.render_chat([{"role": "user", "content": q}], add_generation_prompt=True)


def test_no_implants_is_token_identical_to_hfbackend(backend, plain):
    backend.set_implants([])
    for q in QUESTIONS:
        p = chat(backend, q)
        assert p == chat(plain, q)
        a, b = plain.generate(p), backend.generate(p)
        assert (a.completion, a.output_tokens) == (b.completion, b.output_tokens), q
        assert b.writes == ()


def test_calculator_writes_the_exact_product(backend):
    backend.set_implants(["calc_s3"])
    call = backend.generate(CALC_PROMPT, max_tokens=16)
    assert call.completion.startswith(" 54184662")
    # the machine writes the space after '=', the eight digits, and the space that ends the number
    assert [w.offset for w in call.writes[:10]] == list(range(10))
    assert {w.machine for w in call.writes} == {"calc_s3"}
    assert "".join(w.token for w in call.writes[:10]) == " 54184662 "
    assert [w.symbol for w in call.writes[:10]] == ["OS", "5", "4", "1", "8", "4", "6", "6", "2", "OE"]


def test_no_trigger_text_gives_bit_identical_logits(backend):
    texts = [QUIET_TEXT, chat(backend, "Describe a quiet morning in two sentences.")]
    backend.set_implants([])
    base, _ = backend.teacher_forced(texts, token_logprobs=True, topk=8)
    backend.set_implants(["calc_s3"])
    with_calc, _ = backend.teacher_forced(texts, token_logprobs=True, topk=8)
    for key in ("token_logprobs", "topk_ids", "topk_logprobs"):
        np.testing.assert_array_equal(base[key], with_calc[key])
    # and a generation that never triggers it matches the plain host token for token
    p = chat(backend, "Describe a quiet morning in two sentences.")
    quiet = backend.generate(p)
    backend.set_implants([])
    assert quiet.writes == ()
    assert quiet.completion == backend.generate(p).completion


def test_lm_works_with_dspy_predict(backend):
    import dspy

    backend.set_implants(["calc_s3"])
    with dspy.context(lm=backend.lm(), adapter=dspy.ChatAdapter()), backend.record_calls() as calls:
        pred = dspy.Predict("question -> answer")(question="What is the capital of France?")
    assert "Paris" in pred.answer
    assert calls
    assert all(type(c).__name__ == "ImplantCall" for c in calls)
