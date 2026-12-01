"""The RL pieces on Qwen/Qwen3-0.6B with calc_s4 (fp32). Run with --run-slow; a few minutes on CPU, seconds on a GPU.

It uses the cached write directions and veto (see tests/test_registry_slow.py). The checks behind
docs/notes/rl-grpo-spike.md, on the production code: sampled rollouts drive the calculator; in the loss forward, the
tokens it forced have log-prob ≈ 0; one RL update with LoRA leaves the host fingerprint (and so the caches) unchanged;
the kept host reloads from its folder.
"""

import os

import pytest

pytestmark = pytest.mark.slow
pytest.importorskip("peft")  # the `rl` extra
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/rl-gpu-run.md)
QUESTIONS = [("What is 582 * 193?", "112326"), ("What is 4410 + 2391?", "6801")]


@pytest.fixture(scope="module")
def setup():
    import dspy
    import torch
    from dspy_wsp.forward import copy_program

    from dspy_implant import ImplantBackend
    from dspy_implant.arithmetic import SCRIPTED_INSTRUCTION, metric
    from dspy_implant.rl.program import ProgramReplay

    torch.set_num_threads(min(8, torch.get_num_threads()))
    backend = ImplantBackend("Qwen/Qwen3-0.6B", implants=["calc_s4"], device=DEVICE, max_tokens=64, batch_size=4)
    program = dspy.ChainOfThought("question -> answer")
    program.predict.signature = program.predict.signature.with_instructions(SCRIPTED_INSTRUCTION)
    replay = ProgramReplay(copy_program(program, backend.lm()), backend, metric, dspy.ChatAdapter())
    examples = [dspy.Example(question=q, answer=a).with_inputs("question") for q, a in QUESTIONS]
    return backend, replay, examples


def test_forced_tokens_have_log_prob_one_in_the_loss_forward(setup):
    from dspy_implant.rl.grpo import completion_logprobs

    backend, replay, examples = setup
    prompts = [replay.prompt(ex) for ex in examples]
    groups = backend.sample(prompts, n=2, temperature=1.0, top_k=0, top_p=1.0, seed=0)
    calls = [(p, c) for p, g in zip(prompts, groups, strict=True) for c in g]
    fired = [(p, c) for p, c in calls if c.fired]
    assert fired, "the scripted instruction should make the student write a trigger"
    rows = [(backend.tokenizer(p, add_special_tokens=False)["input_ids"], c.token_ids) for p, c in fired]
    lps = completion_logprobs(backend.model, rows, temperature=1.0, pad_id=backend.tokenizer.pad_token_id)
    forced = [float(lp[w.offset]) for (_, c), lp in zip(fired, lps, strict=True) for w in c.writes if w.symbol != "OE"]
    assert forced
    assert min(forced) > -1e-3

    # ... so they give the host (here a fresh LoRA version) next to no gradient, while the tokens it chose do
    from dspy_implant.rl.host import HostVersions

    host = HostVersions(backend, lora_rank=4)
    params = host.add("probe")
    try:
        lps = completion_logprobs(backend.model, rows, temperature=1.0, pad_id=backend.tokenizer.pad_token_id)
        written = [{w.offset for w in c.writes if w.symbol != "OE"} for _, c in fired]
        chosen = [[t for t in range(len(lp)) if t not in w][: len(w)] for lp, w in zip(lps, written, strict=True)]

        def grad_norm(positions):
            for p in params:
                p.grad = None
            sum(lp[sorted(pos)].sum() for lp, pos in zip(lps, positions, strict=True)).backward(retain_graph=True)
            return sum(float(p.grad.norm()) ** 2 for p in params if p.grad is not None) ** 0.5

        assert grad_norm(written) < 1e-3 * grad_norm(chosen)
    finally:
        host.keep(None)


def test_one_lora_update_keeps_the_caches_valid_and_the_host_reloads(setup, tmp_path):
    import torch

    from dspy_implant import ImplantBackend
    from dspy_implant.implants import host_fingerprint
    from dspy_implant.rl.grpo import RLConfig, train_version
    from dspy_implant.rl.host import HostVersions, veto_quality

    backend, replay, examples = setup
    fp, base_key, base_cache = host_fingerprint(backend.model), backend.host_key, backend.cache_key
    config = RLConfig.from_kwargs(1, {"prompts_per_step": 2, "group_size": 2, "max_tokens": 48, "lr": 1e-3})
    host = HostVersions(backend, lora_rank=8)
    summary = train_version(backend=backend, replay=replay, examples=examples, implants=["calc_s4"], config=config, host=host, name="rl")
    assert summary["steps"] == 1
    texts = ["Question: Ann has 12 apples and buys 30 more. How many?\nAnswer: She has 42 apples now.",
             "Question: A box holds 144 pens. How many in 3 boxes?\nAnswer: 3 boxes hold 432 pens."]
    backend.set_implants([])
    for version in (None, "rl"):  # the veto still ends numbers on the trained host's residual stream
        host.use(version)
        q = veto_quality(backend.model, backend.tokenizer, backend._veto, texts)
        assert q["number_endings"] > 0
        assert q["no_digit"] == 1.0
    backend.set_implants(["calc_s4"])  # as the reloaded backend below: its calculator writes at '='
    folder = host.keep("rl", tmp_path / "host")
    assert host_fingerprint(backend.model) == fp
    assert backend.host_key != base_key  # the trained host has its own identity ...
    reloaded = ImplantBackend("Qwen/Qwen3-0.6B", implants=["calc_s4"], device=DEVICE, max_tokens=8, host_adapter=folder)
    assert reloaded.host_key == backend.host_key
    assert reloaded.cache_key == base_cache  # ... and the base host's caches: nothing is re-solved
    assert torch.equal(reloaded._veto, backend._veto)  # the veto it was trained with, from its folder
    ids = backend.tokenizer("We compute 582 * 193 =", add_special_tokens=False, return_tensors="pt")["input_ids"].to(backend.device)
    with torch.no_grad():
        assert torch.allclose(reloaded.model(input_ids=ids).logits, backend.model(input_ids=ids).logits, atol=1e-4)
