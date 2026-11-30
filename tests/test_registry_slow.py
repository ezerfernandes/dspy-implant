"""The registry's defaults on Qwen/Qwen3-0.6B (fp32, CPU). Run with --run-slow.

The calculator test uses the veto="auto" default: the first run solves the veto on GSM8K (about 40 minutes on a slow
CPU) and caches it with the write directions under $DSPY_IMPLANT_CACHE or ~/.cache/dspy-implant.
"""

import os
import re

import pytest
import torch

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def backend():
    from dspy_implant import ImplantBackend

    return ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=16)


@pytest.mark.parametrize("name", ["calc_s4", "sum_fn", "expr_n", "liesnat", "boolnat", "navnat", "time_n", "track_nat"])
def test_each_default_machine_fires_on_its_trigger_example(backend, name):
    """Whether a machine fires depends only on its reader and circuits, so the write directions are left out (zero)."""
    from micromachines import SPECS, Micromachine, make_reader, symbol_token_ids

    from dspy_implant.registry import TRIGGERS

    tok, model = backend.tokenizer, backend.model
    # micromachines at ce65d7f builds a sparse circuit's CSR tensor on the CPU, so emit() runs on CPU tensors here.
    # Whether a machine fires is a property of its reader and its circuit, not of the device.
    emb = model.get_input_embeddings().weight.detach().cpu()
    w, b, _ = make_reader(emb, symbol_token_ids(tok, name), SPECS[name]["syms"])
    net = Micromachine(name, w, b, torch.zeros(len(SPECS[name]["out"]), emb.shape[1]))
    example = TRIGGERS[name].example
    ids = torch.tensor([tok(example, add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        e, _ = net.emit(emb[ids])
    fired = torch.nonzero(e[0].abs().sum(-1) > 0)[:, 0].tolist()
    assert fired, f"{name} does not fire on its example"
    assert fired[-1] == ids.shape[1] - 1, f"{name} does not fire at the end of its example (fires at {fired})"


def test_default_calculator_with_veto_ends_numbers_without_dot_zero(backend):
    backend.set_implants(["calc_s4"])
    assert backend._veto is not None  # veto="auto" loaded (or solved) it
    chat = backend.render_chat([{"role": "user", "content": "What is 514 × 902?"}], add_generation_prompt=True)
    # Q3's pattern: the answer field opens with the expression (unread), the model restates it, the calculator fires
    call = backend.generate(chat + "[[ ## reasoning ## ]]\nMultiply.\n\n[[ ## answer ## ]]\n514 × 902 = 463,  514 × 902 =")
    assert re.match(r" 463628(\D|$)", call.completion), call.completion
    assert not call.completion.startswith(" 463628.0")
    assert [w.symbol for w in call.writes[:7]] == ["OS", "4", "6", "3", "6", "2", "8"]
    # the no-space format fires too (zero_os=False: the machine writes the space after '=')
    call = backend.generate(chat + "[[ ## reasoning ## ]]\nWe compute 582*193=")
    assert call.completion.startswith(" 112326"), call.completion


def test_all_pairs_calculator_and_expression_machine_without_conflict(backend):
    """'all' attaches calc_s4 and expr_n together. Where both fire, their writes add, so they must agree on every
    written token; on a plain 'a * b =' only the calculator may fire."""
    backend.set_implants(["calc_s4", "expr_n"])
    chat = backend.render_chat([{"role": "user", "content": "Evaluate."}], add_generation_prompt=True) + "[[ ## reasoning ## ]]\n"
    call = backend.generate(chat + "A = 3 + 4 * 2 =")
    assert re.match(r" 11(\D|$)", call.completion), call.completion  # precedence: 3 + 8
    call = backend.generate(chat + "We compute 582 * 193 =")
    assert call.completion.startswith(" 112326"), call.completion
    assert {w.machine for w in call.writes} == {"calc_s4"}
