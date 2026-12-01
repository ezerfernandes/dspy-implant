"""The prompt's worked example, run as the writer would run it, on Qwen/Qwen3-0.6B. Run with --run-slow.

It runs verbatim in the sandboxed kernel and the machine it registers passes every verification gate on the host.
"""

import os

import pytest
from test_kernel_sandbox import needs_sandbox

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant import writer_prompts as wp
from dspy_implant.kernel import ImplantKernel

pytestmark = [pytest.mark.slow, needs_sandbox]
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")
MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(autouse=True)
def restore_specs():
    before = set(mf.SPECS)
    yield
    for name in set(mf.SPECS) - before:
        del mf.SPECS[name]


def test_the_worked_example_registers_tests_and_verifies_on_qwen3(tmp_path):
    from dspy_implant import ImplantBackend

    backend = ImplantBackend(MODEL, device=DEVICE, dtype="float32", temperature=0.0, max_tokens=8)
    work = tmp_path / "writer" / "work"
    with ImplantKernel.for_backend(backend, work, timeout=300) as kernel:
        out = kernel.run(wp.WORKED_EXAMPLE)
    print(out)
    assert "cases: 40 (30 where it writes, 10 where it stays silent); the machine matches all of them" in out
    assert out.endswith("test_machine('digit_copy'): 3 cases, 3 match the reference, 0 differ, 0 errors\n"
                        "  '5=' -> '5.'\n  'the 3=' -> '3.'\n  '3 =' -> ''")
    verdict = vf.verify_on_backend(backend, work / "machines", "digit_copy")
    print(verdict.summary())
    assert verdict.passed, verdict.summary()
