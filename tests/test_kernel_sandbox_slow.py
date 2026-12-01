"""The writer's kernel on the real host's files, Qwen/Qwen3-0.6B, in the sandbox. Run with --run-slow.

The Hugging Face snapshot links its files to blobs elsewhere in the cache; the sandbox must expose both, read-only.
"""

import pytest
from test_kernel_sandbox import TOY, needs_sandbox

from dspy_implant.kernel import ImplantKernel, embedding_tensor

pytestmark = [pytest.mark.slow, needs_sandbox]
MODEL = "Qwen/Qwen3-0.6B"

DIGIT_COPY = """DIGITS, DIGIT_REF = copy_machine({f"D{d}": str(d) for d in range(10)}, eq="=", end=".", sep="")
register_machine("digit_copy", DIGITS, DIGIT_REF)
test_machine("digit_copy", ["7=", "x = 40=", "It is 3=", "=", "7", "a="])"""


def test_a_writer_session_copies_a_digit_on_the_qwen3_tokenizer(tmp_path):
    from dspy_wsp.backends.hf import _ALLOW
    from dspy_wsp.tensors import TensorReader
    from huggingface_hub import snapshot_download

    host = snapshot_download(MODEL, allow_patterns=_ALLOW)
    with ImplantKernel(work_dir=tmp_path / "work", host_dir=host, embedding=embedding_tensor(TensorReader(host).index), timeout=300) as k:
        k.run(TOY)
        assert k.run(DIGIT_COPY).endswith(
            "test_machine('digit_copy'): 6 cases, 6 match the reference, 0 differ, 0 errors\n"
            "  '7=' -> '7.'\n  'x = 40=' -> '0.'\n  'It is 3=' -> '3.'\n  '=' -> ''\n  '7' -> ''\n  'a=' -> ''")
        assert k.run("tuple(embedding().shape), tok.decode(tok('7=')['input_ids'])") == "((151936, 1024), '7=')"
        assert k.run("import torch, os\ntorch.cuda.is_available(), os.environ['CUDA_VISIBLE_DEVICES']") == "(False, '')"
    assert sorted(p.name for p in (tmp_path / "work" / "machines" / "digit_copy").iterdir()) == ["cases.json", "circuit.npz", "source.py", "spec.json"]
