"""The writer's kernel for building machines (dspy_implant.kernel.ImplantKernel), run as a real sandboxed process.

The acceptance test runs a scripted writer session in bubblewrap (sandbox="auto"). It is skipped where bubblewrap cannot
create a sandbox: on Ubuntu 24.04 that needs an AppArmor profile for bwrap (see the dspy-wsp README).
"""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dspy_wsp import kernel as wsp_kernel

from dspy_implant import kernel as ik
from dspy_implant.kernel import ImplantKernel, KernelError

from tiny import make_tiny_model

TOY = (Path(__file__).parent / "toy_machines.py").read_text()
REPO = Path(__file__).resolve().parent.parent
EMBEDDING = ("model.embed_tokens.weight", "model.safetensors")


def bwrap_works():
    bwrap = shutil.which("bwrap")
    return bwrap is not None and subprocess.run([bwrap, "--ro-bind", "/", "/", "--unshare-all", "true"], capture_output=True, check=False).returncode == 0


needs_sandbox = pytest.mark.skipif(not (sys.platform.startswith("linux") and bwrap_works()),
                                   reason="bubblewrap cannot create a sandbox here (Ubuntu 24.04: install an AppArmor profile for bwrap)")


@pytest.fixture(scope="module")
def host_dir(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny") / "model")


def kernel(host_dir, tmp_path, sandbox="auto"):
    return ImplantKernel(work_dir=tmp_path / "run" / "work", host_dir=host_dir, embedding=EMBEDDING, sandbox=sandbox, timeout=120)


@needs_sandbox
def test_scripted_writer_session_builds_and_tests_a_machine_in_the_sandbox(host_dir, tmp_path):
    work = tmp_path / "run" / "work"
    with kernel(host_dir, tmp_path) as k:
        assert k.run(TOY) == "(no output)"
        assert k.run("register_machine('copy', COPY_SPEC, copy_ref)").startswith("registered copy: stack 1 has 1 ReLU units")
        assert k.run("report = test_machine('copy', ['a x', 'b x', 'c x', 'x'])\nprint(report.ok)\nreport") == (
            "True\ntest_machine('copy'): 4 cases, 4 match the reference, 0 differ, 0 errors\n"
            "  'a x' -> 'a z'\n  'b x' -> 'b z'\n  'c x' -> ''\n  'x' -> ''")
        # the files appear in the work folder
        assert sorted(p.name for p in (work / "machines" / "copy").iterdir()) == ["cases.json", "circuit.npz", "source.py", "spec.json"]
        assert "register_machine('copy', COPY_SPEC, copy_ref)" in (work / "machines" / "copy" / "source.py").read_text()
        # network access is blocked
        net = k.run("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=5)\n    print('connected')\n"
                    "except OSError as e:\n    print('blocked:', e)")
        assert net.startswith("blocked:")
        assert "Network is unreachable" in net
        # the kernel reads only its allowlist: not the repository, and the host's files read-only
        assert k.run(f"import os\nos.path.exists({str(REPO / 'pyproject.toml')!r})") == "False"
        assert "Read-only file system" in k.run(f"open({str(host_dir / 'config.json')!r}, 'a')")
        # the host's tokenizer and embedding matrix
        assert k.run("tok('a x', add_special_tokens=False)['input_ids'], tuple(embedding().shape)") == "([3, 19], (21, 64))"
        # the weight-edit API is gone; the HDL and the library are there
        assert k.run("sorted(n for n in ('load', 'save_edit', 'NAMES', 'Net', 'compile_net', 'SPECS', 'DESCRIPTION') if n in globals())") == (
            "['DESCRIPTION', 'Net', 'SPECS', 'compile_net']")
        assert k.run("'calc_s4' in SPECS, 'copy' in SPECS") == "(True, False)"
        # no GPU
        assert k.run("import torch, os\ntorch.cuda.is_available(), os.environ['CUDA_VISIBLE_DEVICES']") == "(False, '')"


@needs_sandbox
def test_a_restarted_kernel_has_the_machine_api_and_the_registered_machines(host_dir, tmp_path):
    with kernel(host_dir, tmp_path) as k:
        k.run(TOY)
        k.run("register_machine('copy', COPY_SPEC, copy_ref, ['a x', 'c x', 'a x a'])")
        k.restart()
        assert k.run("'COPY_SPEC' in globals()") == "False"
        assert k.run("test_machine('copy', ['a x'])").endswith("or register it again\n  'a x' -> 'a z'")
        assert k.run("test_machine('copy')") == ("test_machine('copy'): 3 cases, 2 match the reference, 1 differ, 0 errors\n"
                                                 "  DIFFERS 'a x a' -> 'z' (reference: '')")


def test_sandbox_auto_refuses_to_start_without_a_sandbox(host_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(wsp_kernel.shutil, "which", lambda name: None)
    monkeypatch.setattr(wsp_kernel.sys, "platform", "linux")
    k = kernel(host_dir, tmp_path)
    with pytest.raises(KernelError, match="needs bubblewrap"):
        k.start()
    assert not k.alive


def test_a_failing_setup_closes_the_kernel_and_says_why(host_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ik, "SETUP", "raise RuntimeError('no machine API')  # {cfg}")
    k = kernel(host_dir, tmp_path, sandbox="none")
    with pytest.raises(KernelError, match=r"the machine API failed to load:\n(?s:.*)RuntimeError: no machine API"):
        k.start()
    assert not k.alive


def test_for_backend_reads_the_host_folder_tokenizer_and_embedding(tmp_path):
    backend = SimpleNamespace(weights_dir=tmp_path / "host", tokenizer_dir=None,
                              reader=SimpleNamespace(index={"model.norm.weight": "a.safetensors", "model.embed_tokens.weight": "b.safetensors"}))
    k = ImplantKernel.for_backend(backend, tmp_path / "work", sandbox="none", timeout=5)
    assert k.embedding == ("model.embed_tokens.weight", "b.safetensors")
    assert k.model_dir == (tmp_path / "host").resolve()
    assert k.timeout == 5
    assert k.readonly[0] == str(Path(ik.__file__).resolve().parent)


def test_embedding_tensor_finds_the_input_embedding_or_none():
    assert ik.embedding_tensor({"transformer.wte.weight": "a", "model.embed_tokens.weight": "b"}) == ("model.embed_tokens.weight", "b")
    assert ik.embedding_tensor({"lm_head.weight": "a"}) is None
