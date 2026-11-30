"""`examples/arithmetic.py --smoke` end to end on CPU (Qwen/Qwen3-0.6B, offline scripted writer). Run with --run-slow;
about 20-30 minutes here, with the veto and write directions already cached."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow
DEVICE = os.environ.get("DSPY_IMPLANT_TEST_DEVICE", "cpu")  # e.g. cuda on the GPU machine (see docs/gpu-run.md)

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_runs_end_to_end_on_cpu(tmp_path):
    run = tmp_path / "run"
    proc = subprocess.run([sys.executable, str(ROOT / "examples" / "arithmetic.py"), "--smoke", "--device", DEVICE, "--writer-model", "scripted", "--run-dir", str(run)],
                          capture_output=True, text=True, timeout=3600, check=False)
    print(proc.stdout[-2000:])
    assert proc.returncode == 0, proc.stderr[-4000:]
    summary = json.loads((run / "summary.json").read_text())
    print(json.dumps(summary, indent=1))
    assert summary["mode"] == "smoke"
    assert summary["device"] == DEVICE
    assert summary["sizes"] == {"practice": 16, "holdout": 8, "valset": 8}
    assert summary["passes_used"] <= 3
    assert (run / "report.json").exists()
    assert (run / "final_check" / "summary.json").exists()
    assert "paired gain" in proc.stdout
    assert "95% CI" in proc.stdout
