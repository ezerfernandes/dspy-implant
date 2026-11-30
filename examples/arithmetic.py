"""ImplantOptimizer on synthetic multi-digit arithmetic (dspy-implant v0.1's first target task).

    uv run python examples/arithmetic.py --smoke                      # tiny CPU run, offline scripted writer
    uv run python examples/arithmetic.py --device cuda --writer-model anthropic/claude-opus-5-5   # the full run

The student is Qwen/Qwen3-0.6B (chat, thinking off) running dspy.ChainOfThought("question -> answer") with ChatAdapter.
It prints the hidden valset's original vs compiled scores, the paired gain and its 95% CI, and writes the run folder.

The writer LM (GEPA's reflection LM) comes from --writer-model or $DSPY_IMPLANT_WRITER, with its API key in the
environment (e.g. ANTHROPIC_API_KEY or OPENAI_API_KEY); with only ANTHROPIC_API_KEY set it defaults to
anthropic/claude-opus-5-5. `--writer-model scripted` uses an offline scripted writer that always proposes one fixed
instruction: for smoke runs and tests, not for results.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; set before torch is imported

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import dspy

    from dspy_implant import ImplantBackend

SMOKE = {"n_train": 24, "holdout": 8, "n_val": 8, "max_passes": 3, "gepa_metric_calls": 20, "machines": "calc_s4", "max_tokens": 256}
FULL = {"n_train": 200, "holdout": 0.25, "n_val": 300, "max_passes": 30, "gepa_metric_calls": None, "machines": "all", "max_tokens": 512}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options not given take their `SMOKE` (with --smoke) or `FULL` value."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help=f"tiny sizes and max_passes=3: {SMOKE}")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="the student (a Hugging Face model id)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", help="float32 (default) or bfloat16")
    ap.add_argument("--writer-model", default=None, help="GEPA's reflection LM as a DSPy model string, or 'scripted' (offline)")
    ap.add_argument("--machines", default=None, help="'all' or a comma-separated list of machine names")
    ap.add_argument("--n-train", type=int, default=None, help="trainset size (practice + holdout)")
    ap.add_argument("--holdout", type=float, default=None, help="share (< 1) or count of trainset items held out")
    ap.add_argument("--n-val", type=int, default=None, help="hidden valset size")
    ap.add_argument("--digits", default="3,5", help="operand length range, e.g. 3,5")
    ap.add_argument("--ops", default="+-*/", help="operations to draw from")
    ap.add_argument("--max-passes", type=int, default=None)
    ap.add_argument("--gepa-metric-calls", type=int, default=None, help="GEPA's max_metric_calls (default: the optimizer's)")
    ap.add_argument("--max-tokens", type=int, default=None, help="max new tokens per student call")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for key, value in (SMOKE if args.smoke else FULL).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.holdout >= 1:
        args.holdout = int(args.holdout)
    args.digits = tuple(int(x) for x in args.digits.split(","))
    args.machines = "all" if args.machines == "all" else [m for m in args.machines.split(",") if m]
    return args


def make_writer(name: str | None) -> tuple[dspy.LM, str]:
    """Return GEPA's writer LM and its name: `name`, else $DSPY_IMPLANT_WRITER, else anthropic/claude-opus-5-5 if ANTHROPIC_API_KEY is set."""
    import dspy

    from dspy_implant.arithmetic import scripted_writer

    name = name or os.environ.get("DSPY_IMPLANT_WRITER") or ("anthropic/claude-opus-5-5" if os.environ.get("ANTHROPIC_API_KEY") else None)
    if name is None:
        sys.exit("No writer LM: pass --writer-model provider/model with its API key in the environment (e.g. ANTHROPIC_API_KEY), "
                 "or --writer-model scripted for an offline smoke run.")
    if name == "scripted":
        return scripted_writer(), "scripted"
    return dspy.LM(name, max_tokens=16000), name


def make_backend(args: argparse.Namespace) -> ImplantBackend:
    """Return the student backend for the parsed arguments."""
    from dspy_implant import ImplantBackend

    return ImplantBackend(args.model, device=args.device, dtype=args.dtype, temperature=0.0, max_tokens=args.max_tokens, batch_size=args.batch_size)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Compile the program, print the valset scores, write `summary.json` to the run folder and return the summary."""
    args = parse_args(argv)
    import dspy

    from dspy_implant import ImplantOptimizer
    from dspy_implant.arithmetic import make_splits, metric

    writer, writer_name = make_writer(args.writer_model)
    trainset, valset = make_splits(args.n_train, args.n_val, seed=args.seed, digits=args.digits, ops=tuple(args.ops))
    backend = make_backend(args)
    gepa_kwargs = {"max_metric_calls": args.gepa_metric_calls} if args.gepa_metric_calls else None
    optimizer = ImplantOptimizer(metric, writer_lm=writer, student_model=backend, machines=args.machines, max_passes=args.max_passes,
                                 holdout=args.holdout, run_dir=args.run_dir, seed=args.seed, gepa_kwargs=gepa_kwargs)
    compiled = optimizer.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)

    rep = compiled.implant_report
    fc = rep["final_check"]
    p = fc["paired"]
    lo, hi = p["ci95"]
    summary = {
        "mode": "smoke" if args.smoke else "full", "student": args.model, "device": args.device, "writer": writer_name,
        "sizes": rep["splits"], "implants": rep["implants"], "baseline_holdout": rep["baseline"]["holdout_score"],
        "valset_original": fc["original"]["score"], "valset_compiled": fc["compiled"]["score"],
        "paired_gain": p["gain"], "ci95": [lo, hi], "improved": p["improved"], "worsened": p["worsened"],
        "ci_excludes_zero": lo > 0 or hi < 0, "chosen": fc["chosen"], "passes_used": rep["budget"]["passes_used"],
        "gepa_metric_calls": rep["gepa"].get("metric_calls_used"), "run_dir": rep["run_dir"],
    }
    print(f"\nvalset ({p['items']} items): original {fc['original']['score']:.3f} -> compiled {fc['compiled']['score']:.3f}")
    print(f"paired gain {p['gain']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] ({'excludes' if summary['ci_excludes_zero'] else 'includes'} 0); "
          f"improved {p['improved']}, worsened {p['worsened']}")
    print(f"implants kept: {rep['implants'] or 'none'}; writer: {writer_name}; run folder: {rep['run_dir']}")
    Path(rep["run_dir"], "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
