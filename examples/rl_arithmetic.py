"""ImplantOptimizer with RL on the host (v0.3, freeze_host=False) on synthetic multi-digit arithmetic.

    uv run python examples/rl_arithmetic.py --smoke --writer-model scripted          # tiny CPU run, no API calls
    uv run python examples/rl_arithmetic.py --device cuda --writer-model scripted     # the paired run (docs/rl-gpu-run.md)

The same compile as examples/arithmetic.py (baseline, calc_s4, GEPA, pruning), then the RL phase: Dr.GRPO with LoRA on
Qwen3-0.6B's attention and MLP projections, on the practice set, once with the kept calculator attached ("rl") and once
without it ("rl_alone"), from the same base host with the same prompt, data order and seeds. The final check on the
hidden valset compares the compiled program (optimized prompt + calculator + RL host) with the original program and
with RL alone. It prints both paired gains with their 95% CIs and writes summary.json to the run folder; the trained
host (a LoRA adapter) is in <run folder>/rl/host/.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # bit-reproducible CPU BLAS; set before torch is imported

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arithmetic import make_backend, make_writer  # the v0.1 example's writer and backend

if TYPE_CHECKING:
    from collections.abc import Sequence

SMOKE = {"n_train": 16, "holdout": 4, "n_val": 8, "max_passes": 8, "gepa_metric_calls": 8, "max_tokens": 96, "batch_size": 8,
         "rl_steps": 2, "rl_prompts": 2, "rl_group": 4, "rl_max_tokens": 64, "rl_rollout_batch": 8, "rl_micro_batch": 4}
FULL = {"n_train": 200, "holdout": 0.25, "n_val": 300, "max_passes": 12, "gepa_metric_calls": None, "max_tokens": 512, "batch_size": 8,
        "rl_steps": 100, "rl_prompts": 32, "rl_group": 8, "rl_max_tokens": 192, "rl_rollout_batch": 16, "rl_micro_batch": 8}
# FULL fits an 8 GiB GPU in fp32 (the v0.1 GPU): Qwen3-0.6B's KV cache is about 229 KB per token in fp32, so 16 rows of a
# ~700-token GEPA prompt plus 192 new tokens take about 3.3 GB. On a 24 GB+ GPU raise --batch-size and --rl-rollout-batch.


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options not given take their `SMOKE` (with --smoke) or `FULL` value."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help=f"tiny sizes: {SMOKE}")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--writer-model", default=None, help="GEPA's reflection LM as a DSPy model string, or 'scripted' (offline)")
    ap.add_argument("--machines", default="calc_s4", help="'all' or a comma-separated list of machine names")
    ap.add_argument("--n-train", type=int, default=None, help="trainset size (practice + holdout); RL trains on the practice set")
    ap.add_argument("--holdout", type=float, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--digits", default="3,5")
    ap.add_argument("--ops", default="+-*/")
    ap.add_argument("--max-passes", type=int, default=None, help="scoring passes; the RL arms need 3 beyond baseline and pruning")
    ap.add_argument("--gepa-metric-calls", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="max new tokens per student call (evaluation)")
    ap.add_argument("--batch-size", type=int, default=None, help="rows decoded together in evaluation passes")
    ap.add_argument("--rl-steps", type=int, default=None, help="RL updates per arm")
    ap.add_argument("--rl-prompts", type=int, default=None, help="practice examples per update")
    ap.add_argument("--rl-group", type=int, default=None, help="completions per example (G)")
    ap.add_argument("--rl-max-tokens", type=int, default=None, help="max new tokens per rollout")
    ap.add_argument("--rl-rollout-batch", type=int, default=None, help="rows decoded together while sampling")
    ap.add_argument("--rl-micro-batch", type=int, default=None, help="rows per loss forward pass")
    ap.add_argument("--rl-lr", type=float, default=None, help="default: 1e-5 (LoRA)")
    ap.add_argument("--rl-mode", default="lora", choices=["lora", "decoder", "full"])
    ap.add_argument("--rl-rank", type=int, default=16)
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


def rl_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Return the RL settings for ImplantOptimizer (`dspy_implant.rl.grpo.RLConfig`)."""
    kw = {"prompts_per_step": args.rl_prompts, "group_size": args.rl_group, "max_tokens": args.rl_max_tokens, "rollout_batch": args.rl_rollout_batch,
          "micro_batch": args.rl_micro_batch, "mode": args.rl_mode, "lora_rank": args.rl_rank, "seed": args.seed}
    if args.rl_lr is not None:
        kw["lr"] = args.rl_lr
    return kw


def paired_line(name: str, p: dict[str, Any] | None) -> str:
    """Format one paired comparison as a printed line."""
    if not p:
        return f"{name}: not run (see the report's notes)"
    lo, hi = p["ci95"]
    return (f"{name}: {p['original']:.3f} -> {p['edited']:.3f}, gain {p['gain']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] "
            f"({'excludes' if lo > 0 or hi < 0 else 'includes'} 0); improved {p['improved']}, worsened {p['worsened']}")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Compile with RL on the host, print the paired results, write `summary.json` to the run folder and return the summary."""
    args = parse_args(argv)
    import dspy

    from dspy_implant import ImplantOptimizer
    from dspy_implant.arithmetic import make_splits, metric

    writer, writer_name = make_writer(args.writer_model)
    trainset, valset = make_splits(args.n_train, args.n_val, seed=args.seed, digits=args.digits, ops=tuple(args.ops))
    backend = make_backend(args)
    gepa_kwargs = {"max_metric_calls": args.gepa_metric_calls} if args.gepa_metric_calls else None
    optimizer = ImplantOptimizer(metric, writer_lm=writer, student_model=backend, machines=args.machines, max_passes=args.max_passes,
                                 holdout=args.holdout, run_dir=args.run_dir, seed=args.seed, gepa_kwargs=gepa_kwargs, freeze_host=False,
                                 rl_steps=args.rl_steps, rl_kwargs=rl_kwargs(args))
    compiled = optimizer.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)

    rep = compiled.implant_report
    fc, rl = rep["final_check"], rep["rl"]
    arms = {name: arm["summary"]["score"] for name, arm in fc.get("arms", {}).items()}
    summary = {
        "mode": "smoke" if args.smoke else "full", "student": args.model, "device": args.device, "writer": writer_name,
        "sizes": rep["splits"], "implants": rep["implants"], "rl": {k: rl[k] for k in ("config", "kept", "host_adapter", "notes")},
        "rl_runs": rl["runs"], "valset": {"original": fc["original"]["score"], "compiled": fc["compiled"]["score"], **arms},
        "vs_original": fc["paired"], "vs_rl_alone": rl["vs_rl_alone"], "chosen": fc["chosen"], "passes_used": rep["budget"]["passes_used"],
        "run_dir": rep["run_dir"],
    }
    print(f"\nvalset scores: {json.dumps({k: round(v, 3) for k, v in summary['valset'].items()})}")
    print(paired_line("compiled (RL + implants) vs original", fc["paired"]))
    print(paired_line("compiled (RL + implants) vs RL alone", rl["vs_rl_alone"]))
    print(f"implants kept: {rep['implants'] or 'none'}; trained host: {rl['host_adapter']}; run folder: {rep['run_dir']}")
    Path(rep["run_dir"], "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    main()
