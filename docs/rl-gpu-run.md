# Running dspy-implant v0.3 (RL on the host) on a GPU machine

These steps produce v0.3's paired result: on synthetic multi-digit arithmetic, RL with the calculator attached beats RL
alone on the hidden valset, with a paired gain whose 95% CI excludes 0 (the v0.3 epic's success criterion). The
result goes into `README.md` under `## Results`.

What runs: `examples/rl_arithmetic.py` compiles `dspy.ChainOfThought("question -> answer")` as v0.1 does (baseline,
`calc_s4`, GEPA, pruning), then trains Qwen3-0.6B with Dr.GRPO and LoRA on the practice set twice, from the same base
host with the same prompt, data order and seeds: once with the calculator attached ("rl") and once without it
("rl_alone"). The final check scores both on the hidden valset, paired item by item. The design and its reasons are in
`docs/notes/rl-grpo-spike.md`; `src/dspy_implant/rl/` is the code.

The dev box is CPU-only: the code is tested there on a tiny model and on Qwen3-0.6B for single updates
(`tests/test_rl*.py`), but no RL run longer than a smoke run has happened yet.

## 1. Setup

As in `docs/gpu-run.md` section 1 (Linux, an NVIDIA GPU, uv), plus the `rl` extra, which adds `peft`:

```bash
git clone git@github.com:ezerfernandes/dspy-implant.git
cd dspy-implant
uv sync --extra dev --extra rl
uv run python -c "import torch, peft; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), peft.__version__)"
```

Copying the dev box's `~/.cache/dspy-implant` is optional, as in `docs/gpu-run.md`. LoRA leaves the host's final norm
and LM head untouched, so the calculator's cached write directions stay valid for the trained host. The trained host
keeps the veto it was trained with; section 5 says how to check it.

## 2. Check the RL code on CUDA (about 1 minute)

```bash
DSPY_IMPLANT_TEST_DEVICE=cuda uv run pytest -q --run-slow tests/test_rl_slow.py tests/test_rl_backend.py tests/test_rl_grpo.py tests/test_rl_compile.py
```

All tests must pass. `test_rl_slow.py` checks, on Qwen3-0.6B with `calc_s4`, that the tokens the calculator forces have
log-prob ≈ 0 in the loss forward (so RL does not distill them into the host) and that one LoRA update reloads from its
folder with the same cache keys.

## 3. A smoke run, to measure the GPU (about 5-10 minutes)

```bash
uv run python examples/rl_arithmetic.py --smoke --device cuda --writer-model scripted --run-dir implant_runs/rl-smoke
```

It prints the valset scores and both paired comparisons (the numbers mean nothing at this size). What matters is the
time per RL update, logged in `implant_runs/rl-smoke/rl/rl.jsonl` (`rollout_s`, `train_s` per update, for 2 prompts x
4 completions). From it, estimate a full update (32 prompts x 8 completions, `--rl-rollout-batch 16`) and pick
`--rl-steps` so that two arms fit your time budget:

    time per arm ≈ rl_steps × (rollout_s + train_s) of a full-size update

## 4. The paired run

```bash
uv run python examples/rl_arithmetic.py --device cuda --writer-model scripted --rl-steps 100 --run-dir implant_runs/rl-arith-1
```

| setting | value | flag |
|---|---|---|
| data | 200 train (150 practice / 50 holdout), 300 hidden valset, mixed `+ − × ÷`, 3-5 digit operands | `--n-train`, `--n-val` |
| pool | `calc_s4` | `--machines` |
| GEPA | scripted writer (no API calls), default budget | `--writer-model`, `--gepa-metric-calls` |
| RL | 100 updates per arm, 32 prompts × G 8, T 1.0, up to 192 new tokens, LoRA r 16 on q/k/v/o/gate/up/down, lr 1e-5, Dr.GRPO, no KL | `--rl-steps`, `--rl-prompts`, `--rl-group`, `--rl-max-tokens`, `--rl-rank`, `--rl-lr` |
| memory | evaluation batch 8, rollout batch 16, loss micro-batch 8: fits 8 GiB in fp32 | `--batch-size`, `--rl-rollout-batch`, `--rl-micro-batch` |
| passes | 12: baseline, pool, ablation, then the arms `rl_alone`, `frozen_host`, `rl_implants_off`, `prompt_only`, `implants_only` | `--max-passes` |

On a GPU with 24 GB or more, raise `--batch-size` (32) and `--rl-rollout-batch` (64) for speed. Every RL update is
logged as it happens in `rl/rl.jsonl` and `rl/rl_alone.jsonl`: reward, the share of groups without reward spread (no
gradient), rows trained, loss, gradient norm, completion length, truncation, fired share and writes per completion.

**Writer.** The scripted writer keeps the run free of API costs, and the comparison that matters here (RL + calculator
against RL alone) uses the same prompt in both arms. A real writer (`--writer-model ...`, as in v0.1's headline run)
would change the prompt both arms train on, not the comparison. Ask before a paid writer run.

## 5. What to send back

The run folder's `summary.json`, `report.json`, `rl/summary.json`, `rl/rl.jsonl`, `rl/rl_alone.jsonl` and
`final_check/summary.json`, plus the printed lines:

```
valset scores: {"original": ..., "compiled": ..., "rl_alone": ..., "frozen_host": ..., "rl_implants_off": ..., ...}
compiled (RL + implants) vs original: ...
compiled (RL + implants) vs RL alone: ..., 95% CI [..., ...] (excludes|includes 0)
```

The success criterion is the second paired line: its CI must exclude 0 with a positive gain. The other arms say where a
gain comes from: `frozen_host` is v0.1's compiled program (no RL), `rl_implants_off` is the RL host with the calculator
detached (how much the host leans on it).

Also check the veto. RL changes the residual stream the calculator's end-of-number veto reads, and the trained host
keeps the veto it was trained with. `rl/summary.json` → `veto` gives, on held-out GSM8K number endings (rows
2300-2400), `no_digit` (the veto makes a non-digit win) and `own_choice_kept` for the base host and for the RL host.
The RL host's `no_digit` should stay close to the base host's (1.0 on the dev box's checks).

The trained host is the LoRA adapter in `rl/host/rl/` (about 40 MB), with the veto it was trained with (`veto.pt`). The
compiled program records the folder, so `load_compiled(path, dspy.ChainOfThought("question -> answer"), device="cuda")`
rebuilds the host from the base model plus the adapter, and uses that veto instead of fitting a new one, as long as
the run folder stays where it is (or pass `host_adapter=<folder>` to `load_compiled`). The reloaded backend's
`host_key` names the trained host (it includes a digest of the adapter), while its write directions come from the
base host's cache, which LoRA leaves valid.

## Caveats

- **Check for program errors.** As in v0.1, a failed call scores 0: check `report.json` →
  `final_check.*.failures.program_error` before trusting a run.
- **CUDA allocator.** v0.1's 8 GiB run hit an allocator assertion with `expandable_segments:True`; use the default
  allocator. The RL loop releases cached blocks after every update.
- **fp32 only.** Implants are verified in fp32; bf16 is faster on a GPU but untested.
- **Seeds.** One run is one seed. The reference (micromachines `rl/`) saw up to 3.5 points between seeds at 300 updates;
  a second seed (`--seed 1`) shows how stable the gain is.
