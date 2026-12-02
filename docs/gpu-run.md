# Running dspy-implant v0.1 on a GPU machine

These steps verify the package on CUDA and produce v0.1's success result: on synthetic multi-digit arithmetic, the
compiled program beats the unoptimized one on the hidden valset, with a paired gain whose 95% CI excludes 0. The result
goes into `README.md` under `## Results`. Section 7 is the GSM-Hard run, which comes after arithmetic.

Everything on the dev box ran on CPU only (fp32, `MKL_CBWR=COMPATIBLE`). Nothing has run on CUDA yet, so step 3 matters.

## 1. Machine and setup

You need Linux with an NVIDIA GPU and a driver recent enough for the CUDA 12 wheels of torch 2.8. Qwen3-0.6B fits
on any GPU with 8 GB or more. You also need git, [uv](https://docs.astral.sh/uv/) and about 10 GB of free disk.

```bash
git clone git@github.com:ezerfernandes/dspy-implant.git
cd dspy-implant
uv sync --extra dev          # Python 3.12; the lock is Linux-only and the torch wheel includes CUDA
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0))"
```

The last line must print `True` and your GPU's name.

### Optional: copy the dev box's cache

The first time the calculator `calc_s4` is attached, the package solves two things against the host and caches them
in `~/.cache/dspy-implant` (or `$DSPY_IMPLANT_CACHE`):

- its write directions, which took about 10 minutes per machine on the dev CPU;
- its "veto" direction, a fit on GSM8K that took 40-60 minutes on the dev CPU and downloads GSM8K from GitHub once.

On a GPU both take minutes, so copying is optional. To reuse the dev box's results:

```bash
# on the dev box
tar czf dspy-implant-cache.tgz -C ~/.cache dspy-implant
# on the GPU machine
mkdir -p ~/.cache && tar xzf dspy-implant-cache.tgz -C ~/.cache
```

The cache is keyed by the host model, its revision and a fingerprint of its weights, so it is reused only for the same
`Qwen/Qwen3-0.6B` weights. If the machine has no internet access, copy the cache: the veto fit downloads GSM8K.

## 2. Writer LM key

The full run uses a real writer LM, GEPA's reflection LM. That costs money; see step 5 for an estimate. Put the key
in the environment, and never commit it (`.env` is gitignored):

```bash
export ANTHROPIC_API_KEY=sk-ant-...     # default writer: anthropic/claude-opus-5-5
# or another provider, e.g. export OPENAI_API_KEY=... and pass --writer-model openai/<model>
```

## 3. Tests on CUDA

```bash
uv run pytest -q                                                    # fast suite, no model (~1 min)
DSPY_IMPLANT_TEST_DEVICE=cuda uv run pytest -q --run-slow tests/    # slow suite on the GPU, Qwen3-0.6B in fp32
```

The slow suite downloads Qwen3-0.6B (about 1.2 GB) and, on a cold cache, solves the veto and write directions. Expect
these outcomes:

- `test_backend_slow.py`, `test_registry_slow.py`, `test_optimizer_slow.py`, `test_arithmetic_slow.py`: should pass.
  They check exact implant behavior, not GPU-vs-CPU bit equality.
- `test_batching_slow.py` checks that batched greedy decoding is token-identical to one-at-a-time decoding. On CPU fp32
  this held on every prompt. CUDA batched kernels are not guaranteed to match batch 1 in the last bits, so a near-tie can
  flip a token. A failure there is worth reporting, but it does not block the run. If it fails, run the experiment with
  `--batch-size 1`, or accept that batched runs are reproducible only for the same batch composition.

If a test fails with a device error (a tensor on `cpu` vs `cuda:0`), that is a bug. Please send the traceback.

## 4. Smoke run on the GPU (offline, no API calls)

```bash
uv run python examples/arithmetic.py --smoke --device cuda --writer-model scripted
```

This takes a few minutes. It prints the valset scores, the paired gain and the 95% CI, and writes a run folder under
`implant_runs/`. With only 8 val items the CI will usually include 0. This step only checks that everything runs.

## 5. The full run

```bash
uv run python examples/arithmetic.py --device cuda --batch-size 32 \
    --writer-model anthropic/claude-opus-5-5 --run-dir implant_runs/arith-full
```

The full-mode defaults:

| setting | value |
|---|---|
| trainset | 200 questions, 25% held out (150 practice, 50 holdout) |
| hidden valset | 300 questions, disjoint from the trainset |
| operands | 3 to 5 digits, with + − × ÷ |
| implants | `machines="all"`, the 9 default machines; the optimizer keeps only those that help |
| passes | `max_passes=30` |
| GEPA budget | the optimizer's default `max_metric_calls = 4 × (practice + holdout) = 800` |
| student | Qwen/Qwen3-0.6B, fp32, `max_tokens=512` per call |

Useful flags:

- `--machines calc_s4`: skips building the 8 other machines. Arithmetic only uses the calculator family, so this is
  faster.
- `--n-train`, `--n-val`, `--holdout`: change the sizes.
- `--gepa-metric-calls N`: change GEPA's budget.
- `--dtype bfloat16`: faster. The implant tests ran in fp32, so prefer fp32 for the reported result.
- `--seed`: a different draw of questions.

**Writer cost.** This is a rough estimate, not a measurement. GEPA makes one reflection call about every 3 student
calls, so with 800 metric calls expect up to a few hundred writer calls of about 5-15k input tokens each. At the Claude
Opus 5.5 list price in Anthropic's model pricing table as of November 2026 ($4 / $20 per million input / output tokens),
that is roughly $5-$20. Prices change, so check the provider's current pricing and watch its console during the run.
Lower `--gepa-metric-calls` to cap the cost.

**Time.** Unknown on your GPU. On the dev CPU, decoding ran at about 3 tokens/s one sequence at a time and about
9 tokens/s batched (docs/notes/spike-qwen3-chat.md, Q4/Q4b). A GPU should be one to two orders of magnitude faster.

## 6. Record the result

The run prints three lines like these:

```
valset (300 items): original 0.xxx -> compiled 0.xxx
paired gain +0.xxx, 95% CI [+0.xxx, +0.xxx] (excludes 0); improved N, worsened M
implants kept: [...]; writer: ...; run folder: ...
```

It also writes `<run folder>/summary.json`, with the same numbers plus sizes, passes used and GEPA calls, and
`<run folder>/report.json`, the full report: baseline, GEPA instructions, pruning, final check and manifest.

Then add the result to `README.md` under `## Results`:

- the date, the GPU, and the commit (`git rev-parse --short HEAD`);
- the writer model and the full command line;
- sizes: practice / holdout / hidden valset;
- the implants kept and the final instructions, from `report.json` → `instructions`;
- valset original vs compiled, the paired gain, the 95% CI, improved/worsened counts;
- whether the CI excludes 0. **v0.1 succeeds if it does.**

Keep the run folder: it holds the evidence (`final_check/original.jsonl`, `final_check/compiled.jsonl`). It is
gitignored, so archive it yourself.

Then close the follow-up bead that tracks this run (`br show` the "Full arithmetic run on GPU" bead, then
`br close <id> --reason="..."`, then `br sync --flush-only`), and commit `README.md` and `.beads/issues.jsonl`.

## 7. GSM-Hard (bead `dspy-implant-gsm-hard-example-e3c`)

The question: in the micromachines repo the calculator implant took Qwen3-0.6B-Base from 27% to 35% on GSM-Hard with an
8-shot prompt and no prompt optimization. What does ImplantOptimizer add on top? `examples/gsm_hard.py` compiles
`dspy.ChainOfThought("question -> answer")` on Qwen3-0.6B (chat, the project's host) with `calc_s4` in the pool. The
final check pairs the compiled program with the original one and with the implants-only arm (default prompt plus the
kept calculator). That arm is the closest setting here to micromachines' run: a calculator with no prompt optimization.
The host, prompt, machine and tolerance still differ (see the caveats below), so it does not reproduce 27% or 35%. The
second pair answers the question.

The data is `reasoning-machines/gsm-hard` (MIT, 1,319 rows, 1.1 MB). The first run downloads it once from
huggingface.co, at a pinned revision with a checked sha256, into `~/.cache/dspy-implant/gsm_hard_v2.jsonl`; copy that
file from the dev box if the GPU machine cannot reach the hub.

Check the plumbing offline first (no API calls; the scripted writer proposes one fixed calculator instruction):

```bash
uv run python examples/gsm_hard.py --smoke --writer-model scripted
```

On the dev CPU this took 21 min (8 practice, 4 holdout, 8 hidden questions). On its 4 holdout items the host scored 0 with and
without the calculator: the calculator fired on 2 of them and wrote exact results, but the host's own reasoning was
wrong. So pruning dropped `calc_s4`, the compiled program was the default prompt, and the run printed `no calculator
comparison: pruning kept no implant ...`. That checks the plumbing; at this size it says nothing about GSM-Hard.

Then the full run, with the writer LM as GEPA's reflection LM:

```bash
uv run python examples/gsm_hard.py --device cuda --batch-size 8 \
    --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/gsm-hard
```

- The defaults: 200 training questions (150 practice, 50 holdout) and 300 hidden ones, disjoint; pool `calc_s4`;
  `--max-passes 30`; GEPA's default budget (4 x 200 metric calls); 512 new tokens per student call.
- `--writer-model` takes `scripted`, `opencode-go/<model>` (examples/opencode_writer.py, with `OPENCODE_API_KEY`) or any
  DSPy model string with its key. A second run with `--writer-model scripted --run-dir implant_runs/gsm-hard-scripted`
  is the scripted-writer control, as for arithmetic.
- Cost: GEPA's reflection calls only (the arithmetic run: 17 calls, $0.02 of list price).
- Time: GSM-Hard completions are longer than arithmetic's. Expect about 2 hours on the RTX 3080 Laptop (the arithmetic
  run took 67 min).

The run prints:

```
valset (300 items): original ... -> compiled ...; paired gain ..., 95% CI [...]
calculator alone (default prompt + calc_s4) ... -> compiled ...; paired gain ..., 95% CI [...]
```

**What to record**, in the README's GSM-Hard results and when closing the human bead: `summary.json`'s
`valset_original`, `valset_implants_only`, `valset_compiled`, `vs_original` and `vs_implants_only` (gain, CI, improved,
worsened), `arms` (with `prompt_only`), `implants`, `fired_share`, `cut_share`, `failures`, `instructions`, plus the
writer, the wall time, the commit and the GPU. Check `failures.compiled.program_error` before trusting a run (see
Troubleshooting). If pruning dropped the calculator, the second line says so, and that is the result.

**Caveats to keep with the numbers:**
- They do not compare directly with micromachines' 27% → 35%. That run used Qwen3-0.6B-Base, an 8-shot text prompt,
  `calc_s3` with its veto, and the rule `|pred - gold| <= 1e-6 * max(1, |gold|)`. This one uses the chat model with
  DSPy's ChatAdapter, `calc_s4`, and a 2-decimal tolerance (`dspy_implant.gsm_hard.TOLERANCE`). So report the paired
  gains, not "+X over 35%". `--machines calc_s3` runs their machine, after a one-off write-direction solve.
- GSM-Hard's labels are noisy: each target is the dataset's `code` run on the changed numbers, and some of those
  programs are wrong. Noise lowers every arm alike, but it caps the scores.

## Troubleshooting

- **`No writer LM`**: pass `--writer-model`, or export the provider key.
- **CUDA out of memory**: lower `--batch-size`.
- **`!handles_.at(i) INTERNAL ASSERT FAILED` in the CUDA allocator**: with `expandable_segments:True`, an 8 GiB WSL
  GPU asserted mid-run and the harness scored the failed calls 0 (112 of 300 in one compiled arm); without it the
  default allocator can grow to the 8 GiB ceiling and page (decoding dropped about 4x in one run). Run without
  `expandable_segments`, release cached blocks when the pool grows (e.g. `torch.cuda.empty_cache()` between passes),
  and check `report.json` → `final_check.*.failures.program_error` before trusting a result.
- **The run crawls right after a cold veto fit**: on an 8 GiB GPU the in-process fit can leave the allocator holding
  ~8 GiB, and decoding then ran about 20x slower in our run (about 1 s per batched step, at 100% GPU utilization and
  low power draw). Let the fit finish, then rerun: the veto is cached and a fresh process decoded at full speed.
- **The veto fit fails to download GSM8K**: copy `~/.cache/dspy-implant` from the dev box (step 1), or allow access to
  raw.githubusercontent.com.
- **A cold cache is slow with `machines="all"`**: every machine solves its write directions once. Pass `--machines
  calc_s4` for a calculator-only run.
- **GEPA log**: `<run folder>/gepa/` holds GEPA's own state and candidate tree. `state.json` in the run folder shows the
  passes so far.
