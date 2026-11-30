# dspy-implant

`dspy-implant` is a [DSPy](https://dspy.ai) optimizer, `ImplantOptimizer`. It never edits the student model's weights.
It attaches **weight-space micromachines** ("implants") to a frozen small student LM, and it optimizes the program's prompt
so the student writes the triggers those implants read.

An implant is a compiled ReLU side network from
[weight-space-micromachines](https://github.com/ezerfernandes/weight-space-micromachines). It reads the host's token
embeddings and writes into the final residual stream, before the final norm and the LM head. A calculator implant, for
example, reads `582 * 193 =` in the student's own text and makes the student write the exact `112326`. When an implant
does not fire it adds exactly zero, so the host stays bit-identical to the original model.

v0.1 attaches implants from the library and optimizes the prompt with [GEPA](https://github.com/gepa-ai/gepa). A writer
LM, a strong model, serves as GEPA's reflection LM. The host stays frozen.

## Install

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ezerfernandes/dspy-implant.git
cd dspy-implant
uv sync --extra dev
```

The pins are `dspy-wsp==0.2.0` (which brings `dspy>=3.5,<3.6` and `gepa`), `micromachines` at commit `ce65d7f`,
`torch==2.8.*` and `transformers==4.56.*`. These are the versions the micromachines bit-identity claims were tested on.
The lock covers Linux only. On macOS arm64, dspy-wsp pulls in `mlx-lm`, which needs `transformers>=5.7` and conflicts
with the transformers pin. The PyPI torch wheel runs on CPU and on CUDA.

## A first run

```bash
uv run python examples/arithmetic.py --smoke --writer-model scripted
```

This compiles `dspy.ChainOfThought("question -> answer")` for synthetic multi-digit arithmetic with the calculator
implant. It uses Qwen/Qwen3-0.6B on CPU, 16 practice / 8 holdout / 8 hidden validation questions, and an offline
"scripted" writer that always proposes one fixed instruction, so it makes no API calls. It prints the validation scores
of the original and the compiled program, the paired gain and its 95% CI, and writes a run folder under
`implant_runs/`.

The first run downloads Qwen3-0.6B (about 1.2 GB) and solves two things once per host, both cached in
`~/.cache/dspy-implant` (or `$DSPY_IMPLANT_CACHE`): the calculator's write directions, about 10 minutes on a CPU, and its
end-of-number "veto" direction, a fit on GSM8K that takes 40-60 minutes on a CPU. On a warm cache, the smoke run takes
about 12 minutes on a 2016 10-core Xeon.

For a real run, pass a writer LM with its key in the environment, and run on a GPU (see `docs/gpu-run.md`):

```bash
export ANTHROPIC_API_KEY=...
uv run python examples/arithmetic.py --device cuda --writer-model anthropic/claude-opus-5-5
```

## Using it in your code

```python
import dspy

from dspy_implant import ImplantOptimizer, load_compiled
from dspy_implant.arithmetic import make_splits, metric, scripted_writer

trainset, valset = make_splits(24, 8, seed=0)  # "What is 582 × 193?" -> "112326", and so on

optimizer = ImplantOptimizer(
    metric,                                # metric(example, pred[, trace]) -> number | bool | dspy.Prediction(score=, feedback=)
    writer_lm=scripted_writer(),           # offline stand-in; for real use, e.g. dspy.LM("anthropic/claude-opus-5-5", max_tokens=16000)
    student_model="Qwen/Qwen3-0.6B",       # a Hugging Face id, or an ImplantBackend
    backend_kwargs={"max_tokens": 256},    # add "device": "cuda" on a GPU; the host loads in float32 by default
    machines=["calc_s4"],                  # or "all": one machine per family
    max_passes=3,
    holdout=8,
    gepa_kwargs={"max_metric_calls": 20},
)
compiled = optimizer.compile(dspy.ChainOfThought("question -> answer"), trainset=trainset, valset=valset)

print(compiled(question="What is 582 × 193?").answer)
print(compiled.implants, compiled.implant_report["final_check"]["paired"])  # the compiled arm is reported as "edited"

compiled.save("arithmetic.json")
again = load_compiled("arithmetic.json", dspy.ChainOfThought("question -> answer"))
```

## How `compile` uses the data

- **trainset** is split as WeightSpace splits it. `holdout` (a share below 1, or a count, optionally stratified by
  `holdout_key(example)`) moves items into a **holdout** set. The rest is the **practice** set.
- **valset** stays hidden. It is used once, at the end.

The algorithm, as `ImplantOptimizer.compile` runs it:

1. **Baseline.** Score the original program on the holdout with no implants.
2. **Attach the pool**, one machine per family (`machines`). A silent implant adds exactly zero, so attaching it costs
   nothing.
3. **GEPA** optimizes the program's instructions with the pool attached. It uses the practice set as GEPA's trainset,
   the holdout as its valset, and the writer LM as the reflection LM. Its metric is the user's metric wrapped with
   implant-aware feedback: which implants fired, where and what they wrote; when nothing fired, the trigger each
   attached machine reads; and whether the answer copied the implant's result.
4. **Prune** by leave-one-out on the holdout with the optimized prompt. Drop each implant whose removal does not lower the
   score, and keep at most `max_implants`, ranked by contribution. An implant that never fired is dropped without
   spending a pass, because removing a silent implant cannot change any output.
5. **Final check** on the hidden valset. This is a paired comparison of the original program (original prompt, no
   implants) against the compiled one, with the same seeds: the gain, its standard error and a 95% CI. If passes are
   left, it also runs a prompt-only arm and an implants-only arm. `fallback_if_worse=True` returns the original program
   when the gain is negative.

**Budget.** `max_passes` counts scoring passes (step 1, the pool and ablation passes of step 4, and the optional arms of
step 5). The final check itself is free. GEPA's metric calls have their own budget through `gepa_kwargs` (`auto`,
`max_full_evals` or `max_metric_calls`; the default is `max_metric_calls = 4 × (practice + holdout)`).

**Run folder** (`run_dir`, default `implant_runs/<timestamp>`):

| path | what it holds |
|---|---|
| `passes/kNNN.jsonl` | one record per item of scoring pass NNN: inputs, prediction, score, metric feedback, every LM call and the implants' writes |
| `selection.json` | the pruning decision |
| `gepa/` | GEPA's own log |
| `final_check/` | `original.jsonl`, `compiled.jsonl`, the arms, and `summary.json` |
| `report.json` | everything above, plus the budget and the manifest |
| `state.json` | budget, split ids and the pass index, updated after every pass |

## What you get back

`compile` returns an `ImplantProgram`. You call it like the student program. It always runs with DSPy's `ChatAdapter`,
which the implants' trigger formats were worked out for (DSPy 3.5's own default is `XMLAdapter`), and it attaches its
own implants when called.

- `compiled.implants`: the machines it kept.
- `compiled.implant_report`: the contents of `report.json`.
- `compiled.implant_manifest`: machines, host model id, revision and weight fingerprint, veto settings, adapter, and
  package versions.
- `compiled.save("program.json")` stores the optimized prompts, the host, its revision, the chat template settings, the
  implant names and the veto setting. `load_compiled(path, dspy.ChainOfThought(...), device="cuda")` rebuilds the
  backend and its implants deterministically from the micromachines code. A plain `program.load(path,
  allow_unsafe_lm_state=True)` also rebuilds them. Load only files you trust.

The student runs on `dspy_implant.ImplantBackend`, a subclass of dspy-wsp's `HFBackend`. The implants are driven inside
`model.generate` by forward hooks. Every LM call is recorded as an `ImplantCall` that lists the tokens the implants
wrote. With `batch_size > 1`, concurrent greedy calls decode together in left-padded batches, and each implant reads only
its own row's tokens.

## Machines

`machines="all"` attaches the default machine of every family. Variants within a family write on the same span and
their writes add, so at most one per family can be attached.

| family | default (other members) | what it does |
|---|---|---|
| calc | `calc_s4` (`calc_s3`) | `a op b =` → the exact result (+ − × ÷, signed decimals), with the solved end-of-number veto |
| sum | `sum_fn` (`sum_f`, `sum`) | signed integer sums with brackets |
| expr | `expr_n` (`expr`) | small expressions with precedence |
| lies, bool, nav, time, track, logic | `liesnat`, `boolnat`, `navnat`, `time_n`, `track_nat`, `logic_nat` | BBH-style web of lies, boolean expressions, navigation, temporal sequences, swap tracking, logical deduction |

`dspy_implant.trigger_text(name)` gives what the student must write to make a machine fire. The spike notes
(`docs/notes/spike-qwen3-chat.md`) explain the defaults and the trigger formats.

## Limits

- **CPU speed.** Qwen3-0.6B decodes at about 3 tokens/s one sequence at a time on the dev CPU, and about 9 tokens/s when
  batched. CPU runs are smoke-sized; full runs need a GPU (`docs/gpu-run.md`). On a cold cache, `machines="all"` also
  solves write directions for every machine (about 10 minutes each on that CPU) and builds `logic_nat` (about 4
  minutes), which takes hours on a CPU. A GPU does it in minutes.
- **Frozen host.** `freeze_host=False` (RL to strengthen the wiring between host and implants) is planned for v0.3.
- **Library machines only.** A writer LM that builds new machines is planned for v0.2.
- **Bit-identity** (silent implants, batched vs one-at-a-time decoding) is verified on CPU in fp32, which is the host's
  default dtype here. On CPU it also needs `MKL_CBWR=COMPATIBLE` set before torch is imported, because the PyPI torch
  wheel's MKL is not bitwise reproducible between calls otherwise. The tests and `examples/arithmetic.py` set it; set it
  in your own scripts too. On CUDA, batched kernels may differ from batch 1 in the last bits. bfloat16 is faster on a
  GPU but unverified for implants.
- **Triggers in DSPy fields.** An expression that opens a ChatAdapter output field is not read: the field header ends in
  the token `' ]]\n'`, which is not one of the calculator's start symbols. GEPA's feedback tells the writer to put words
  before it. In DSPy 3.5, ChainOfThought's reasoning field appears as `[[ ## plan ## ]]` in the prompt.
- **One implant set per backend.** Two compiled programs with different implant sets on one shared backend re-attach
  their implants on every call.
- **Linux only** (see Install).

## Results

**v0.1's success criterion is met.** On the full arithmetic run of 2026-11-30 the compiled program beat the
unoptimized one on the hidden valset, and the paired gain's 95% CI excludes 0:

```
valset (300 items): original 0.483 -> compiled 0.740
paired gain +0.257, 95% CI [+0.199, +0.314] (excludes 0); improved 87, worsened 10
implants kept: ['calc_s4']; writer: scripted
```

| | |
|---|---|
| date | 2026-11-30 |
| machine | NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB), driver 592.00 / CUDA 13.1, WSL2 Ubuntu 24.04, 16 CPU cores |
| commit | `acf05b6` |
| command | `uv run python examples/arithmetic.py --device cuda --batch-size 16 --machines calc_s4 --writer-model scripted --run-dir implant_runs/arith-full` |
| student | Qwen/Qwen3-0.6B, fp32, greedy, `max_tokens=512` |
| writer | `scripted` (offline; one fixed instruction, no API calls) |
| sizes | 150 practice / 50 holdout / 300 hidden valset |
| pool / kept | `calc_s4` / `calc_s4` (holdout 0.70 with it, 0.34 without it: contribution +0.36) |
| GEPA | `max_metric_calls=800`; 803 used, 10 candidates, best holdout 0.70 |
| passes | 5 (baseline, pool, ablation, prompt-only arm, implants-only arm) |
| CUDA tests | `DSPY_IMPLANT_TEST_DEVICE=cuda uv run pytest -q --run-slow tests/`: 186 passed, 6m44s, including `test_batching_slow` (batched greedy rows token-identical to one-at-a-time) |
| wall time | 67 min (16:38–17:45 UTC) with the model and implant caches warm; the run folder is `implant_runs/arith-full` |

The instruction the compiled program runs, from `report.json` → `instructions.predict`:

> Solve the arithmetic question. In the reasoning, write exactly one sentence of the form 'We compute A op B =' with the
> two numbers from the question and the operator written as + - * or /, and stop right after '=': a calculator writes
> the exact result there. Then copy that result, digits only (with a leading minus sign if negative), into the answer.

### Ablations on the hidden valset

| arm | score | paired gain vs original (95% CI) |
|---|---|---|
| original: default prompt, no implants | 0.483 | — |
| compiled: optimized prompt + `calc_s4` | 0.740 | +0.257 [+0.199, +0.314] |
| prompt only: optimized prompt, no implants | 0.400 | −0.083 [−0.120, −0.047] |
| implants only: default prompt + `calc_s4` | 0.540 | +0.057 [+0.030, +0.083] |

Neither part is enough alone. The prompt by itself is *worse* than the original: it tells the student to stop after
`=` and wait for a calculator that is not attached. The implant alone adds +0.06; together they add +0.26.

Where the calculator fired (230 of 300 items) accuracy was 0.843, against 0.478 for the original program on the same
items. Of the 36 fired-but-wrong items, 27 carry the exact gold value with a spurious leading minus in the answer
(`-5383940` for 5383940): the implant's writes are right and the student's copy step is wrong. Where no machine fired
(70 items) accuracy fell from 0.50 to 0.40, for the same reason as the prompt-only arm. By operator, original →
compiled (n): `+` 0.944 → 1.000 (72), `−` 0.847 → 0.871 (85), `×` 0.050 → 0.675 (80), `÷` 0.016 → 0.349 (63). The
calculator fires on every `×` item but only 59% of `−` and 49% of `÷` (a division's dividend is 6–10 digits, outside
its 3–5 digit operands), and where it fires `+` and `−` reach 1.000.

### Caveats

- **Scripted writer, not a writer LM.** No API key was available on the machine, so GEPA's reflection LM was the
  offline `scripted` writer, which proposes one fixed instruction. GEPA still spent its 800-call budget on it and
  accepted it (holdout 0.42 → 0.70), but the instructions are not a strong model's optimization. The run in
  `docs/gpu-run.md` §5 with a real writer LM is still pending (bead `dspy-implant-v01-library-implants-z3m.12`).
- **Calculator-only pool.** `--machines calc_s4` instead of the default `all`: arithmetic only reads the calculator
  family, and on this 8 GiB card the 9-machine pool decoded about 6x slower (14 vs 89 tokens/s at batch 8) while its
  `logic_nat` build peaked at 7.4 GiB. On this task the 8 other machines are silent anyway, and pruning drops silent
  machines without spending a pass.
- **Batch 16, not 32.** Memory headroom on an 8 GiB laptop GPU: batch 32 already reserved 4.0 GiB with 174-token
  prompts and 9-token completions, before the 512-token budget and four 300-item arms.

Preliminary CPU runs, with the scripted writer and tiny sets, before the GPU run:

| run | hidden valset | original → compiled | paired gain (95% CI) |
|---|---|---|---|
| multiplication only, 16/8/8, `calc_s4` (`tests/test_optimizer_slow.py`) | 8 | 0/8 → 8/8 | +1.00 [+1.00, +1.00] |
| `examples/arithmetic.py --smoke`, mixed + − × ÷ | 8 | 0.625 → 0.875 | +0.25 [−0.07, +0.57] |

## Development

```bash
uv run pytest -q                                                   # fast suite, no model download
uv run pytest -q --run-slow                                        # also the slow tests on Qwen3-0.6B (CPU by default)
DSPY_IMPLANT_TEST_DEVICE=cuda uv run pytest -q --run-slow tests/   # slow tests on a GPU
uv run ruff check .
```

The plan and its issues are tracked with [beads](https://github.com/Dicklesworthstone/beads_rust) in `.beads/`. See
`AGENTS.md`.

## Credits

- [dspy-wsp](https://github.com/cmpnd-ai/dspy-wsp): the `WeightSpace` optimizer this package is modeled on and reuses
  (backends, engines, budget, statistics, splits).
- [weight-space-micromachines](https://github.com/ezerfernandes/weight-space-micromachines): the implants, the
  circuits, and the veto solver ported in `dspy_implant/veto.py`.
- [GEPA](https://github.com/gepa-ai/gepa) and [DSPy](https://github.com/stanfordnlp/dspy): the prompt optimizer and the
  framework.
- *Sparks of Weight-Space Programming*, Takehi, Teoh, Zhang and Khattab, 2026.
- Qwen3 by the Qwen team; GSM8K by OpenAI (the veto's training texts).
