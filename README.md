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
LM, a strong model, serves as GEPA's reflection LM. The host stays frozen. v0.2 lets that writer LM build a new machine
when no library machine fits; v0.3 unfreezes the host for RL (`freeze_host=False`). The measured results for all three
are under [Results](#results).

## Install

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ezerfernandes/dspy-implant.git
cd dspy-implant
uv sync --extra dev              # v0.1 and v0.2 (the writer phase needs bubblewrap at run time)
uv sync --extra dev --extra rl   # v0.3, which adds peft for LoRA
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

## RL on the host (v0.3)

`freeze_host=False` adds a step 4b to `compile`: after pruning, RL trains the host to use its implants. It needs the
`rl` extra (`uv sync --extra rl`, which adds `peft`).

```python
optimizer = ImplantOptimizer(metric, writer_lm=..., student_model="Qwen/Qwen3-0.6B", machines=["calc_s4"], max_passes=12,
                             freeze_host=False, rl_steps=100, rl_kwargs={"prompts_per_step": 32, "group_size": 8})
```

- **What trains.** Dr.GRPO (no KL, no std scaling) on the practice set, as in the micromachines `rl/` recipe. Rollouts
  and the loss run with the kept implants attached, so a token an implant forces gets ≈ 0 gradient and the host learns
  to use the implant rather than to imitate it. The default is LoRA (rank 16) on the attention and MLP projections:
  the final norm, the LM head and the embeddings stay untouched, so the implants' write directions stay valid.
  `rl_kwargs={"mode": "decoder"}` or `"full"` trains the weights themselves. RL changes the residual stream the
  calculator's end-of-number veto reads, so the trained host keeps the veto it was trained with, and
  `implant_report["rl"]["veto"]` measures that veto on the base and the RL host. `dspy_implant.rl.grpo.RLConfig` lists
  every setting.
- **What it is compared with.** A second RL run, "RL alone", starts from the same base host with the same prompt, data
  order and seeds but no implants. The final check adds it as an arm (plus `frozen_host`, the v0.1 result, and
  `rl_implants_off`), and `compiled.implant_report["rl"]["vs_rl_alone"]` is the paired gain of RL + implants over RL
  alone, with its 95% CI.
- **What you get back.** The compiled program runs on the trained host, which is saved in the run folder
  (`rl/host/rl/`, a LoRA adapter of about 40 MB) and recorded in the saved program, so `load_compiled` rebuilds it on
  top of the base model. `ImplantBackend(..., host_adapter=folder)` loads it directly.
- **Scope.** Single-predictor programs (the whole completion is the predictor's reply). The reward replays each
  sampled completion through the program and the metric, so it is parsed exactly as at inference.

RL needs a GPU: on the dev CPU one update of 8 short rollouts takes 3-6 minutes. `examples/rl_arithmetic.py` and
`docs/rl-gpu-run.md` run the paired comparison on arithmetic; `docs/notes/rl-grpo-spike.md` explains the design.

**Call gate.** `dspy_implant.gate` decides when an implant may fire, as the micromachines BBH call gate does for tool
calls. A linear probe reads the host's hidden state where an implant starts to write and blocks the write when the
probe scores it below 0. It is fit after compile, on the compiled program's own decodes of two kinds of item: practice
items, where the implant should fire, and items where no implant should fire. Attach it with
`ImplantBackend(gate=path)`; a saved program records it. `examples/gate_arithmetic.py` fits and checks it on
arithmetic. `docs/notes/gate.md` defines a false fire (a fire whose value is not the item's gold answer) and explains
the design. Fewer false fires is not the same as better answers. When the gate blocks the calculator on "Which is
larger, 85419 or 6428?", the arithmetic prompt still makes the host write the sum itself and answer with it, so in
the CPU smoke the number questions' score did not change. The check on the RL host is `docs/rl-gpu-run.md` section 6,
which still needs a GPU run.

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

A writer LM can also build a machine (v0.2): `ImplantOptimizer(..., allow_new_machines=True)` gives it a session after
pruning to build one for the failures that remain, and a machine joins the pool only after the verifier passes it
(exactness, silence, the reader on the whole vocabulary, the head's argmax and a size limit). The kernel is sandboxed
(`sandbox="auto"` needs bubblewrap); `docs/notes/writer-gpu-run.md` is the real-writer runbook. When a writer-built
machine is kept, the final check adds a `library_only` arm, step 4's program and library implants, and
`implant_report["writer"]["vs_library_only"]` pairs the compiled program with it: what the new machine adds.
`examples/writer_weekday.py` runs this on weekday arithmetic.

## Limits

- **CPU speed.** Qwen3-0.6B decodes at about 3 tokens/s one sequence at a time on the dev CPU, and about 9 tokens/s when
  batched. CPU runs are smoke-sized; full runs need a GPU (`docs/gpu-run.md`). On a cold cache, `machines="all"` also
  solves write directions for every machine (about 10 minutes each on that CPU) and builds `logic_nat` (about 4
  minutes), which takes hours on a CPU. A GPU does it in minutes.
- **RL on the host** (`freeze_host=False`, v0.3) needs the `rl` extra and a GPU for a real run; the 20-update paired
  result is in Results. One arm took 53 min on an 8 GiB card.
- **Writer-built machines** (v0.2) are sandboxed and verified; the real-writer weekday run is in Results
  (`weekday_v2`, `--machines calc_s4` because the 9-machine pool thrashed at the 8 GiB ceiling).
- **GSM-Hard** (`examples/gsm_hard.py`) needs a GPU for a real run (`docs/gpu-run.md` section 7). The CPU smoke is
  plumbing only, and its first run downloads the 1.1 MB dataset from the Hugging Face hub.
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
valset (300 items): original 0.483 -> compiled 0.970
paired gain +0.487, 95% CI [+0.430, +0.543] (excludes 0); improved 146, worsened 0
implants kept: ['calc_s4']; writer: opencode-go/deepseek-v4.1-flash
```

| | |
|---|---|
| date | 2026-11-30 |
| machine | NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB), driver 592.00 / CUDA 13.1, WSL2 Ubuntu 24.04, 16 CPU cores |
| commit | `acf05b6` |
| command | `OPENCODE_API_KEY=... uv run python examples/opencode_writer.py --device cuda --batch-size 8 --machines calc_s4 --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/arith-full-writer4` |
| student | Qwen/Qwen3-0.6B, fp32, greedy, `max_tokens=512` |
| writer | DeepSeek V4.1 Flash through OpenCode Go (an OpenAI-compatible gateway; `examples/opencode_writer.py` is the dspy engine) |
| sizes | 150 practice / 50 holdout / 300 hidden valset |
| pool / kept | `calc_s4` / `calc_s4` (holdout 0.96 with it, 0.34 without it: contribution +0.68) |
| GEPA | `max_metric_calls=800`; 821 used, 13 candidates, best holdout 0.96 |
| passes | 5 (baseline, pool, ablation, prompt-only arm, implants-only arm) |
| CUDA tests | `DSPY_IMPLANT_TEST_DEVICE=cuda uv run pytest -q --run-slow tests/`: 186 passed, 6m44s, including `test_batching_slow` (batched greedy rows token-identical to one-at-a-time) |
| wall time | 67 min (21:33–22:40 UTC); the writer made 17 calls, 19.6k input / 33.4k output tokens, $0.02 of list-price usage |
| run folder | `implant_runs/arith-full-writer4` |

`examples/opencode_writer.py` is the gateway runner this result used (committed after the run): it sends the user
agent and `x-opencode-session` header the Go plan asks of non-OpenCode clients, and takes the token from
`OPENCODE_API_KEY` (Console → Go → API key) or a file named by `OPENCODE_TOKEN_FILE`. Every other flag is
`examples/arithmetic.py`'s.

The instruction the compiled program runs, from `report.json` → `instructions.predict` (candidate 12 of 13, 1,998
characters):

~~~text
Solve the arithmetic `question` exactly by using the `calc_s4` calculator implant. Do not do the arithmetic yourself and do not answer from mental calculation. In your work field (`plan` if your output has it; otherwise `reasoning`), write a single calculator trigger expression of the form `a op b =`, using only calculator-supported operators: `+`, `-`, `*` (or `×`), and `/`. Always include the trailing `=`. Write the expression after a word and a space, a colon, or a newline so the arithmetic expression itself is not at the very start of the field. For example, write `We compute 28184920 / 4120 =` or `Compute 6357 * 707 =`; the implant will write the exact result after `=`. Stop the work field after the number the implant writes; do not add explanatory text after the result.

Normalize natural-language and symbolic operators before writing the trigger:
- `divided by`, `over`, or a Unicode division sign `÷` must be rewritten as `/`. Never use `÷` in the trigger; it does not fire. For example, for `28184920 ÷ 4120`, write `We compute 28184920 / 4120 =`, not `We compute 28184920 ÷ 4120 =`.
- `times` must be rewritten as `*` (or supported `×`); do not use the word `times` in the trigger.
- Any Unicode minus sign (`−`, `–`, `—`) must be rewritten as ASCII `-`.
- Use `+` for plus/addition, `-` for minus/subtraction, `*` for multiplication, and `/` for division.

After the implant fires, copy its exact result into the `answer` field. The `answer` field must contain only the integer (optionally with a leading minus sign if negative), with no expression, units, punctuation such as commas, decimal approximations, or extra text. For exact division, use the exact integer quotient the implant writes; never use decimal approximations, rounding, truncation, estimation, or mental arithmetic. Do not put the trigger expression in the `answer` field. If no calculator result appears, retry with supported symbols and a proper prefix; do not fall back to computing the answer yourself.
~~~

### Ablations on the hidden valset

| arm | score | paired gain vs original (95% CI) |
|---|---|---|
| original: default prompt, no implants | 0.483 | — |
| compiled: optimized prompt + `calc_s4` | 0.970 | +0.487 [+0.430, +0.543] |
| prompt only: optimized prompt, no implants | 0.367 | −0.117 [−0.159, −0.075] |
| implants only: default prompt + `calc_s4` | 0.540 | +0.057 [+0.030, +0.083] |

Again only the pair works: the writer's instruction without the calculator is *worse* than doing nothing, and the
calculator with the default prompt adds +0.06. The compiled program fired on 292 of 300 items (97.3%), cut 3
completions at `max_tokens`, and recorded no program errors. By operator, original → compiled (n): `+` 0.944 → 1.000
(72), `−` 0.847 → 1.000 (85), `×` 0.050 → 1.000 (80), `÷` 0.016 → 0.857 (63; the calculator fired on 55). Every `+`,
`−` and `×` item is now correct. Division's nine misses are eight items where the trigger did not fire — the student
opened the `answer` field with the expression, where the ChatAdapter header is not a start symbol — plus one where the
student wrote `*` for a `/` question and the calculator multiplied.

### Scripted-writer control

The same sizes, data, hardware and arms, with GEPA's reflection LM replaced by the offline `scripted` writer (one fixed
instruction, no API calls):

| | |
|---|---|
| valset (300 items) | 0.483 → 0.740 |
| paired gain (95% CI) | +0.257 [+0.199, +0.314]; improved 87, worsened 10 |
| fired share / holdout | 76.7% / 0.70 |

The writer LM closes the last gap: it raises the fired share from 77% to 97% — chiefly by moving the trigger into the
work field, normalizing `÷`/`×`/`−` to ASCII, and forbidding text after the number — and division from 0.349 to 0.857.
Nine of that run's 1,200 final-check items (0.75%) were lost to the CUDA allocator bug below and scored 0; the headline
is unaffected.

### Caveats

- **Writer model.** DeepSeek V4.1 Flash through OpenCode Go, not `docs/gpu-run.md`'s default Claude Opus 5.5, because
  that is the writer access this machine had. It is a real reflection LM: 17 calls, 19.6k input / 33.4k output tokens,
  $0.02 of list-price usage (~$0.014 of the Go allowance).
- **Calculator-only pool.** `--machines calc_s4` instead of the default `all`: arithmetic only reads the calculator
  family, and on this 8 GiB card the 9-machine pool decodes about 6x slower (14 vs 89 tokens/s at batch 8) while its
  `logic_nat` build peaks at 7.4 GiB. On this task the 8 other machines are silent anyway, and pruning drops silent
  machines without spending a pass.
- **Batch 8, not 32, and a CUDA allocator caveat.** An 8 GiB laptop GPU. With `expandable_segments:True`, PyTorch's
  CUDA allocator asserted mid-run and an aborted attempt scored 112 of 300 compiled items 0; with the default
  allocator the pool grew to the 8 GiB ceiling and decoding slowed about 4x, so this run used the default allocator and
  released cached blocks whenever the pool passed 5.5 GiB. A failed call is recorded as a program error and scored 0,
  so check `report.json` → `final_check.*.failures.program_error` before trusting a run.

Preliminary CPU runs, with the scripted writer and tiny sets, before the GPU runs:

| run | hidden valset | original → compiled | paired gain (95% CI) |
|---|---|---|---|
| multiplication only, 16/8/8, `calc_s4` (`tests/test_optimizer_slow.py`) | 8 | 0/8 → 8/8 | +1.00 [+1.00, +1.00] |
| `examples/arithmetic.py --smoke`, mixed + − × ÷ | 8 | 0.625 → 0.875 | +0.25 [−0.07, +0.57] |

### v0.2: writer-built machines (2026-12-01 and 12-02)

`docs/notes/writer-gpu-run.md`'s smoke. DeepSeek V4.1 Flash, given the weekday-arithmetic task and the practice items
Qwen3-0.6B failed, wrote a new machine in the sandboxed kernel, registered it and passed every gate. `weekday_add` is
36 ReLU units with 1,239 nonzero weights; it is exact on 66 cases (56 writes, 10 silent), reads every symbol exactly on
the host's whole vocabulary, wins the host's argmax (worst margin 16.6), and writes nothing on 300 neutral texts plus 72
with a symbol spliced in (14,863 tokens; logits bit-identical on 16). On the 16 practice items it scored 1.000 against
0.0625 for the previous best: paired +0.9375, 95% CI [0.8150, 1.0600]. The session used 51 writer turns, 38 Python runs
and 4 forward passes (33m42s, $0.19 of list price), and the machine travels with a compiled program as data.

That was the session on its own. The example task below runs a whole compile with a writer-built machine.

#### The example task: weekday arithmetic in a compiled program (`.6`)

`examples/writer_weekday.py` compiles `dspy.ChainOfThought("question -> answer")` on weekday questions with
`allow_new_machines=True`. The final check pairs the compiled program with the original one, and with step 4's result,
the library-only-plus-prompt program (`library_only`). v0.2's success criterion is the second pair: a positive gain
whose 95% CI excludes 0, with a writer-built machine in the compiled program.

##### The real run (`.8`)

```
uv run python examples/writer_weekday.py --device cuda --batch-size 8 --machines calc_s4 \
    --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/writer-weekday
```

DeepSeek V4.1 Flash built two weekday machines (`weekday_ans`, `weekday_v2`); both passed every gate, and the session
chose `weekday_v2_9f54dff4` (it reads `<day> <N>=` and writes the resulting weekday plus a period). The compiled
program fired on all 300 hidden items:

```
valset (300 items): original 0.163 -> compiled 0.983; paired gain +0.820, 95% CI [+0.776, +0.864] (excludes 0); improved 246, worsened 0
library only (step 4) 0.517 -> compiled 0.983; paired gain +0.467, 95% CI [+0.409, +0.525] (excludes 0); improved 142, worsened 2
```

| | |
|---|---|
| sizes | 48 practice / 16 holdout / 300 hidden valset |
| machine | NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB), WSL2 Ubuntu 24.04 |
| commit | `c14f266` |
| pool | `--machines calc_s4`; the 9-machine pool thrashed at the 8 GiB ceiling, and no library machine reads weekday triggers, so the library-only capability is unchanged |
| writer | 23 session calls, 526k input / 71k output tokens; 63 writer-engine calls in all, $0.18 of list price |
| passes / GEPA | 9 of 30; 260 then 130 metric calls |
| wall time | 2 h 04 min (10:43-12:47 UTC) |
| run folder | `implant_runs/writer-weekday` |

The prompt-only arm (the compiled prompt without the machine) scored 0.140 and implants-only 0.163, so the gain is the
machine, not the second GEPA's prompt search. No program errors; 5 compiled items were cut at `max_tokens` and scored 0.

The offline smoke below shows the plumbing with the scripted writer. It stands in for both of the writer's roles: it
proposes one fixed instruction to GEPA, and in the session it registers a weekday adder written by hand
(`dspy_implant.weekday.MACHINE`: 55 ReLU units, 664 nonzero weights, on `'<day> + <n> ='`), verifies it on the host and
chooses it. That machine passes every gate on Qwen3-0.6B (`tests/test_weekday_slow.py`: 179 exact cases, head margin
16.6, silent on 387 texts). So the smoke shows the plumbing, not a writer's result:

```
uv run python examples/writer_weekday.py --smoke --writer-model scripted     # CPU, 12 min on a warm cache
valset (8 items): original 0.125 -> compiled 0.625; paired gain +0.500, 95% CI [+0.130, +0.870] (excludes 0); improved 4, worsened 0
library only (step 4) 0.125 -> compiled 0.625; paired gain +0.500, 95% CI [+0.130, +0.870] (excludes 0); improved 4, worsened 0
OK: the compiled program uses the writer-built machine(s) ['weekday_add_072bbfe9']
```

| | |
|---|---|
| sizes | 8 practice / 4 holdout / 8 hidden valset, disjoint; pool `calc_s4` (it never fired, so step 4 kept no implant) |
| second pruning | holdout 0.75 with `weekday_add_072bbfe9`, 0.00 without it (contribution +0.75) |
| arms | prompt only 0.000 (the compiled prompt without the machine: the second GEPA adds nothing alone), implants only 0.125; the compiled program fired on 7 of 8 items |
| budget | 8 of 12 passes; GEPA 16 + 13 metric calls; no API calls |

The first write-direction solve for the seven day tokens took most of the 41 min of `tests/test_weekday_slow.py` on
the dev CPU; it is cached afterwards. With 8 hidden items the CI is wide. The metric takes the last day the answer
names, as the arithmetic metric takes the last number, because the host often restates the trigger in the answer
(`Wednesday + 34 = Tuesday`).

### v0.3: RL on the host (2026-12-01)

`docs/rl-gpu-run.md`'s paired run. The same compile as v0.1 (baseline, `calc_s4`, GEPA, pruning), then Dr.GRPO with
LoRA on the practice set, twice from the same base host with the same prompt, data order and seeds: once with the
calculator attached (`rl`) and once without it (`rl_alone`). Twenty updates per arm (the runbook allows choosing the
count to fit the GPU; 20 × ~2.6 min), 32 prompts × G 8, up to 192 new tokens, LoRA r 16 on q/k/v/o/gate/up/down,
lr 1e-5, no KL, scripted writer (no API calls).

```
valset scores: {"original": 0.483, "compiled": 0.943, "rl_alone": 0.503, "frozen_host": 0.740, "rl_implants_off": 0.437, "prompt_only": 0.400, "implants_only": 0.540}
compiled (RL + implants) vs original: 0.483 -> 0.943, gain +0.460, 95% CI [+0.404, +0.516] (excludes 0); improved 138, worsened 0
compiled (RL + implants) vs RL alone: 0.503 -> 0.943, gain +0.440, 95% CI [+0.384, +0.496] (excludes 0); improved 132, worsened 0
```

**v0.3's success criterion is met**: the second line's CI excludes 0 with a positive gain. RL is doing work of its
own, not only the calculator: with the same scripted prompt, the frozen host scores 0.740 and the RL host 0.943, and
the calculator fires on 94.3% of items against 76.7% for the frozen host. Within the `rl` arm the training reward rose
from 0.613 to 0.922 and the fired share from 0.70 to 0.90; `rl_alone` rose from 0.273 to 0.488.

| arm | valset | paired vs original (95% CI) |
|---|---|---|
| original: seed prompt, no implant | 0.483 | — |
| compiled: RL host + optimized prompt + `calc_s4` | **0.943** | **+0.460 [+0.404, +0.516]** |
| frozen_host: v0.1 compiled, no RL | 0.740 | +0.257 [+0.199, +0.314] |
| rl_alone: RL host, no implant | 0.503 | +0.020 [−0.006, +0.046] |
| rl_implants_off: RL host, calculator detached | 0.437 | −0.047 [−0.078, −0.015] |
| implants_only: seed prompt + `calc_s4` | 0.540 | +0.057 [+0.030, +0.083] |
| prompt_only: optimized prompt, no implant | 0.400 | −0.083 [−0.120, −0.047] |

`rl_implants_off` is the host leaning the other way: RL trained with the calculator attached writes the trigger even
when it is detached, which costs it on items where no answer follows. The pair is what wins.

The veto survives RL. On 1,683 held-out GSM8K number endings (rows 2300–2400), `rl/summary.json` → `veto` gives
`no_digit` 1.000 for both the base and the RL host, and `own_choice_kept` 0.9941 vs 0.9935.

No program errors in any arm. Five completions in the compiled arm (21 in the original) were cut at `max_tokens`;
two of those cuts failed to parse and scored 0, as did a handful in the other arms (≤1%).

```
uv run python examples/rl_arithmetic.py --device cuda --writer-model scripted --rl-steps 20 --run-dir implant_runs/rl-arith-1
```

Commit `2980ba3`, RTX 3080 Laptop 8 GiB (WSL2), 4 h 20 min wall (13:14–17:34 UTC), the RL arms 52.8 min each. The
trained host is the LoRA adapter in `implant_runs/rl-arith-1/rl/host/rl/`. One seed; the runbook notes up to 3.5
points between seeds at 300 updates in the reference, so a second seed (`--seed 1`) would show how stable the 20-update
gain is.

### GSM-Hard: calculator alone vs compiled (2026-12-02)

In the micromachines repo the calculator implant took Qwen3-0.6B-Base from 27% to 35% on GSM-Hard with no prompt
optimization. `examples/gsm_hard.py` measures what ImplantOptimizer adds on top of the calculator. It compiles
`dspy.ChainOfThought("question -> answer")` on GSM-Hard (`dspy_implant.gsm_hard`: 1,319 questions, a seeded disjoint
split) with `calc_s4` in the pool. The final check pairs the compiled program with the original program and with the
implants-only arm (the default prompt plus the kept calculator), and that second pair is the answer.

```
uv run python examples/gsm_hard.py --device cuda --batch-size 4 --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/gsm-hard
```

```
valset (300 items): original 0.073 -> compiled 0.150; paired gain +0.077, 95% CI [+0.035, +0.119] (excludes 0); improved 33, worsened 10
calculator alone (default prompt + calc_s4) 0.107 -> compiled 0.150; paired gain +0.043, 95% CI [-0.000, +0.087] (includes 0); improved 29, worsened 16
```

| | |
|---|---|
| sizes | 150 practice / 50 holdout / 300 hidden valset |
| machine | NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB), WSL2 Ubuntu 24.04 |
| commit | `c14f266` |
| pool | `calc_s4`, kept; it fired on 57.7% of items |
| writer | DeepSeek V4.1 Flash, 51 reflection calls, $0.14 of list price |
| GEPA / passes | 804 metric calls (the 4 x 200 budget); 5 passes |
| batch | 4; batch 8 pinned the 8 GiB card at the ceiling (~52 s/rollout) |
| wall time | 2 h 18 min (17:10-19:28 UTC) |
| run folder | `implant_runs/gsm-hard` |

**What it says.** The compiled program beats the unoptimized one by +0.077 with a CI that excludes 0. But the question
this run exists to answer — what prompt optimization adds on top of the calculator — is +0.043, and its CI just
includes 0. The prompt-only arm (0.127) is most of the compiled score, and the calculator adds about +0.023 over that
prompt alone (raw difference; the summary has no paired CI for that pair). On GSM-Hard, the prompt is the bigger lever;
the calculator's contribution over the prompt is small at this scale. No program errors; 1 compiled item was cut at
`max_tokens` (10 in prompt-only).

Two things keep these numbers apart from micromachines' 27% → 35%. The host and prompt differ: the chat model with
DSPy's ChatAdapter and `calc_s4`, against Base with an 8-shot text prompt and `calc_s3`. And the metric differs: the
last number in the answer within 0.005 of the target, against `|pred - gold| <= 1e-6 * max(1, |gold|)`. GSM-Hard's
targets are also noisy, since each comes from the dataset's `code` run on the changed numbers. The CPU smoke
(`--smoke`, 8/4/8) checks the plumbing only: 0.250 → 0.250, and pruning drops `calc_s4` because it never fired on the
4 holdout items.

## Development

The RL tests need the `rl` extra: `uv sync --extra dev --extra rl`.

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
