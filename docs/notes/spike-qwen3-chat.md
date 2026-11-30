# Spike: micromachines on Qwen3-0.6B chat

Bead `dspy-implant-v01-library-implants-z3m.2`. This is a throwaway spike that reduces v0.1's risk before anything is built.
Its scripts are in `docs/notes/spike/`. Their outputs (JSON results, the solved veto vector, the build cache, the
GSM8K download and copies of the upstream scripts) go to `docs/notes/spike/out/`, which is gitignored.

## Answers in brief

1. **The chat model behaves like `-Base`.** Both `demo.py` checks pass on `Qwen/Qwen3-0.6B`: logits stay bit-identical
   until the first write and on text with no trigger. The implant writes the same exact digits on both hosts.
2. **All three formats fire** (`582 * 193 =`, `582 × 193 =`, `582*193=`) with `calc_s3`, as long as text, a space or a
   newline token comes before the expression. An expression that opens a ChatAdapter field is never read, because the
   header ends in the single token `' ]]\n'`. **Recommended default: `calc_s4` with the veto vector and the machine
   writing the space after `=`**: `attach(model, tok, machines=("calc_s4",), veto=v, zero_os=False)`, called
   `calc_s4+veto+os` below. It fires exactly where `calc_s3` does. Its `dotveto` also stops the model from appending
   `.0` to the number, which `calc_s3+veto` does in 18 of its 22 answers. Upstream's BBH setup, `calc_s4` with
   `zero_os=True`, never fires on `a*b=`.
3. **Baseline accuracy is 6/50 = 12%.** Without prompt changes, 44% of plain ChainOfThought completions already contain
   a trigger the calculator reads (42% on the question's own operands). In 21 of the 22, the model restates `A × B =`
   in its answer. With `calc_s4+veto+os` attached, accuracy is 27/50 = 54% under a strict integer match, and all 22 implant
   writes are correct. Paired against plain: 21 questions are right only with the implant, 0 only without it.
4. **This CPU decodes at 3.4 tokens/s at batch 1 and about 17 tokens/s at batch 8-32.** The implant costs 1-4%.
   CPU suits smoke runs only; full runs need a rented GPU.
5. **Families for `machines="all"`:** `calc` {calc_s4, calc_s3}, `sum` {sum_fn, sum_f, sum}, `expr` {expr_n, expr},
   plus `liesnat`, `boolnat`, `navnat`, `time_n`, `track_nat` and `logic_nat`, one family each. The default member of
   `calc` is `calc_s4`. `calc`, `calc_s` and `calc_s2` cannot be linked to Qwen3.

Implications for later beads:

- Bead .3/.5: cache the solved write directions, readers and veto vector on disk. They take about 10 minutes per
  calculator and 38 minutes for the veto on this CPU. Make `calc_s4` with the veto and `zero_os=False` the calculator
  default. `Attached.step` only reports the first machine's output, so recording which machine wrote needs per-net
  pending writes (`net.step` returns them).
- Bead .4: batching works as is ((B, 1, d) pending writes). Left padding needs care, because the implant reads pad-token
  embeddings.
- Bead .7/.8: the instruction GEPA evolves must put text before the expression (`Compute: A × B = ...`) and stop after
  the number. The metric must merge thousands groups written as `463, 628`. With the recommended calculator, the
  answer ends in `463628.` and never in `.0`, so bead .10's strict integer match works as specified, provided it
  compares the *last* integer in the answer field rather than the whole field: answers restate the expression
  (`964 × 494 = 477,  964 × 494 = 476216`), so stripping commas and whitespace from the whole field would score every
  implant answer wrong. The rule used here is `common.parse_number` plus the integer-literal check in `q3_rescore.py`.

## Setup

- Machine: Intel Xeon E5-2630 v4 (2016, 10 cores / 20 threads, AVX2, no AVX-512), 31 GB RAM, CPU only.
- Environment: the repo's `uv.lock` (Python 3.12.3, torch 2.8.0, transformers 4.56.2, dspy 3.5.0, dspy-wsp 0.2.0,
  micromachines at ce65d7f). The models run in fp32. `MKL_CBWR=COMPATIBLE` is set before torch is imported, as in
  micromachines `demo.py`.
- Models: `Qwen/Qwen3-0.6B` (chat) and `Qwen/Qwen3-0.6B-Base`, as the hub served them on 2026-11-29.
- Upstream scripts: `demo.py` and `scripts/solve_veto.py` from weight-space-micromachines at
  ce65d7f59257acccac7f9f301e521f498809e89c. They are not part of the installed package, so they are fetched into
  `docs/notes/spike/out/`:

```bash
R=https://raw.githubusercontent.com/ezerfernandes/weight-space-micromachines/ce65d7f59257acccac7f9f301e521f498809e89c
curl -sfL -o docs/notes/spike/out/demo.py $R/demo.py
curl -sfL -o docs/notes/spike/out/solve_veto.py $R/scripts/solve_veto.py
curl -sfL -o docs/notes/spike/out/gsm8k_train.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
```

## Q1. Does `attach(model, tok, machines=("calc_s3",))` work on the chat model as on `-Base`?

**Yes.** Both `demo.py` checks pass on `Qwen/Qwen3-0.6B` exactly as on `-Base`. The implant writes the same exact
digits on both hosts.

```bash
uv run python docs/notes/spike/out/demo.py --model Qwen/Qwen3-0.6B
uv run python docs/notes/spike/out/demo.py --model Qwen/Qwen3-0.6B-Base
```

| | Qwen3-0.6B (chat) | Qwen3-0.6B-Base |
|---|---|---|
| frozen model alone | `' 59283 * 914 = 5400000000.\n\n'` | `' 59283 * 914 = 54000022.\n\n'` |
| frozen model + implant | `' 59283 * 914 =[ ][5][4][1][8][4][6][6][2][ ] (5'` | `' 59283 * 914 =[ ][5][4][1][8][4][6][6][2][ ]59'` |
| 1. logits bit-identical before the first write | True (12 steps) | True (12 steps) |
| 2. no-trigger text: write all zero, logits bit-identical | True, True | True, True |
| `attach` time | 647 s | 613 s |
| total wall time | 670 s | 632 s |

(Implant-written tokens are in brackets. The exact product is 54184662.)

The circuit is the same on both hosts: 46,438 ReLU units and 2,355,185 nonzero weights.

**Cost finding:** one `attach()` of a single calculator takes about 10 minutes on this CPU. Almost all of it is
`make_out_dirs`, the write directions solved against the host: 621 s of a 628 s `attach` in the Q2 run. The reader
solve takes 2 s, and building the circuits takes a few seconds. `ImplantBackend` must therefore
cache each built machine (bead .3 already asks for an in-memory cache), and it should also cache the solved tensors on
disk, keyed by (host model and revision, machine name). Without that, every process start pays about 10 minutes per
machine set.

## Veto vector for the chat model

`calc_s4` needs the "no more digits" veto direction. So does `calc_s3` when it should end its number with the model's
own non-digit token instead of writing a space. I solved it against `Qwen/Qwen3-0.6B` (chat) with the upstream script,
unchanged:

```bash
uv run python docs/notes/spike/out/solve_veto.py --model Qwen/Qwen3-0.6B --out docs/notes/spike/out/veto_qwen3_chat.pt --train docs/notes/spike/out/gsm8k_train.jsonl
```

```
number endings 4752
model already avoids a digit at 93.1% of number endings
train: no digit 100.00% | own non-digit choice kept 99.47% | |v| rms 2.28
held-out: no digit 99.89% | own non-digit choice kept 98.84% | |v| rms 2.28
wall 2287.55s
```

It takes 38 minutes on this CPU. The vector is one `(1024,)` tensor per host, so v0.1 should solve it once per host and
revision and cache it on disk next to the built machines. Bead .5 owns veto handling.

## Q2. Does the calculator fire on the trigger formats in a ChainOfThought chat completion?

```bash
uv run python docs/notes/spike/q2_triggers.py --configs calc_s3,calc_s3+veto,calc_s4+veto > docs/notes/spike/out/q2.log 2>&1   # 1137 s
uv run python docs/notes/spike/q2_triggers.py --configs calc_s4+veto+os > docs/notes/spike/out/q2_s4os.log 2>&1              # 185 s
```

Setup: the real `dspy.ChainOfThought("question -> answer")` prompt (ChatAdapter, rendered with the Qwen3 chat template
and `enable_thinking=False`), followed by the forced assistant prefix `[[ ## reasoning ## ]]\n<context><a op b =>`.
Decoding is greedy for 16 new tokens. There are three formats, two contexts and two operand pairs (582 × 193 and
59283 × 914), and three calculator configs:

- `calc_s3`: the plain spec. The machine writes the space after `=` and ends the number with a space.
- `calc_s3+veto`: `attach(..., veto=v, veto_machines=("calc_s3",), zero_os=False)`. The machine writes the space after
  `=`, and the veto ends the number with the model's own non-digit choice. This is the GSM8K setup from upstream
  `run_gsm.py`.
- `calc_s4+veto`: `attach(..., machines=("calc_s4",), veto=v)`. The model writes the space after `=` itself, and the
  veto ends the number. This is the BBH setup.
- `calc_s4+veto+os`: `attach(..., machines=("calc_s4",), veto=v, zero_os=False)`. The machine writes the space after
  `=` itself, as `calc_s3` does, and keeps `calc_s4`'s `dotveto`: a period after a finished number vetoes digits
  instead of starting a fraction. I added this config after Q3 showed the `.0` problem; its Q2 run is
  `q2_triggers.py --configs calc_s4+veto+os`, logged in `out/q2_s4os.log`.

In "after text" context (`... We compute 582 * 193 =`), each implant-written token is in brackets:

| config | `582 * 193 =` / `582 × 193 =` | `582*193=` |
|---|---|---|
| `calc_s3` | `[ ][1][1][2][3][2][6][ ] [[ ## answer ## ]] 11` | `[ ][1][1][2][3][2][6][ ] [[ ## answer ## ]]` |
| `calc_s3+veto` | `[ ][1][1][2][3][2][6][\n\n][[ ## answer ## ]]\n112` | same as spaced |
| `calc_s4+veto` | ` [1][1][2][3][2][6][\n\n][[ ## answer ## ]]\n112` | **does not fire**: the model writes `582*(200-7)=...` with no space after `=`, so `calc_s4` never sees its OS symbol |
| `calc_s4+veto+os` | `[ ][1][1][2][3][2][6][\n\n][[ ## answer ## ]]\n112` | same as spaced |

59283 × 914 behaves the same way: every firing write was exactly `54184662`.

Summary over the 2 contexts × 2 pairs:

| config | `a * b =` fired / exact | `a × b =` fired / exact | `a*b=` fired / exact | bit-identical before first write |
|---|---|---|---|---|
| `calc_s3` | 3/4, 2/4 | 2/4, 2/4 | 3/4, 2/4 | 12/12 |
| `calc_s3+veto` | 3/4, 2/4 | 2/4, 2/4 | 3/4, 2/4 | 12/12 |
| `calc_s4+veto` | 2/4, 2/4 | 2/4, 2/4 | 0/4, 0/4 | 12/12 |
| `calc_s4+veto+os` | 3/4, 2/4 | 2/4, 2/4 | 3/4, 2/4 | 12/12 |

Findings:

1. **All three formats fire** for `calc_s3`, with or without the veto, once the expression starts after a space, `$`,
   or one of the newline tokens `\n`, `.\n`, `:\n`, `,\n`, ` \n`. Every write that fired on the forced trigger was
   exact. In 48 of 48 runs (4 configs × 12) the logits before the first write were bit-identical to the plain model
   under the chat template. `calc_s4+veto+os` gives the same fires and writes as `calc_s3+veto` on every case.
2. **The "line start" misses are a tokenization effect, not a format failure.** ChatAdapter's header
   `[[ ## reasoning ## ]]\n` tokenizes as `' ]]\n'`, one token that is none of the calculator's start symbols, so an
   expression that opens the reasoning field is never read. (`(` is not a start symbol either.) In the "fired, not
   exact" rows, the implant fired on an expression the model wrote itself later. One was a repeat of the trigger
   (`110, 582 * 193 =[ ]`) and the other was `582*100=[ ][5]`. The 16-token budget cut off both runs, so their
   exactness is untested. Consequence: the GEPA instruction (bead .7/.8) has to make the
   student put text before the expression, for example `Compute: 582 * 193 = ...` or a sentence. A cheap alternative is
   a spec variant whose start set also contains `' ]]\n'`. That is a new SPECS entry, not a code change, and bead .5
   can decide.
3. **The veto matters for DSPy.** Without it, `calc_s3` ends the number with a space and the model continues on the
   same line: `112326 [[ ## answer ## ]] 11`. With the veto, the model picks its own `\n\n` and the ChatAdapter
   structure stays intact: `112326\n\n[[ ## answer ## ]]\n112...`.
4. **`calc_s4` with `zero_os=True` waits for the model to write the space after `=`.** With the no-space format `a*b=`
   the model never does, so it fails that format entirely. `calc_s3` writes the space itself, and so does `calc_s4`
   with `zero_os=False`.

**Recommended default calculator variant: `calc_s4` with the veto and `zero_os=False`** (`calc_s4+veto+os`). On these
cases it matches `calc_s3+veto`: it fires on all three formats, writes exact digits, and hands control back with the
model's own non-digit token. Q3 shows why it wins: its `dotveto` stops the `.0` that `calc_s3+veto` lets the model
append. If no veto vector is available, plain `calc_s3` still fires and is exact, but it damages the ChatAdapter field
layout.

## Q3. With no prompt changes, how often does ChainOfThought write a trigger, and what is the baseline accuracy?

```bash
uv run python docs/notes/spike/q3_cot_baseline.py --configs plain,calc_s3+veto > docs/notes/spike/out/q3.log 2>&1   # 7403 s
uv run python docs/notes/spike/q3_cot_baseline.py --configs calc_s4+veto+os > docs/notes/spike/out/q3_s4os.log 2>&1  # 2310 s
uv run python docs/notes/spike/q3_rescore.py    # scores every out/q3*.log with common.parse_number -> out/q3_rescored.json
```

Setup: `dspy.ChainOfThought("question -> answer")` with ChatAdapter on dspy-wsp's `HFBackend` path (`Qwen/Qwen3-0.6B`,
fp32, `enable_thinking=False`). Decoding is a manual greedy loop at temperature 0 with `max_tokens=512`, which drives the
implant when one is attached. There are 50 questions `What is A × B?` with A and B uniform in 100..999 (`random.Random(0)`).
The answer is the last number in the answer field, after merging thousands separators such as `464, 880`. Scoring is
**lenient** (the last number equals A×B, so `463628.0` counts) and **strict** (it must also be an integer literal, the
"exact integer match" bead .10 specifies).

| run | lenient | strict | implant wrote | correct when it wrote | correct when silent | hit `max_tokens` |
|---|---|---|---|---|---|---|
| plain (no implant) | **6/50 = 12%** | 6/50 = 12% | n/a | n/a | 6/50 | 28/50 |
| `calc_s3+veto` | 27/50 = 54% | **9/50 = 18%** | 22/50 | 22/22 lenient, 4/22 strict | 5/28 | 7/50 |
| `calc_s4+veto+os` | 27/50 = 54% | **27/50 = 54%** | 22/50 | 22/22 | 5/28 | 7/50 |

Paired with plain by question (strict): `calc_s4+veto+os` is right on 21 questions that plain gets wrong, and plain is
right on 0 that it gets wrong. Both are right on 6, and neither on 23. Under lenient scoring, `calc_s3+veto` has the
same split. Both implant configs fire on exactly the same 22 questions.

**Trigger rate.** Teacher-forcing the 50 plain completions through the calculator shows a trigger the calculator reads in
**22/50 = 44%** of them. In 21/50 = 42% the trigger is the question's own `A × B =`. `calc_s3` and `calc_s4` give the
same two rates. Decoding with the implant attached gives the same number, 22/50 writes.

How the unprompted triggers happen:

- The writes land in the answer field. The model writes `[[ ## answer ## ]]\n964 × 494 = 477, ...`, and that first
  `A × B =` opens the field right after the `' ]]\n'` token, so the calculator cannot read it (Q2, finding 2). The model
  then writes a wrong partial number and often restates the expression after `, ` or `,  `. The calculator reads the
  restatement: `964 × 494 = 477,  964 × 494 = [476216]`. 21 of the 22 writes follow that pattern. The other one is
  `740 × 101 = 74000 + 740 = [74740]`. This is direct evidence for Q2's consequence: the GEPA instruction must make the
  answer field start with text, or put the computation in the reasoning field after some words.
- Without the implant, that restatement turns into a loop (`... = 477,  964 × 494 = 477,  ...`) until `max_tokens`. That
  is why 28/50 plain completions are cut off, against 7/50 with the implant. The loops also inflate the time per
  question (about 100 s plain, about 45 s with the implant).
- **`.0` with `calc_s3+veto`:** 18 of its 22 implant answers end in `.0` (`463628.0`). The veto covers only the one
  position after the last digit. The model picks `.` as its own non-digit there, and then writes `0` itself.
  `calc_s4`'s `dotveto` treats a period after a finished number as the end of a sentence and vetoes digits after it.
  With `calc_s4+veto+os`, the same 18 answers end in a plain `.` (`463628.`) and score under the strict metric. That is
  why `calc_s4+veto+os` is the recommended default. Neither bead .10's strict metric nor the prompt has to work around
  `.0`.

**Bit identity through DSPy.** On the 28 questions where the implant stayed silent, each implant config's answer and
output token count are identical to the plain run (28/28 for both configs). The frozen host is unchanged when no implant
fires, end to end through `dspy.ChainOfThought` and ChatAdapter.

What this means for v0.1: the baseline is weak, at 12%. The recommended calculator already lifts it to 54% under the
strict metric with no prompt optimization, entirely through accidental triggers. GEPA's job (bead .8) is to make the
trigger deliberate, with text before `A × B =`. The success criterion (a paired gain with a 95% CI excluding 0) looks
reachable.

Notes on the runs: the first full run crashed while dumping JSON (dspy returns `reasoning` as a `Reasoning` object; the
script now applies `str()`). Its summaries and all per-question lines, which include the full answers, survived in
`out/q3.log`. `q3_rescore.py` scores every `out/q3*.log` from those lines, so all three rows above use one parser. The
first scoring pass took the last integer and read `463628.0` as `0`; the table uses the fixed parser. The trigger rate
comes from the summary that the first run printed, because the plain completions' fire contexts and reasoning texts went
only into the lost JSON.

## Q4. CPU throughput for greedy decoding with the implant hooked

```bash
uv run python docs/notes/spike/q4_throughput.py   # --batches 1,8,32 --new 64; writes out/q4.json; 979 s
```

Each batch is B copies of the real ChainOfThought chat prompt (204 tokens) plus `[[ ## reasoning ## ]]\n`. The run
prefills, then makes 64 greedy decode steps with no early stop, in fp32 with torch's default 10 threads. One warm-up run
precedes each measurement, and nothing else ran on the CPU at the time.

| batch | implant | prefill (s) | decode (s) | decode tokens/s |
|---|---|---|---|---|
| 1 | none | 1.98 | 18.74 | 3.4 |
| 1 | `calc_s3` | 1.65 | 19.58 | 3.3 |
| 8 | none | 12.07 | 30.97 | 16.5 |
| 8 | `calc_s3` | 12.95 | 31.46 | 16.3 |
| 32 | none | 55.70 | 118.48 | 17.3 |
| 32 | `calc_s3` | 54.84 | 120.29 | 17.0 |

Findings:

1. **The implant is nearly free.** Its per-token `step` adds 1-4% to decode time at every batch size.
2. **This CPU is slow: 3.4 tokens/s at batch 1 and about 17 tokens/s at batch 8-32.** Throughput stops growing past
   batch 8, so batch 8 is the sweet spot here. Prefill runs at about 100-130 prompt tokens/s.
3. **Batching needs no reshaping.** `Attached.prime` returns the write as (B, T, d) and `Attached.step` as (B, 1, d),
   both of which broadcast onto the hidden state. Bead .4 still has to handle left padding, because the implant reads
   pad-token embeddings and its window and attention hop would see them.

### Q4b. Batched decoding in `ImplantBackend` (bead .4)

```bash
uv run python docs/notes/spike/q4b_batched.py   # --n 16 --max_tokens 64 --batches 4,8,16; writes out/q4b.json; 582 s
```

The run uses 16 real ChainOfThought chat prompts (`What is A × B?`), greedy, `max_tokens=64`, with `calc_s3` attached.
"sequential" calls `generate` 16 times with `batch_size=1`. "batched B" submits the 16 calls from B threads with
`batch_size=B`, so the backend decodes them in left-padded batches of B. Tokens/s counts generated tokens over wall
time, prefill included.

| run | wall (s) | generated tokens | tokens/s | speedup | output identical to sequential |
|---|---|---|---|---|---|
| sequential | 274.2 | 814 | 3.0 | 1.00 | n/a |
| batched 4 | 117.5 | 814 | 6.9 | 2.33 | yes |
| batched 8 | 90.1 | 814 | 9.0 | 3.04 | yes |
| batched 16 | 85.7 | 814 | 9.5 | 3.20 | yes |

**Batching gives about 3x on this CPU, and the gain flattens past batch 8**, as in Q4. It is below Q4's fixed-length
4.8x (16.5 vs 3.4 tokens/s), because rows here end at different lengths. A batch runs until its longest row finishes,
while finished rows count no tokens. Left padding also adds prefill work.

Bit identity: a raw Hugging Face check gave 16/16 identical greedy outputs against batch 1, at both batch 8 and batch
16 (16 mixed chat prompts, 32 new tokens, fp32 with `MKL_CBWR=COMPATIBLE`). So left padding with an attention mask does
not perturb the argmax on this host. The backend's slow tests check the same thing with implants attached
(`tests/test_batching_slow.py`: 16 mixed prompts, with and without calculator triggers, rows equal to batch 1 in
completion, token count and implant writes).

**What this means for pass sizes:** one ChainOfThought call on these questions produces about 50-130 tokens, or 512
when the answer loops (Q3). At batch 8 and 17 tokens/s, one evaluation of 50 examples takes roughly 5-25 minutes. A GEPA run that evaluates the
student a few hundred times is therefore days of CPU time. On CPU, v0.1 can only run smoke-sized passes, with a few
practice examples, a few holdout examples and short `max_tokens`. **Full runs (`max_passes=30`, a real valset) need a
rented GPU.** That matches the plan: build and smoke-test on CPU, run on a GPU later.

## Q5. Which `SPECS` names conflict? Machine families for `machines="all"`

```bash
uv run python docs/notes/spike/q5_families.py   # writes out/q5.json; 297 s
```

Method: whether a machine fires depends only on its reader and circuits, not on its write directions. So every spec is
linked to the Qwen3 tokenizer and its reader is solved, but `make_out_dirs` is skipped. Each machine then reads 17 probe
texts teacher-forced: 16 written in the machines' own trigger formats (taken from the circuit docstrings) and one with
no trigger. Two machines conflict when both fire at the same position of the same probe; families are
the connected components of that conflict graph.

**Linking on Qwen3:** 3 of the 16 specs cannot be attached at all.

| spec | result |
|---|---|
| `calc` | the reader cannot be solved: symbol `OS` (the tag token `<\|box_start\|>`) is not linearly separable from the rest of the vocabulary |
| `calc_s`, `calc_s2` | the spec lists symbol `CSN` in `syms` but gives it no text, so `make_reader` raises `KeyError` (only `calc_s3` adds `CSN`) |
| the other 13 | link and build. Reader solves take 1-8 s each, and circuit builds take under 5 s each, except `logic_nat` (203,503 ReLU units): 232 s in the logged run, 168 s in an earlier run under less CPU load |

**What fired** (probe index: output symbols at the firing positions; teacher-forced, so only the first write shows):

```
calc_s3    0: <OS>1; 1: <OS>1; 2: <OS>; 3: <OS>3; 4: <OS>5; 8: <OS>1; 15: <OS>96<OE>
calc_s4    0: <OS>1; 1: <OS>1; 2: <OS>; 3: <OS>3; 4: <OS>5; 8: <OS>1; 15: <OS>96<OE>
sum        5: 8; 6: 4; 7: 5
sum_f      5: <OS>8; 6: <OS>4; 7: <OS>5
sum_fn     5: <OS>8; 6: <OS>4; 7: <OS>5
expr       8: <OS>1; 9: <OS>4
expr_n     8: <OS>1; 9: <OS>4
liesnat    11: <W_T>            (' tells' on the web-of-lies sentence)
boolnat    10: <VT>             (' True' for 'A = not not True =')
navnat     12: <OPEN>           (' (' : starts the new '(X, Y), facing ...' state)
time_n     13: A                (the one free interval, 3pm to 9pm)
track_nat  14: C                (Alice ends with the green ball)
logic_nat  (no probe: needs a question in its closed 50-object vocabulary)
```

No machine fired on the no-trigger text (probe 16). The probes are listed in the script.

**Conflicting pairs:** `calc_s3|calc_s4`, `sum|sum_f|sum_fn` and `expr|expr_n` fire on every probe of their family. They
are variants of one machine and must never be attached together. Across families there is one overlap: `calc_*` and
`expr*` both fire on `A = 3 + 4 * 2 = ` (probe 8) and write the same first digit. Upstream designs the arithmetic
machines to split the work. `sum` "answers only where the calculator is silent", and `expr` fires only with a `*` plus
at least 3 numbers, a unary minus, or outer brackets, "so plain `a * b =` stays with the calculator". Two machines that
write the same token add along the same write direction, because write directions are solved per output token and
shared, so the token still wins. Agreeing overlaps are harmless. Upstream attaches `calc_s4`, `sum_fn` and `expr_n`
together in `BBH_MACHINES`.

**Untested risk for bead .5:** the agreement is shown only for the first written token, because probe 8 is
teacher-forced. Nothing checks that calc and expr agree on the remaining digits. Nothing checks how the calculator's
end-of-number write (the veto direction) combines with `expr_n`'s end write (`.\n`) at the same position either. If the
two machines ever write different tokens at one position, their two gain-1e4 writes add and the winner is undefined.
Bead .5 should either free-decode `A = 3 + 4 * 2 =` with both attached, or keep `expr` out of `"all"` whenever `calc`
is present.

The three letter machines (`time_n`, `track_nat`, `logic_nat`) all write at ` answer is (`. Each one checks its own
question structure (sightings with woke/closed hours, swaps equal to people, exactly one surviving ordering), so each
stays silent on the others' questions. On the tracking probe, `time_n` and `logic_nat` were silent.

**Recommended families for `machines="all"`** (one member per family; the first is the default). The grouping is by
lineage, because only variants of the same machine are true conflicts. **This overrides the script's computed
components.** `q5.log` puts `calc_s3, calc_s4, expr, expr_n` in one component, joined only by probe 8, where calc and
expr agree:

| family | members (default first) | notes |
|---|---|---|
| `calc` | `calc_s4`, `calc_s3` | default `calc_s4` with the veto and `zero_os=False` (Q2, Q3). `calc`, `calc_s` and `calc_s2` do not link on Qwen3, so leave them out of the registry |
| `sum` | `sum_fn`, `sum_f`, `sum` | `sum_fn` is the Qwen3 variant (ends the value with `.\n`) that upstream uses in BBH |
| `expr` | `expr_n`, `expr` | `expr_n` is the Qwen3 variant. It overlaps `calc` on probe 8, where the first token agrees; the rest is untested (see the risk above) |
| `lies` | `liesnat` | |
| `bool` | `boolnat` | |
| `nav` | `navnat` | |
| `time` | `time_n` | |
| `track` | `track_nat` | |
| `logic` | `logic_nat` | its build is slow (168-232 s) and it carries 203k ReLU units. Consider leaving it out of `"all"` for arithmetic tasks |

So `machines="all"` means 9 machines: `calc_s4`, `sum_fn`, `expr_n`, `liesnat`, `boolnat`, `navnat`, `time_n`,
`track_nat`, `logic_nat`. That is upstream's `BBH_MACHINES`, attached with `zero_os=False` for the calculator. Building all
nine solves write directions for the union of their output tokens, which makes `make_out_dirs` the dominant one-time
cost again (621 s for the calculator's 13 tokens). Bead .5 should cache the solved tensors on disk.
