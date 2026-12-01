# Spike: GRPO with implants attached, on arithmetic

Bead `dspy-implant-v03-rl-wiring-p1v.1`. This is a throwaway spike that de-risks v0.3 (`freeze_host=False`: RL on the
host so it learns to use its implants) before `.2` builds the RL phase into `compile`. It compares TRL's
`GRPOTrainer`, running on ImplantBackend's hooks, with the RL engine in micromachines `rl/`. It also covers keeping the
implant hook active during rollouts and training, LoRA against a full fine-tune, and CPU against GPU.

The scripts are in `docs/notes/rl/`, kept as they ran. Their JSON results are in `docs/notes/rl/out/`. The
micromachines part comes from reading its code and released results at the pinned commit `ce65d7f`, because that engine
needs CUDA and Triton.

## Answers in brief

1. **The implant hook stays active on TRL's rollout and loss paths without patching TRL** (S1).
   - **Rollouts.** TRL's left-padded `model.generate` produces the same text and the same implant writes as
     `ImplantBackend.generate_batch`.
   - **Loss forward.** TRL's fused-LM-head forward runs the backbone, so both ImplantSet hooks fire. Tokens the
     calculator forces get log-prob ≈ 0 (min −5.8e-7), against a mean of −0.33 (min −5.3) with the hook detached.
     They therefore get ≈ 0 gradient, exactly like the training write in micromachines `train2.py`.
   - **Positions without a write** are bit-identical with and without the hook.
   - **OE (the veto) is a direction, not a token.** Its position stays a policy token, so RL trains the host's
     end-of-number behaviour.
   - **The one gap is padding.** Outside ImplantBackend's own batched generation, nothing tells a machine where a padded
     row starts. The spike fixes it with a pre-hook that takes row starts from `attention_mask`. For `calc_s4`, left
     pads turned out harmless even without the fix.
2. **CPU is for smoke and unit tests only** (S2).
   - A tiny `GRPOTrainer` run (LoRA, 2 prompts × G 4, 3 steps) works end to end on CPU with `calc_s4` attached.
   - It took 3.3-5.6 minutes per update of 8 short rollouts on 8 contended threads, with a 7.1 GB peak.
   - The reference recipe would take about a day per update here. RL runs need a GPU.
3. **Use LoRA, not a full fine-tune** (S3).
   - LoRA leaves the embeddings (the readers' input and the tied LM head) and the final norm untouched. The cached
     write directions and veto stay valid, and the deliverable is a 10M-parameter adapter.
   - A full fine-tune changes the host fingerprint after one step, which invalidates those caches on reload. It peaks at
     11.2 GB on CPU and does not fit the README's 8 GiB GPU in fp32.
   - The calculator itself stays exact under either.
4. **TRL against the micromachines engine.**
   - The micromachines engine samples 19.8k tokens/s with the implant on an H100, against 288 tokens/s for HF
     `generate` on an A100 (different GPUs and batch sizes). But it is CUDA- and Triton-only, hard-coded to
     Qwen3-0.6B-Base with an 8-shot prefix, and ported only for `calc_s4` and the rethink circuit. It cannot serve DSPy
     programs or the registry's machines without a large port.
   - TRL can serve them, but its own speed path (vLLM) cannot run implants. Its rollouts are therefore the same HF
     `generate` that a hand-rolled loop would call.
   - Take the recipe from micromachines: full or LoRA host, Dr.GRPO, no KL, G 8, T 1.0, and the training write. Do not
     take its engine.
5. **Dependencies.** Adding `trl` would downgrade `fsspec` (2026.9.0 → 2026.6.0, through `datasets`) in the shared lock.
   `peft` alone adds no downgrade.

## Recommendation

**For `.2`, build a small in-house GRPO loop in `src/dspy_implant/rl/`, with LoRA through `peft`. Keep TRL as a
validated alternative. The human decides, because TRL is blocked on the fsspec downgrade.**

Why an in-house loop rather than TRL:

- **No speed difference.** With implants, TRL's rollouts are plain HF `model.generate`, the same call an in-house loop
  would make. Its fast path, vLLM, cannot step implants inside its decode loop.
- **Fewer dependencies.** TRL brings `trl`, `accelerate`, `datasets`, a 3,600-line trainer that is still changing
  quickly (1.x), and the fsspec downgrade. The in-house loop needs `peft` only, which resolves clean, or nothing extra
  for a full fine-tune.
- **The loss is small.** With `beta=0` and one optimizer step per rollout batch, the Dr.GRPO loss is a few lines (S3's
  training step is exactly that). The reference is itself a hand-rolled step, about 40 lines of loss code in
  `train2.py`.
- **An in-house loop can use ImplantBackend's own batched path for rollouts.**
  - That path already reads each row from its first real token.
  - It also records which tokens each implant wrote. That gives calls and writes per answer, fired share and
    calculator exactness during training, which the reference logs too.
  - Loss rows can be right-padded only (prompt + completion + pad). There a machine reads from the row's first token,
    so the loss forward needs no row starts at all.
- **What TRL would add is not needed here.** It brings loss variants, multi-GPU through accelerate and logging. None of
  that matters for a 0.6B host on one GPU.

If the human prefers TRL (after accepting the fsspec downgrade, or once `datasets` lifts its cap), it works as S1 and
S2 show. The spike's row-start hook then has to become public (item 4 below).

What `.2` needs either way:

1. **LoRA by default** on q/k/v/o/gate/up/down, saved as an adapter next to the program.
   - On load, the backend loads the base host plus the adapter and merges it. The fingerprint is unchanged, so nothing
     is re-solved.
   - Offer `full` and `decoder` as an `rl_kwargs` option, because the reference result was obtained with a full
     fine-tune at lr 1e-6. A full fine-tune must key the write-direction and veto caches to the base host, or accept a
     re-solve on reload.
   - Thinking Machines' "LoRA Without Regret" (2025) reports LoRA matching full fine-tuning for policy-gradient RL, with
     a learning rate about 10 times higher. Start LoRA near 1e-5.
2. **Keep the implants attached in the loss forward.** Do not detach them or mask their tokens. Forced tokens then get
   ≈ 0 gradient by themselves, and OE positions, which are the host's own choices, still train.
3. **A batched sampling entry point.** `ImplantBackend.generate` runs sampled calls one at a time. `_generate_rows`
   already decodes many left-padded rows with one sampling config and records the writes. `.2` needs a public method
   for "G samples for each of these prompts", either in a v0.3-owned subclass in `rl/` or as a reserved, announced edit
   to `backend.py`. Exactness logging should map write offsets through the generated ids. The spike re-tokenizes the
   decoded text (`common.exactness`), which is not guaranteed to round-trip, though it did on every run here.
4. **Row starts as public API**, if anything other than ImplantBackend calls the model with left padding (TRL, a custom
   generate). The spike sets the private `ImplantSet._row_lens`. Production code needs an `ImplantSet` argument for row
   starts or the mask, either as an edit to the shared `implants.py` or in a v0.3-owned subclass. The row starts must be
   passed per call and must not outlive it. The spike's hook leaves `_row_lens` set after a pass, so a later
   prompt-length forward outside `recording()` without the hook (ImplantBackend's own `teacher_forced` or
   `pooled_activations`) would reuse stale lengths, and with another batch size slice the wrong rows. The spike scripts
   are safe because the hook sets or resets the lengths on every pass.
5. **Prompts and reward come from the program itself.**
   - The prompt is the predictor's call as `BackendEngine.complete` renders it.
   - The reward replays the sampled completion through the program and applies the user's metric, so parsing matches
     inference.
   - This covers single-predictor programs such as ChainOfThought exactly. Multi-predictor programs would need
     trajectory-level credit assignment, which is out of scope for v0.3.
6. **The paired result runs on a GPU.**
   - The human runs it from `docs/rl-gpu-run.md`.
   - The "RL alone" arm is a second RL run with the implants detached, so a paired result costs two runs.
   - Start the runbook with a throughput benchmark: ImplantBackend's large-batch speed on a GPU was not measured here.
7. **Watch the reward signal.** With small G, many groups have zero reward spread and carry no gradient (2 of 3 steps
   in S2). Use the reference's G 8 and many prompts per update, and log the fraction of groups with zero spread.

`.3` (the call gate) is unaffected. An in-house loop makes it easier to read hidden states during rollouts.

## Setup

- Machine: the dev box (Intel Xeon E5-2630 v4, 2016, 10 cores / 20 threads, AVX2, 31 GB, no GPU). The v0.2 team was
  running its own jobs at the same time, with a load average of about 11. Every spike process used 8 threads
  (`OMP_NUM_THREADS=8`, `torch.set_num_threads(8)`) and a 12 GB RSS watchdog. Wall times are therefore upper bounds for
  this CPU.
- Host: `Qwen/Qwen3-0.6B` (chat, thinking off) in fp32 on an `ImplantBackend`, with `calc_s4` and its cached veto, as
  v0.1 compiles it. `MKL_CBWR=COMPATIBLE` is set.
- Program: `dspy.ChainOfThought("question -> answer")` with ChatAdapter and v0.1's scripted instruction (the offline
  writer's one fixed instruction, `arithmetic.SCRIPTED_INSTRUCTION`). The prompt is the one the program actually sends:
  260-265 tokens, rendered by dspy-wsp's `BackendEngine.complete` on a capturing engine. s1(c) checks it against a real
  program call.
- Reward: the completion is replayed as the predictor's reply through the program itself, and then
  `arithmetic.metric` scores it. Parsing is therefore exactly what inference does (DSPy 3.5 renders ChainOfThought's
  `reasoning` as `[[ ## plan ## ]]`, and the JSONAdapter fallback still applies). An unparseable completion scores 0.
- **Environment.** `trl` and `peft` are not project dependencies, and adding `trl` would downgrade a shared package (see
  "Dependencies" below). The spike therefore runs in a separate venv outside the repo. It uses the project's exact pins
  (`uv pip freeze` of `.venv`) plus `trl==1.19.0` and `peft==0.22.0`, which resolve against torch 2.8.0 and
  transformers 4.56.2:

```bash
RLVENV=/tmp/rlvenv   # anywhere outside the repo
uv pip freeze --python .venv/bin/python | grep -v -E '^(-e |dspy-implant|fsspec)' > /tmp/base-constraints.txt
uv venv $RLVENV --python 3.12
uv pip install --python $RLVENV/bin/python -r /tmp/base-constraints.txt trl==1.19.0 peft==0.22.0
PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s1_hooks.py
PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s2_trl_tiny.py
for m in lora full decoder; do PYTHONPATH=src $RLVENV/bin/python docs/notes/rl/s3_lora_vs_full.py --mode $m; done
```

## S1: the implant hook on TRL's two paths

`s1_hooks.py`, 4 arithmetic questions, greedy, up to 64 new tokens, no training.

TRL calls the Hugging Face model directly in two places: `model.generate` for rollouts (left-padded prompts), and a
forward pass with its fused LM head for the loss. The fused head is `add_fused_lm_head`, called as
`model(input_ids, attention_mask, labels, fused_lm_head=True)`. It runs the backbone `model.model`, so both of
ImplantSet's pre-hooks fire: on the decoder (`_drive`, which reads the token ids) and on the final norm (`_add`, which
adds the write). Every pass that TRL makes in either place has `input_ids` and at most one new token after the cache, so
neither of `_drive`'s errors (`inputs_embeds`, several new tokens) can trigger.

What ImplantBackend does not do for TRL is padding. Its own batched generation tells each machine where a row's real
tokens start (`recording(prompt_len, row_lens)`). Outside `recording`, a machine reads the whole padded row, left pads
included. In TRL's loss rows (left-padded prompt + completion + right pad) that is the same situation. The spike's
`MaskAwareImplants` adds a pre-hook in front of `_drive` that sets the row starts from `attention_mask`
(`seq_len - argmax(mask)`, the first real token). It does not use the mask sum: with right padding the mask sum would
shift every write. Right pads after the completion need no care, because a machine is a causal scan and cannot change
the writes before them.

| check | result |
|---|---|
| (c) captured prompt = the prompt a real program call sends | yes |
| (c) TRL's tokenization of the prompt string = ImplantBackend's (`add_special_tokens=False`) | yes (Qwen adds no BOS) |
| (a) TRL-style `model.generate`, mask-aware hook, vs `ImplantBackend.generate_batch` | same text 4/4, same implant writes 4/4 (0, 8, 6, 6 writes) |
| (a) the same, raw ImplantSet (reads the left pads) | same text 4/4, same writes 4/4 |
| (b) TRL loss forward, forced writes (digits, OS; n = 16): log-prob with the hook on | min −5.8e-7 (≈ 0) |
| (b) the same tokens with the implants detached | mean −0.33, min −5.27 |
| (b) veto writes (OE, n = 4): on / off | −0.44 / −0.39, −0.09 / −0.12, −0.58 / −0.57, −0.28 / −0.28 |
| (b) positions without a write: on vs off | identical (max abs diff 0.0) |
| (b) mask-aware vs raw | identical (0.0) |
| (b) padded batch row vs the same row alone, unpadded | max abs diff ≤ 2.7e-5 over all completion tokens (padding numerics); not bit-equal at fired positions either, at fp-noise level (`fired_on_vs_unpadded: false` in the JSON) |
| decode, batch 4 (`model.generate` with implants) | 159 tokens in 28.6 s, 5.6 tokens/s |
| TRL loss forward, no grad, 4 rows × 313 tokens | 15.8 s |

Reading the table:

- **The hook stays live on both paths.** Rollouts are what `generate_batch` produces. In the loss forward, a token the
  calculator forced has probability ≈ 1, as in micromachines `train2.py`, which adds the same write in its training
  forward. Its ratio is therefore 1 and its gradient ≈ 0. Without the hook in the loss forward, those tokens would get
  ordinary log-probs (down to −5.3 here) and full policy-gradient weight. That would distill the calculator's digits into
  the host and push its probabilities around on tokens the host never chose.
- **OE is a policy token.** On `calc_s4` with the veto, the OE write is the solved veto *direction*, not a token: it
  nudges the host to end the number, and the host picks what comes next (`.` or `\n\n` here). Its log-prob barely moves
  with the hook. So RL trains the host's behaviour at the end of the number, which is where the veto acts. Bead `.2`
  should report veto exactness after training, as the reference's `diag_exact.py` does.
- **Right padding does not shift the writes.** The third and fourth rows (completions of 39 and 33 tokens, padded to
  48) carry right padding, and every forced write in them still has log-prob ≈ 0, so each write lands on its own
  position. Their padded and unpadded log-probs agree to 2.7e-5 but not bit for bit. That difference is padding
  numerics, not a moved write.
- **Left pads happen to be harmless for `calc_s4`.** The raw ImplantSet gave the same writes and the same log-probs as
  the mask-aware one. Its reader maps the pad token `<|endoftext|>` to no symbol, and a zero window is the machine's start
  state. That is a property of this reader, and other machines may read the pad token differently, so `.2` should
  pass row starts explicitly. See the recommendation.

## S2: a tiny TRL GRPOTrainer run on CPU

`s2_trl_tiny.py`: `GRPOTrainer` on `backend.model`, which has the implants attached, plus `MaskAwareImplants`.

| setting | value |
|---|---|
| LoRA | r = 16, α = 32, on q/k/v/o/gate/up/down: 10.1M trainable parameters |
| loss | `loss_type="dr_grpo"`, `scale_rewards="none"`, `beta=0` (no reference model) |
| update | 2 prompts × G = 4 completions per step, 3 steps |
| sampling | T = 1.0, up to 96 new tokens |
| optimizer | lr 2e-5 constant, gradient checkpointing on, CPU fp32 |
| eval | greedy, on 8 hidden questions, before and after training, with the implants attached |

| step | rollout (8 completions) | train step | total | reward (mean of 8) | groups with zero reward spread | grad norm |
|---|---|---|---|---|---|---|
| 1 | 70 s | 130 s | 200 s | 0.50 | 2 of 2 (no gradient) | 0 |
| 2 | 63 s | 205 s | 267 s | 0.625 | 0 of 2 | 1.51 |
| 3 | 121 s | 213 s | 334 s | 1.00 | 2 of 2 (no gradient) | 0 |

| | before | after 3 steps |
|---|---|---|
| greedy accuracy (8 hidden questions) | 6/8 | 7/8 |
| fired share | 7/8 | 6/8 |
| calculator writes exact (expression read → digits written) | 7/7 | 6/6 |
| greedy decode speed, batch 8 | 5.7 tokens/s | 3.0 tokens/s (not isolated: unmerged LoRA and/or a concurrent v0.2 CPU job on all threads) |

- **Whole run:** 16 min 24 s wall, 7.1 GB peak RSS. The host is 3.3 GB after load, then 4.2 GB during training.
- **Rollouts:**
  - 24 completions with a mean reward of 0.71. The calculator fired in 19 of 24 (79%).
  - The `÷` question scored 0/4: the student kept `÷`, which `calc_s4` does not read, and invented a decimal.
  - The `/` question scored 2/4: the calculator wrote the exact `9376` every time, but the student copied it as
    `-9376` twice.
- **What works:**
  - TRL ran end to end with the implants attached, and nothing in it had to be patched.
  - The fingerprint (final norm and LM head) is unchanged under LoRA, so the cached write directions and veto stay
    valid.
  - Every calculator write in both evals was exact.
- **Caveat on the numbers.** The before/after scores are 8 questions after one step that carried a gradient. That is
  noise, not a result. Steps 1 and 3 had no gradient because every group's 4 rewards were equal (all right or all
  wrong). With G = 4 and 2 prompts per step, most groups carry no signal on this easy-for-the-calculator task. The
  reference uses G = 8 and 64 prompts per update.
- **CPU feasibility.** One update of 8 short rollouts takes 3.3-5.6 minutes on 8 contended threads. The reference's
  update is 512 rollouts of up to 320 tokens, roughly 200-400 times more work, which would be about a day per update on
  this CPU. **The CPU is for smoke tests and unit tests only.** RL runs go to a GPU.
- **GPU estimate, not measured.** On the README's GPU (RTX 3080 Laptop, 8 GiB, fp32), ImplantBackend decoded 89
  tokens/s at batch 8 with `calc_s4`. Arithmetic completions are short (about 50 tokens). Suppose an update has 32
  prompts × G 8 = 256 rollouts, and decoding runs at about 4 times the batch-8 rate at batch 64. Then an update is
  roughly 1-1.5 minutes (≈ 40 s rollout, ≈ 30 s train), and 100 updates are about 2 hours per arm.
  `docs/rl-gpu-run.md` (bead `.2`) should start with a short throughput benchmark before a long run.

## S3: one training step, LoRA against full fine-tuning

`s3_lora_vs_full.py`: one training step on a fixed batch, each mode in a fresh process. The batch is 4 rows in TRL's
layout: a left-padded DSPy prompt of up to 266 tokens, plus a right-padded completion of up to 50 tokens in the trained
format (`We compute A * B = C`, then the answer field). The step uses:

- a Dr.GRPO loss with advantages ±1 (on-policy, so ratio 1)
- TRL's fused LM head
- gradient checkpointing
- AdamW with betas (0.9, 0.95)
- calc_s4 attached (`MaskAwareImplants`)

The learning rates are the reference's 1e-6 for the full fine-tunes and 2e-5 for LoRA.

| mode | trainable | forward | backward | AdamW step | RSS after step | peak RSS |
|---|---|---|---|---|---|---|
| LoRA r=16 on q/k/v/o/gate/up/down | 10.1M | 34 s | 69 s | 0.1 s | 4.2 GB | 5.4 GB |
| full fine-tune, decoder layers only (embeddings, final norm, LM head frozen) | 440M | 32 s | 81 s | 6.0 s | 8.3 GB | 8.3 GB |
| full fine-tune, every weight (the reference) | 596M | 33 s | 88 s | 10.7 s | 10.1 GB | 11.2 GB |

What the step did to the implants' assumptions. For LoRA they come from the deployable host, after
`merge_and_unload`:

| mode | `host_fingerprint` (keys the cached write directions and veto) | calc_s4 reader flags changed (over all 151,936 tokens) | head-check margin, min before → after |
|---|---|---|---|
| LoRA | unchanged | 0 | 14.415 → 14.415 |
| decoder layers only | unchanged | 0 | 14.415 → 14.415 |
| every weight | **changed** | 0 | 14.415 → 14.415 (max change 8e-4) |

- **A full fine-tune moves the fingerprint after one step.** Qwen3-0.6B ties its LM head to the embeddings, so every
  step changes the head and the final norm. A backend rebuilt on the trained host misses its caches. It would re-solve
  the write directions (about 10 minutes per machine on this CPU) and the veto (40-60 minutes), unless the caches are
  keyed to the base host.
- **The calculator itself survives the step.** No reader flag changes, and the write margins move by 8e-4 out of 14.4.
  The reference measured calculator exactness after full-fine-tune RL (`diag_exact.py`, 300 dev problems, in the
  ledger's 64-update comparison): base host 517 exact / 13 wrong, arm 2 after RL 529 / 19 (seed 0) and 522 / 15 (seed
  1), with every wrong case it read outside the circuit's scope (negative results, chains, brackets). Its write gain of
  1e4 swamps small drifts. So the fingerprint is the practical problem, not exactness.
- **LoRA and decoder-only training leave all three untouched by construction.**
- **Memory.** Every mode fits the 12 GB budget on this CPU, the full fine-tune only barely.
  - On the README's 8 GiB GPU, a full fp32 fine-tune with AdamW does not fit. Weights, gradients and Adam state alone
    are about 9.5 GB.
  - A bf16 or 8-bit optimizer would fit it, but implants are verified in fp32 only.
  - LoRA fits easily.
- **Time.** The backward pass costs about the same in all three modes, because it runs through every layer either way.
  LoRA's real savings are memory and the optimizer step.

## The micromachines `rl/` engine

What it is (`rl/gsm_grpo/`, with `rl/README.md` and `RESULTS_ledger.md` at `ce65d7f`):

- **The recipe** behind the epic's GSM-Hard 44 → 55 (arm 1 against arm 2, 300 updates, H100). Qwen3-0.6B-**Base**
  with an 8-shot prefix, a **full fine-tune** (AdamW on every host weight, fp32 master weights, bf16 rollouts), lr 1e-6,
  Dr.GRPO loss, clip 0.2, no KL, G = 8, 64 prompts per update, T = 1.0, 320 new tokens and 5 warm-up updates. A
  coordinate sweep chose it. lr 1e-5 collapses, lr 3e-6 peaks early and loses implant-off ability, and T 0.8, KL 1e-3
  and CISPO all land within noise.
- **The implant in training.** `calc_s4` plus veto, frozen. The training forward adds the same write as the rollout
  (`final_write = e @ imp.D`, computed under no_grad over the whole sequence), so calculator tokens keep their advantage
  and get ≈ 0 gradient. That is what S1 measures for the spike's hook. Only tokens forced by the rethink implant (arm 4) are
  masked as environment.
- **The engine.** A hand-written Qwen3-0.6B forward (`fastqwen.py`) with Triton host kernels (`hostkern.py`). The
  8-shot prefix KV is computed once per weight version. The whole decode step (implant step + 28 layers + LM head +
  sampling + stop rule) is captured as one CUDA graph per row bucket. The calculator step is one persistent Triton
  kernel (`implant_persist.py`), bit-identical to `Micromachine.step`. Training packs rows with flex attention.
  Measured: **19,800 tokens/s with the implant at 512 rows on an H100**, against 288 tokens/s for HF `.generate` at 16
  rows on an A100. One update of 64 × 8 rollouts plus training takes **~7.5 s on an H100** (3.7 s rollout, 3.5 s
  train) and ~15 s on an A100. A 300-update arm takes about 1 GPU-hour.
- **Fit for dspy-implant: poor, as is.**
  - It needs CUDA, Triton 3.4 and flex attention, so nothing of it runs on this CPU.
  - Its forward is hard-coded to Qwen3-0.6B-Base's shapes, and its prompt is a fixed 8-shot prefix, not a DSPy
    program's chat prompt.
  - Only `calc_s4` (+ veto) and the rethink circuit have static-buffer steps. Every other registry machine would need
    a port.
  - Its rollouts are bf16. dspy-implant verified implants in fp32 only.
- **What to take from it:**
  - The recipe: the hyperparameters, Dr.GRPO, no KL, and the training write.
  - Two ideas for a later fast backend (the open bead `dspy-implant-fast-backends-u19`). The DSPy system prompt plus
    instruction is also a long shared prefix, so prefix-KV sharing applies. The decode loop could also be captured as a
    CUDA graph.
  - Its result is the bar `.2` has to reproduce in kind: RL with the calculator beats plain RL on the hard
    (large-number) half.

## Dependencies

- **`trl` would downgrade a shared package.**
  - `trl` 1.19.0 resolves against the pins. It needs `transformers>=4.56.2` (the version in the lock), `accelerate>=1.12`
    and `datasets>=4.7`.
  - `datasets` 5.0.1 caps `fsspec<=2026.6.0`, but the shared lock has fsspec 2026.9.0. uv resolves one version per
    package across extras, so even `uv add --optional rl trl` downgrades fsspec for both teams.
  - COORDINATION.md forbids downgrades, so this is a decision for the human.
- **`peft` alone is clean.** 0.22.0 (with accelerate 1.16.0) resolves with no downgrade. It warns: "Support for
  Transformers < 5.6 is deprecated in PEFT and will be removed in the next release, v1.0." Pin `peft>=0.22,<1` while
  transformers stays at 4.56.
- **The micromachines engine** would need triton 3.4.0 and a CUDA torch, and it lives only in the GitHub repo, not in
  the installed `micromachines` package.
