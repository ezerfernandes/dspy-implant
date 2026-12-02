# The call gate (v0.3, bead p1v.3)

A trainable gate that decides when an implant may fire. It is modeled on the micromachines BBH call gate
(`bbh_generic/callgate/` in weight-space-micromachines). There, a linear probe on the host's post-norm hidden state,
read at the step where the host is about to emit `<tool_call>`, blocks calls where no tool fits. It cut stray calls on
the 15 no-tool BBH tasks from 59% to 4% while the 12 tool tasks kept their score (84.3 → 85.6).

Code: `src/dspy_implant/gate/` (`probe.py`: the gate and its fit; `fires.py`: fires, the false-fire definition, state
collection; `questions.py`: number questions). Hook: `ImplantSet(..., gate=)` in `implants.py` and
`ImplantBackend(gate=)` / `set_gate` in `backend.py`. Example: `examples/gate_arithmetic.py`. Tests:
`tests/test_gate.py` (tiny model and synthetic passes) and `tests/test_gate_slow.py` (Qwen3-0.6B with `calc_s4`).

## What a false fire is

- A **fire** is one span of consecutive completion tokens that one machine writes in one LM call. Its **value** is the
  text of the tokens it decides, without the machine's control symbols: the space it may write after `=` (OS) and the
  end of its number (OE, the veto). For the calculator the value is the number it writes.
- A fire is **false** when its value is not the item's gold answer, and **true** when it is.
- The value rule is the only rule. It is meant for items that take at most one calculation:
  - An arithmetic question (`dspy_implant.arithmetic`) takes exactly one, `a op b`, whose value is the gold answer.
  - A number question (`dspy_implant.gate.questions`: which is larger, which is smaller, which has more digits) takes
    none. No real calculation on its two numbers gives the answer, so in practice every fire there is false. A
    degenerate one such as `85419 * 1 =` would write the gold answer and count as true.
- On multi-step tasks such as GSM8K a correct intermediate result would count as false, so the definition does not
  carry over to them.

The false fires the gate is meant to stop look like this, from Qwen3-0.6B with the arithmetic program's scripted
prompt and `calc_s4` (CPU, frozen host):

```
Which is larger, 85419 or 6428?   ->  We compute 85419 + 6428 = 91847        (the calculator wrote 91847; answer -91847)
Which is smaller, 54910 or 9256?  ->  We compute 54910 + 9256 = 64166        (answer -64166)
What is 2428 + 5367?              ->  We compute 2428 + 5367 = 7795          (a true fire; answer 7795)
```

The prompt tells the student to write `We compute A op B =` with the question's two numbers, and on a number question
it does just that. The calculator then computes a sum that nobody asked for, and the student copies it as the answer.
These questions play the part of BBH's no-tool tasks. Questions with a single number ("What is the last digit of
42545?") gave no fire in the same run (`We compute 42545 = 42545.`), so the generator only makes two-number questions.

Measured, each with and without the gate:

- false fires per item;
- the share of items with at least one false fire;
- true fires, counted from the harness rows of both arms. On arithmetic, the gate-on count over the gate-off count is
  the share of true fires kept, over every LM call;
- the **true-fire pass rate on first calls**: the share of true fires the gate lets through (the reference's "legit
  calls pass"). It is scored exactly, by applying the gate to every fire of an ungated decode of the check items, each
  labelled by the definition above. That decode covers only the predictor's first prompt, not the JSONAdapter fallback
  calls DSPy makes when a reply does not parse, so read it next to the share kept over every call;
- the spans the gate decided and blocked.

## How the gate works

- **Where it decides.** At the first position of each span. For each machine with a probe it reads the host's
  post-norm hidden state h there: the final norm's `forward` applied to the residual stream entering it, before any
  write is added. It scores `s = w·h + b` and blocks the span if `s < 0`. A blocked span stays blocked until the machine
  falls silent, so the host writes those tokens itself; the next span is a new decision. This is the reference's rule
  (`cg_gate_gen.py`). The reference's decision point was a token the host chose, `<tool_call>`; here it is the
  machine's first write. The reference latched for the rest of the answer; here the latch lasts one span, so a later
  span (a real calculation after a stray one) is decided on its own.
- **Where it runs.** In `ImplantSet`'s final-norm pre-hook, between the machines and the residual stream. Without a
  gate, `ImplantSet` runs its old code unchanged. With one, `_drive` hands the per-machine writes to the final-norm hook,
  which calls the gate and records fires after it, so a blocked write is not a fire. A pass where the gate blocks every
  write adds exact zeros, so the host's logits are bit-identical to the host with no implants (tested on the tiny model
  and on Qwen3-0.6B).
- **Prompt and teacher-forced passes.** Passes with no cached tokens (a prompt, `teacher_forced`, the RL loss
  forward) are gated too. The gate scans the pass's positions in order with the same latch, so a teacher-forced read
  takes the same decisions as decoding the same text token by token (tested).
- **Fitting.** `collect_fire_states` decodes items greedily through the program's own prompt, with a recording gate
  that has no probe and so blocks nothing. For every fire it keeps the host's state at the fire's first position and
  labels the fire true or false. `fit_probe` follows `cg_train_probe.py`:
  - L2 logistic regression on standardized states, split by item into train and test. λ defaults to 0.1, the value of
    the reference's BBH probe (v3).
  - The threshold is chosen on the training states so that `pass_true` (default 0.995) of true fires pass. The
    reference ran its script with `PCT=0.5`, which is the same 99.5% rule.
  - Standardization and threshold are folded into one (w, b).
  One change from the reference: the threshold sits halfway between the lowest true fire that must pass and the next
  lower training score, and the fold is computed in float64. The reference put the threshold exactly on that true
  fire's score. In the CPU smoke, float32 rounding in the folded probe then blocked that very fire, so a 99.5% rule
  passed only 75% of the training true fires.
- **Bound to its host.** A probe reads one host's hidden states. A gate records the `host_key` of the host it was fit
  on, and `set_gate` refuses it on a backend running another host. That matters after RL: a gate fit on the RL host is
  meaningless on the base host, and the other way round.
- **Saving.** `CallGate.save(path)` writes the probes, the host key and the fit report. `ImplantBackend(gate=path)`
  loads it, and a saved program records the file, so `load_compiled` rebuilds the gate. A gate with no file cannot be
  saved with a program; `dump_state` raises.

**Not wired into `compile`.** The gate needs examples where no machine should fire (the negatives), and `compile` has
only the user's trainset, where the machines are supposed to fire. It is therefore fit after compile from the compiled
program's own decodes, as the BBH gate was fit after the host was trained. `examples/gate_arithmetic.py` does this for
the arithmetic program, from a v0.3 RL run folder (`--from-run`) or from the frozen host.

## The check

`examples/gate_arithmetic.py`:

1. **Fit set.** The arithmetic trainset (the RL run's, rebuilt from the same seed and sizes) plus number questions of
   two families, larger and smaller.
2. **Check set.** The hidden arithmetic valset plus new number questions of all three families. "More digits" is held
   out of the fit, so the check also shows whether the probe generalizes to a question type it never saw.
3. **Paired arms.** The compiled program runs with and without the gate in one harness check, with the same seeds and
   batch sizes, paired item by item. Without `--from-run`, the original program (seed prompt, no implant) runs as a
   further arm. With `--from-run`, the RL run's own `final_check/original.jsonl` and `rl_alone.jsonl` rows give those
   baselines on arithmetic. Pairing them against this run's rows is fine: their arms ran in that run.
4. **Silence check.** Items where the gate changed the completion must all be items that fired without the gate.
   Elsewhere the text is identical.

**Acceptance (the bead):** the gate lowers false fires without lowering the paired gain on arithmetic, which means:

- false fires fall on the check set;
- on the arithmetic valset, the paired difference gate-on minus gate-off is ≥ 0, so the compiled program's gains over
  the original and over RL alone are not lower with the gate. The summary also reports how many arithmetic items the
  gate worsened.

## Results

### CPU smoke (frozen host, plumbing only)

`uv run python examples/gate_arithmetic.py --smoke`: Qwen3-0.6B (base host, fp32) with the scripted instruction and
`calc_s4`. The gate is fit on 8 arithmetic items and 8 number questions (larger, smaller), and checked on 4 arithmetic
items and 4 number questions (smaller, and the held-out "more digits"). About 6 minutes on the dev CPU.

```
fit: fires seen {'arithmetic': {'true': 7, 'false': 0}, 'number_questions': {'true': 0, 'false': 7}};
     train 4 true / 7 false: true passed 1.0, false blocked 1.0; test 3 true / 0 false: true passed 1.0
false fires (calculator fires that did not write the gold answer), without and with the gate:
  number_questions  gate off: 2 false in 2/4 items (50.0%), 0 true  ->  gate on: 0 false in 0/4 items (0.0%), 0 true
  arithmetic        gate off: 0 false in 0/4 items (0.0%), 4 true  ->  gate on: 0 false in 0/4 items (0.0%), 3 true
the gate on every ungated first-call fire, arithmetic: passes 3/3 true fires (1.000), blocks 0/0 false ones (nan)
the gate on every ungated first-call fire, number_questions: passes 0/0 true fires (nan), blocks 2/2 false ones (1.000)
arithmetic true fires kept in the gate-on arm, every call: 3/4 (0.750)
spans decided and blocked in the gate-on arm: {'calc_s4': {'decided': 6, 'blocked': 3}}
arithmetic: gate on vs gate off: 1.000 -> 1.000, gain +0.000; improved 0, worsened 0
number questions: gate on vs gate off: 0.250 -> 0.250, gain +0.000; improved 0, worsened 0
arithmetic: compiled (on) vs original: 0.750 -> 1.000, gain +0.250, 95% CI [-0.240, +0.740]; improved 1, worsened 0
items the gate changed: 1 (all fired without it: True)
acceptance: {'false_fires_lower': True, 'arithmetic_not_lower': True, 'arithmetic_items_worsened': 0}
```

At this size the numbers prove the plumbing only. The "more digits" questions gave no fire with the gate off, so the
held-out family is untested here.

What the smoke shows, beyond the plumbing:

- **The bug it found.** The first smoke's fit passed only 0.75 of its training true fires under a 99.5% rule. The
  threshold sat exactly on a true fire's score, and the float32 fold flipped it. This is fixed (see "Fitting" above)
  and covered by a regression test.
- **Blocking a false fire does not make the answer right.** With the arithmetic prompt, the host plans
  `We compute 54910 + 9256 =` on "Which is smaller, 54910 or 9256?" whether or not the calculator writes the sum. When
  the gate blocks the write, the host writes the sum itself (Qwen3-0.6B adds 5-digit numbers well) and copies it as the
  answer. False fires fall, but the number questions' score does not move. In the BBH reference, blocking a call let
  the host answer the question itself. Here the prompt itself asks for a sum, so only a prompt that tells the student
  when not to calculate would fix the answers. The bead asks for fewer false fires, not better number-question
  answers.
- **Fallback calls.** When ChatAdapter cannot parse a reply, DSPy calls the LM again with JSONAdapter's prompt.
  `collect_fire_states` decodes only the program's first prompt, so the probe never sees states from the fallback's JSON
  prompt. In every smoke run with the fixed fit, the gate blocked one true fire, and it was in such a fallback call
  ('Compute 3636144 / 3987.'). The item still scored: the host wrote `912.000000000001` itself and answered 912. The
  first-call rate (3/3 true passed) misses that call; the share kept over every call (3/4) counts it. The GPU run fits on about 200 true fires, still from first calls only, so the
  check also reports how many arithmetic items the gate worsened.

### GPU run

The full run is `docs/rl-gpu-run.md`, section 6, on the RL host from `implant_runs/rl-arith-1` (2026-12-02, commit
`c14f266`, RTX 3080 Laptop 8 GiB, 32 min). The probe (277 hidden states, L2 0.1, 99.5% true-pass) scored AUROC 1.000 on
the held-out 20% (38 true, 17 false).

```
false fires, number questions: 119 in 119/300 items (39.7%) -> 0 in 0/300
arithmetic: 0 false, 283 true, gate off and on
the gate on every ungated first-call fire: passes 283/283 true (1.000), blocks 119/119 false (1.000)
arithmetic true fires kept every call: 283/283 (1.000)
gate on vs off, arithmetic: 0.943 -> 0.943, +0.000 [0.000, 0.000]; improved 0, worsened 0
acceptance: false_fires_lower True, arithmetic_not_lower True, arithmetic_items_worsened 0
```

The gate removed every false fire on the number questions (including the "more digits" type held out of the fit: 6/6)
and blocked no true arithmetic fire; the arithmetic valset and the paired gains over the original (+0.460) and over RL
alone (+0.440) are unchanged. Gate: `implant_runs/gate-1/gate.pt`.
