# Runbook: v0.2 runs that need a real writer LM

v0.2's writer LM builds new micromachines in a sandboxed kernel. Tests use scripted writers. The runs below call a
real writer LM, which is a paid or external call, so the human runs them, preferably on the GPU machine. Section 1 is the
machine-building session on its own (done, `.7`); section 2 is v0.2's example task, a full compile with a writer-built
machine (`.6`).

## 0. Setup (once per machine)

```bash
git switch main && git pull
uv sync --all-extras --all-groups
bwrap --ro-bind / / --unshare-all true && echo "sandbox OK"
```

The writer's code runs under bubblewrap (`sandbox="auto"`), and the run refuses to start without it.
- `bwrap` must be installed: `apt install bubblewrap`.
- On Ubuntu 24.04, `kernel.apparmor_restrict_unprivileged_userns = 1` blocks bubblewrap until it has an AppArmor profile. On the dev box the human installed `/etc/apparmor.d/bwrap`; see the dspy-wsp README.
- Do not pass `--sandbox none` with a real writer: it runs the writer's code with your own permissions and network.

Optional: copy `~/.cache/dspy-implant` from a machine that already solved write directions for this host. A new set of
output tokens takes a one-off solve (minutes on a CPU, much less on a GPU), and the solve is cached there.

The writer's key goes in the environment:
- OpenCode Go: `export OPENCODE_API_KEY=...`, or `OPENCODE_TOKEN_FILE=...`. `examples/opencode_writer.py` serves it.
- Any provider DSPy supports, with its usual key, e.g. `ANTHROPIC_API_KEY`.
- The OpenCode engine's output budget is `OPENCODE_WRITER_MAX_TOKENS` (default 32,768). At the old 8,192 a reasoning
  writer spent the whole budget on reasoning and returned an empty final answer; the session now retries empty replies.

## 1. Real-writer smoke run of the machine-building session (bead `.4`, acceptance item 2)

The question: can a real writer, given the task prompt, build a machine that registers in the kernel and passes every
verification gate on the host? The toy task is weekday arithmetic ("Today is Tuesday. What day of the week will it be in 17
days?"). No library machine covers it. In the offline scripted check on the dev box (`--items 8`, CPU), Qwen3-0.6B scored
0/8 at baseline (`baseline` in that run's `smoke_summary.json`); `.7` records the real run's own baseline. Since `.6`
the smoke scores with `dspy_implant.weekday.metric`, which takes the last day the answer names; `.7`'s numbers used
the earlier strict rule (that day and no other), so a rerun can score differently.

First check the plumbing offline. It makes no API calls: a scripted writer registers the prompt's worked example.

```bash
uv run python examples/writer_smoke.py --writer-model scripted --items 8
# ... SMOKE OK: a machine was registered and passed verify
```

Then run the real writer:

```bash
uv run python examples/writer_smoke.py --device cuda --batch-size 16 \
    --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/writer-smoke
```

- `--writer-model anthropic/claude-opus-5-5`, or any DSPy model string, works as well.
- The budget is `--max-passes 8` forward passes and `--max-code-runs 60` Python runs.
- If the run is interrupted, run the same command with `--resume`. The session continues where it stopped, and machines that passed verify stay attachable.
- Cost: typically about one writer turn per Python run or forward pass, plus a few nudges, so about 70 turns with the defaults. Each turn resends the conversation, which restarts every 40 turns.
  - Turns that run nothing still cost a call: invalid replies, blocks without an explanation, refused requests and blocks sent after a budget is spent.
  - The hard cap is `--max-turns`, by default twice the forward passes plus the Python runs: 136 with the defaults. At the cap the session ends with "(the session reached max_turns without a final answer)".
  - Check your provider's current pricing before running.
  - Token usage is recorded in `implant_runs/writer-smoke/writer/choice.json` (`writer_usage`).
  - With OpenCode Go, set `OPENCODE_WRITER_USAGE=usage.jsonl` for a per-call log.

**Success** means the command exits 0 and prints `SMOKE OK: a machine was registered and passed verify`. In
`implant_runs/writer-smoke/smoke_summary.json`, `passed_verify` is not empty.

**What to look at, and what to record when closing the bead:**
- `smoke_summary.json`: the writer model, the machines `registered`, `passed_verify` and `chosen`, and the `instructions`.
- `writer/final_answer.md`: the writer's final notes. `writer/transcript.jsonl` and `writer/turns/` hold the whole session.
- `writer/work/machines/<name>/`: each machine's `spec.json`, `circuit.npz`, `cases.json` and `source.py`. `writer/work/verify_<k>.json` holds the verdicts.
- Close the smoke bead with the writer model, the three lists, and the token usage. If no machine passed verify, the
  verdicts in `verify_<k>.json` say which gate failed. Keep the run folder; it is ignored by git.

## 2. The example task: a compiled program with a writer-built machine (bead `.6`)

The question is v0.2's success criterion: on weekday arithmetic ("Today is Tuesday. What day of the week will it be in
17 days?"), does the compiled program use a writer-built machine and beat the library-only-plus-prompt program on the
hidden valset, with a paired 95% CI that excludes 0? `examples/writer_weekday.py` compiles
`dspy.ChainOfThought("question -> answer")` with `allow_new_machines=True`. Step 4's result (GEPA and pruning with the
library machines) is the `library_only` arm of the final check, and the run prints its pairing with the compiled
program next to the usual pairing with the original program.

First check the plumbing offline. It makes no API calls: the scripted writer proposes one fixed instruction to GEPA and,
in the session, registers a weekday adder written by hand (`dspy_implant.weekday.MACHINE`), verifies it and chooses it.

```bash
uv run python examples/writer_weekday.py --smoke --writer-model scripted
# ... OK: the compiled program uses the writer-built machine(s) ['weekday_add_<8 hex>']
```

Then run the real writer:

```bash
uv run python examples/writer_weekday.py --device cuda --batch-size 8 \
    --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/writer-weekday
```

- The defaults: 64 training questions (48 practice, 16 holdout) and 300 hidden ones, disjoint (406 exist); the whole
  library as the pool (`--machines all`); `--max-passes 30`; GEPA's default budgets (4 x 64 metric calls, then 2 x 64
  after the writer); a session of `--session-passes 8` forward passes and `--max-code-runs 60` Python runs; 512 new
  tokens per student call.
- `--machines all` is the honest library-only baseline. No library machine reads weekday triggers, so pruning drops
  them all without an ablation pass, but on an 8 GiB card the 9-machine pool decodes about 6x slower during the first
  GEPA (see the README's arithmetic caveats). `--machines calc_s4` is the cheaper pool if that is too slow. Record which
  one ran.
- There is no `--resume` here: the session runs inside `compile`, so an interrupted run starts again.
- Cost: the session as in section 1 (the `.7` run: 51 turns, 1.63M input / 194k output tokens, $0.19 of list price),
  plus GEPA's reflection calls (the arithmetic run: 17 calls, $0.02). Token usage is in the run folder's
  `writer/choice.json` (`writer_usage`), copied into `summary.json`.
- Time: the arithmetic compile took 67 min on the RTX 3080 Laptop with `calc_s4` only, and the `.7` session 34 min;
  expect 2 to 3 hours with `--machines all`.

**Success** means the command exits 0 and prints `OK: the compiled program uses the writer-built machine(s) [...]`, and
its `library only (step 4) ... -> compiled ...` line shows a positive gain whose 95% CI excludes 0.

**What to record, in the README's v0.2 section and when closing the human bead:**
- `implant_runs/writer-weekday/summary.json`: `valset_original`, `valset_library_only`, `valset_compiled`,
  `vs_library_only` and `vs_original` (gain, CI, improved, worsened), `writer_machines`, `new_machines`, `fired_share`,
  `instructions`, `arms` and `writer_usage`, plus the wall time, the commit, the GPU and the `--machines` pool.
- `arms.prompt_only` next to `valset_library_only`. The compiled program also had a second GEPA (2 x 64 metric calls)
  that the library-only program never had, so `vs_library_only` is the machine plus that extra prompt search.
  `prompt_only` is the compiled program's prompt without implants: if it scores about the library-only arm, the gain
  is the machine's.
- `report.json` → `writer`: the session's choice and notes, the second GEPA and pruning. `machines/<name>/`: the kept
  machine's spec, circuit, cases and source. Keep the run folder; it is ignored by git.
- If no writer-built machine is kept, `summary.json` → `writer_note` says why (no machine passed verify, or the second
  pruning dropped it), and `writer/work/verify_<k>.json` holds the verdicts.

## Troubleshooting

- `KernelError: sandbox='auto' needs bubblewrap` or `the writer's kernel failed to start`: see Setup. `bwrap` is missing or blocked.
- A verify pass that seems to hang is usually the one-off write-direction solve for new output tokens. It is cached
  afterwards, in `~/.cache/dspy-implant` or `$DSPY_IMPLANT_CACHE`.
- `No Python runs are left` / `No forward passes are left`: the budget is spent. Raise `--max-code-runs` / `--max-passes` and run with `--resume`.
- `(the session reached max_turns without a final answer)`: the turn cap was hit. Run with `--resume` and a higher `--max-turns`; the session continues where it stopped. With the same cap it would end at once.
