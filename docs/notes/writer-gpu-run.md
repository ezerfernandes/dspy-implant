# Runbook: v0.2 runs that need a real writer LM

v0.2's writer LM builds new micromachines in a sandboxed kernel. Tests use scripted writers. The runs below call a
real writer LM, which is a paid or external call, so the human runs them, preferably on the GPU machine. This file grows as
v0.2 adds runs (the `.6` example will be added here).

## 0. Setup (once per machine)

```bash
git fetch && git switch implant-v0.2 && git pull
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
0/8 at baseline (`baseline` in that run's `smoke_summary.json`); `.7` records the real run's own baseline.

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

## Troubleshooting

- `KernelError: sandbox='auto' needs bubblewrap` or `the writer's kernel failed to start`: see Setup. `bwrap` is missing or blocked.
- A verify pass that seems to hang is usually the one-off write-direction solve for new output tokens. It is cached
  afterwards, in `~/.cache/dspy-implant` or `$DSPY_IMPLANT_CACHE`.
- `No Python runs are left` / `No forward passes are left`: the budget is spent. Raise `--max-code-runs` / `--max-passes` and run with `--resume`.
- `(the session reached max_turns without a final answer)`: the turn cap was hit. Run with `--resume` and a higher `--max-turns`; the session continues where it stopped. With the same cap it would end at once.
