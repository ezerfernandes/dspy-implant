"""The writer's task prompt for building machines, adapted from dspy-wsp's prompts.py.

The templates are package data (writer_task.txt and writer_handoff.txt) filled with string.Template.

dspy-wsp's writer edits weights; this one builds weight-space micromachines in the micromachines HDL. The prompt says
what the task is and where it still fails, which machines the library already has and how to trigger them, how a
machine works, the HDL with a worked example, the spec fields, the verification gates, the forward passes and the
budget. dspy-wsp's own pieces are reused: `describe_program`, `describe_metric` and the EXPLAIN rule.
"""

from __future__ import annotations

import json
from importlib import resources
from string import Template
from typing import TYPE_CHECKING, Any

from dspy_wsp import prompts as wsp_prompts

from dspy_implant.registry import default_machines, describe, trigger_text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import dspy

    from dspy_implant.verifier import Limits
    from dspy_implant.writer_tool import Config, ToolLimits

describe_program = wsp_prompts.describe_program
describe_metric = wsp_prompts.describe_metric

# The worked example: a machine that copies a digit. Checked on Qwen3-0.6B by tests/test_writer_prompts_slow.py.
WORKED_EXAMPLE = """# A machine that copies a digit: on '<digit>=' the host writes the digit, then '.'.
DIGITS = [str(d) for d in range(10)]
SYMS = [f"D{d}" for d in DIGITS] + ["EQ"]          # the input symbols
SI = {s: i for i, s in enumerate(SYMS)}
NS, K = len(SYMS), 3                                # the window: the current token and the 2 before it

def flag(net, offset, sym):                         # 1 if the token `offset` tokens back is `sym` (offset 0 = current)
    return net.inp(offset * NS + SI[sym])

def build():
    n1 = Net(K * NS)                                # stack 1: window -> state (here: is the current token '=')
    state = n1.relu(flag(n1, 0, "EQ"))
    n2 = Net(K * NS + 1)                            # stack 2: window + state -> one value per output symbol
    write = [n2.AND(flag(n2, 0, "EQ"), flag(n2, 1, f"D{d}")) for d in DIGITS]                         # after 'd=' write d
    end = lsum(n2.AND(flag(n2, 0, f"D{d}"), flag(n2, 1, "EQ"), flag(n2, 2, f"D{d}")) for d in DIGITS)  # after 'd=d' write '.'
    return compile_net(n1, [state]), compile_net(n2, [*write, end])

spec = {"build": build, "syms": SYMS, "out": [f"O{d}" for d in DIGITS] + ["END"], "key": "EQ", "K": K, "W": 4,
        "text": {**{f"D{d}": d for d in DIGITS}, "EQ": "=", **{f"O{d}": d for d in DIGITS}, "END": "."},
        "description": "copies the digit before '=', then ends with '.'"}

def reference(context):                             # what the machine must write after `context` ('' = stay silent)
    if len(context) >= 2 and context[-1] == "=" and context[-2] in DIGITS:
        return context[-2] + "."
    return ""

firing = [f"{d}=" for d in DIGITS] + [f"x = 4{d}=" for d in DIGITS] + [f"It is {d}=" for d in DIGITS]
silent = ["=", "7", "a=", "7 =", "x == y", "=7", "77", "seven=", "Total: 7 = 7", "It is 7"]
register_machine("digit_copy", spec, reference, firing + silent)
test_machine("digit_copy", ["5=", "the 3=", "3 ="])"""

def _template(name: str) -> Template:
    return Template(resources.files("dspy_implant").joinpath(name).read_text().rstrip("\n"))


TASK = _template("writer_task.txt")  # long prose lines: kept as package data, out of the line-length rule
HANDOFF = _template("writer_handoff.txt")


def describe_best(best: Config) -> str:
    """Describe the best configuration: each predictor's instructions and the implants attached."""
    lines = []
    for name, pred in best.program.named_predictors():
        lines.append(f"- step {name!r} instructions: {(pred.signature.instructions or '').strip()[:1500]}")
    lines.append(f"- implants attached: {', '.join(best.implants) if best.implants else 'none'}")
    return "\n".join(lines)


def describe_library(machines: Sequence[str] | None = None) -> str:
    """Describe the library machines: what each computes and the trigger the host must write."""
    lines = []
    for name in machines if machines is not None else default_machines():
        trigger = trigger_text(name)
        lines.append(f"- {name}: {describe(name)}." + (f" Trigger: {trigger}" if trigger else ""))
    return "\n".join(lines)


def _clip(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + " ..."


def describe_failures(rows: Sequence[Mapping[str, Any]], practice: Mapping[str, dspy.Example], limit: int = 12) -> str:
    """Describe the practice rows (Harness rows) that scored below 1: inputs, labels, outputs, feedback and the last LM completion."""
    failing = [r for r in rows if r.get("score", 0.0) < 1.0]
    if not failing:
        return "(none: the current best configuration scores 1 on every practice example it was run on)"
    lines = [f"{len(failing)} of {len(rows)} runs scored below 1. The first {min(limit, len(failing))}:"]
    for r in failing[:limit]:
        ex = practice.get(r["id"])
        labels = {k: v for k, v in ex.labels().items() if k != "id"} if ex is not None else {}
        lines.append(f"- {r['id']} (score {r.get('score', 0.0):g}): inputs {_clip(r.get('inputs', {}))}; labels {_clip(labels)}; "
                     f"outputs {_clip(r.get('outputs', r.get('error', '')))}")
        if r.get("feedback"):
            lines.append(f"  feedback: {_clip(r['feedback'])}")
        calls = r.get("calls") or []
        if calls:
            lines.append(f"  last completion: {_clip(calls[-1].get('completion', ''))}")
    return "\n".join(lines)


def build_task_prompt(*, model_description: str, task_description: str | None, program: dspy.Module, metric: Any, best: Config,  # noqa: PLR0913 - one argument per prompt field
                      failures: str, library: str, kernel_environment: str, model_dir: str, work_dir: str, practice_file: str,
                      n_practice: int, input_keys: Sequence[str], label_keys: Sequence[str], timeout: int, max_output: int,
                      max_code_runs: int, max_passes: int, tool_limits: ToolLimits, verify_limits: Limits,
                      require_explanations: bool = True) -> str:
    """Return the writer's task prompt for one machine-building session."""
    return TASK.substitute(
        model_description=model_description.strip(),
        task_description=f" {task_description.strip()}" if task_description else "",
        program_description=describe_program(program),
        metric_description=describe_metric(metric),
        best_description=describe_best(best),
        failures=failures,
        library=library,
        worked_example=WORKED_EXAMPLE,
        max_units=f"{verify_limits.max_units:,}",
        max_nonzero=f"{verify_limits.max_nonzero_weights:,}",
        max_abs=f"{verify_limits.max_abs_weight:g}",
        min_firing=verify_limits.min_firing_cases,
        min_silent=verify_limits.min_silent_cases,
        kernel_environment=kernel_environment,
        model_dir=model_dir,
        work_dir=work_dir,
        timeout=timeout,
        max_output=f"{max_output:,}",
        max_code_runs=max_code_runs,
        practice_file=practice_file,
        n_practice=f"{n_practice:,}",
        input_keys=", ".join(input_keys),
        label_keys=", ".join(label_keys) or "(none)",
        max_passes=max_passes,
        max_gen=tool_limits.max_generations,
        max_both=tool_limits.max_generations_both,
        explain=wsp_prompts.EXPLAIN if require_explanations else "",
    )


def handoff(task_prompt: str, notes: str, machines: str, budget_status: str, *, kernel_restarted: bool) -> str:
    """Return the message that restarts the conversation: the task again, the notebook, the machines and the budget."""
    why = ("The run was resumed after an interruption: the kernel was restarted and its variables are lost (registered machines stay on disk)."
           if kernel_restarted else "The conversation was restarted to keep it short; the kernel and its variables are unchanged.")
    return HANDOFF.substitute(why=why, task_prompt=task_prompt, notes=notes or "(empty)", machines=machines, budget_status=budget_status)
