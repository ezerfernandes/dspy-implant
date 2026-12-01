"""The writer's machine-building session: dspy-wsp's Session, adapted.

As in dspy-wsp, the writer replies with an explanation and exactly one ```python block (run in its kernel) or
```forward block (a JSON request to the forward tool), and the session sends back the result. Every `handoff_every`
turns the conversation restarts with the task, the writer's notebook (notes.md) and its machines, which keeps the
context short. Every turn is written to disk, so an interrupted run resumes where it stopped (`run(resume=True)`), with
the machines that had passed verify still attachable.

What changes from dspy-wsp: the writer builds machines instead of weight edits; it may finish once it has written its
choice (`choose_machines` in the kernel, WORK/choice.json) instead of only when the forward passes run out; and every
file the host reads from the work folder (notes.md, choice.json, request files) is read with
`machine_files.read_file`, which never follows a link the writer's sandboxed code planted there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dspy_wsp.blocks import parse_reply
from dspy_wsp.session import Session

from dspy_implant import machine_files as mf
from dspy_implant import verifier as vf
from dspy_implant import writer_prompts
from dspy_implant._writer_kernel import CHOICE
from dspy_implant.writer_tool import ToolLimits

if TYPE_CHECKING:
    from collections.abc import Mapping

    import dspy
    from dspy_wsp.budget import Budget

    from dspy_implant.harness import Harness
    from dspy_implant.kernel import ImplantKernel
    from dspy_implant.writer_tool import Config, ImplantForwardTool

CAPPED = "(the session reached max_turns without a final answer)"
NOTES_CHARS = 20_000  # shown to the writer (dspy-wsp's limit)
NOTES_BYTES = 1 << 20  # a larger notebook is not read at all
CHOICE_BYTES = 1 << 20


def read_notes(work_dir: str | Path, limit: int = NOTES_CHARS) -> str:
    """Return the writer's notebook (notes.md), or why it was not read. Never follows a link."""
    try:
        raw = mf.read_file(work_dir, "notes.md", max_bytes=NOTES_BYTES)
    except mf.MachineError as e:
        return f"(notes.md was not read: {e}; write your notes into the file itself)"
    return "" if raw is None else raw.decode("utf-8", "replace")[:limit]


@dataclass
class MachineChoice:
    """The session's outcome: the chosen machines that are verified, the suggested instructions, and the final notes.

    `rejected` maps a chosen name to why it was not kept (never verified, or registered again since). `loaded` holds each
    kept machine exactly as it passed verify, whatever its folder holds later.
    """

    machines: list[str]
    instructions: str | dict[str, str] | None
    notes: str
    rejected: dict[str, str] = field(default_factory=dict)
    loaded: dict[str, mf.LoadedMachine] = field(default_factory=dict, repr=False, compare=False)  # the bytes that passed verify


class MachineSession(Session):
    """Run the writer's session: its kernel for Python, the implant forward tool for forward passes.

    The tool must be built without a budget (`budget=None`): the session counts the passes, as dspy-wsp's does.
    """

    def __init__(self, *, writer_lm: Any, kernel: ImplantKernel, tool: ImplantForwardTool, budget: Budget, run_dir: str | Path,
                 work_dir: str | Path, task_prompt: str, handoff_every: int = 40, require_explanations: bool = True, max_turns: int = 1000,
                 max_nudges: int = 3) -> None:
        """Set up a session; `run_dir` (host-only) holds its transcript and state, `work_dir` is the kernel's WORK."""
        if tool.budget is not None:
            msg = "build the forward tool with budget=None: the session counts the passes"
            raise ValueError(msg)
        super().__init__(writer_lm=writer_lm, kernel=kernel, forward_tool=tool, budget=budget, run_dir=run_dir, work_dir=work_dir,
                         task_prompt=task_prompt, edit_store=None, handoff_every=handoff_every, require_explanations=require_explanations,
                         max_turns=max_turns, max_nudges=max_nudges)
        self.tool = tool

    # --- persistence: dspy-wsp's state, plus the machines that passed verify ------------------------------------------
    def save_state(self) -> None:
        """Save dspy-wsp's session state and the tool's verdicts."""
        super().save_state()
        tmp = self.run_dir / "tool_state.json.tmp"
        tmp.write_text(json.dumps(self.tool.state(), indent=1))
        tmp.replace(self.run_dir / "tool_state.json")

    def load_state(self) -> bool:
        """Load dspy-wsp's session state and restore the machines that passed verify and have not changed since."""
        if not super().load_state():
            return False
        path = self.run_dir / "tool_state.json"
        if path.exists():
            self.tool.restore(json.loads(path.read_text()))
        return True

    def _handoff(self, kernel_restarted: bool) -> str:  # noqa: FBT001 - dspy-wsp's signature
        return writer_prompts.handoff(self.task_prompt, read_notes(self.work_dir), self.tool.describe(), self.budget.status(),
                                      kernel_restarted=kernel_restarted)

    # --- the writer's choice ------------------------------------------------------------------------------------------
    def _read_choice(self) -> dict | None:
        try:
            raw = mf.read_file(self.work_dir, CHOICE, max_bytes=CHOICE_BYTES)
            choice = json.loads(raw) if raw is not None else None
        except (mf.MachineError, ValueError):
            return None
        if not isinstance(choice, dict) or not isinstance(choice.get("machines"), list) or not all(isinstance(n, str) for n in choice["machines"]):
            return None
        return choice

    def choice(self) -> MachineChoice:
        """Return the writer's final choice, keeping only machines that passed verify and are unchanged since."""
        choice = self._read_choice() or {"machines": [], "instructions": None}
        verified = set(self.tool.verified_machines())
        kept, rejected = [], {}
        for name in dict.fromkeys(choice["machines"]):
            if name in verified:
                kept.append(name)
            elif name in self.tool.verified:
                rejected[name] = "registered again (or unreadable) since it passed verify"
            else:
                rejected[name] = "it never passed verify"
        instructions = choice.get("instructions")
        if not (instructions is None or isinstance(instructions, str) or (isinstance(instructions, dict) and all(isinstance(v, str) for v in instructions.values()))):
            instructions = None
        return MachineChoice(kept, instructions, self.final_answer, rejected, {n: self.tool.verified_machine(n) for n in kept})

    # --- the loop -----------------------------------------------------------------------------------------------------
    def _finish_hint(self) -> str:
        return ("Make your final choice: call choose_machines([...], instructions=...) in a python block, then reply without a code "
                "block with your final notes.")

    def run(self, resume: bool = False) -> str:  # noqa: FBT001, FBT002 - dspy-wsp's signature
        """Run the session until the writer finishes, the passes run out or max_turns is reached. Returns the final notes."""
        next_user = self._start(resume=resume)
        if next_user is None:  # already finished: by the writer's final reply, or at max_turns
            return self.final_answer if (self.run_dir / "final_answer.md").exists() else CAPPED
        messages: list[dict] = []
        self._strikes = self._nudges = 0
        while self.turn < self.max_turns:
            self.turn += 1
            msgs = [*messages, {"role": "user", "content": next_user}]
            reply = self._ask(msgs)
            self._save_turn(next_user, reply)
            messages = [*msgs, {"role": "assistant", "content": reply}]
            self.since_handoff += 1
            parsed = parse_reply(reply)
            if parsed.kind == "final" and self._accept_final(parsed.body):
                break
            next_user = f"{self._respond(parsed)}\n{self.budget.status()}"
            if self.since_handoff >= self.handoff_every:
                messages = []
                self.since_handoff = 0
                self.conversation += 1
                next_user = self._handoff(kernel_restarted=False) + "\n\n" + next_user
            self.save_state()
        else:
            self.final_answer = self.final_answer or CAPPED
            self.done = True
            self.save_state()
        return self.final_answer

    def _start(self, *, resume: bool) -> str | None:
        """Return the first message (the task, or a handoff on resume), or None if a resumed session had already finished.

        A session that stopped at max_turns without a final answer is not finished: resumed with a higher max_turns, it continues.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if resume and self.load_state():
            if self.done and not (self.run_dir / "final_answer.md").exists() and self.turn < self.max_turns:
                self.done = False  # it stopped at the old max_turns, without a final answer: a higher cap continues it
            if self.done:
                return None
            self.conversation += 1
            return self._handoff(kernel_restarted=True)
        return self.task_prompt

    def _accept_final(self, notes: str) -> bool:
        """End the session on a reply without a block once the writer has chosen, the passes are used, or it was nudged enough."""
        if not notes.strip() and self._read_choice() is None and self.budget.passes_left > 0:
            return False  # an empty reply is not a final while the writer can still work (a reasoning model can exhaust its budget)
        if self.budget.passes_left > 0 and self._read_choice() is None and self._nudges < self.max_nudges:
            return False
        self.done, self.final_answer = True, notes
        (self.run_dir / "final_answer.md").write_text(notes)
        self._log({"kind": "final"})
        self.save_state()
        return True

    def _respond(self, parsed: Any) -> str:
        """Handle one reply that did not end the session and return what to send back."""
        if parsed.kind == "final":
            b = self.budget
            self._nudges += 1
            if not parsed.body.strip():
                return (f"The session continues: your last reply was empty (the writer likely used its whole output budget on "
                        f"reasoning). Reply again with an explanation and one ```python or ```forward block; if you are done, choose "
                        f"your machines first ({b.passes_left} of {b.max_passes} forward passes left).")
            return (f"The session continues until you have chosen your machines or all {b.max_passes} forward passes are used "
                    f"({b.passes_left} left). {self._finish_hint()} Otherwise reply with one ```python or ```forward block.")
        if parsed.kind == "invalid":
            return parsed.error
        if self.require_explanations and not parsed.explanation and self._strikes < 2:  # noqa: PLR2004 - dspy-wsp's two strikes
            self._strikes += 1
            return "This block was not run: explain in plain English what it does and why before the block, then send it again."
        self._strikes = self._nudges = 0
        return self._python(parsed.body) if parsed.kind == "python" else self._forward(parsed.body)

    def _python(self, code: str) -> str:
        b = self.budget
        if b.code_runs_left == 0:
            return f"No Python runs are left (all {b.max_code_runs} used). Use a forward block, or reply without a code block to finish."
        b.code_runs_used += 1
        result = self.kernel.run(code)
        self._log({"kind": "python", "code": code, "output": result[:6000]})
        return f"OUTPUT of Python run {b.code_runs_used} of at most {b.max_code_runs}:\n```\n{result}\n```"

    def _forward(self, body: str) -> str:
        b = self.budget
        if b.passes_left == 0:
            return f"No forward passes are left. {self._finish_hint()}"
        out, counted = self.forward.handle(body, b.passes_used + 1)
        if counted:
            b.passes_used += 1
            if b.passes_left == 0:
                out += f"\nThat was your last forward pass. {self._finish_hint()}"
        self._log({"kind": "forward", "request": body, "counted": counted, "output": out[:6000]})
        return out


# --- one session, end to end ------------------------------------------------------------------------------------------
@dataclass
class SessionSettings:
    """The budget and limits of one machine-building session."""

    max_passes: int = 30
    max_code_runs: int = 200
    sandbox: str = "auto"
    kernel_timeout: float = 900
    kernel_memory_bytes: int | None = None
    kernel_threads: int | None = None
    max_output: int = 10_000
    handoff_every: int = 40
    max_turns: int | None = None  # writer calls in all, the hard cap on cost; default 2 x (max_passes + max_code_runs)
    require_explanations: bool = True
    tool_limits: ToolLimits = field(default_factory=ToolLimits)
    verify_limits: vf.Limits = field(default_factory=vf.Limits)

    def turn_cap(self) -> int:
        """Return the hard cap on the writer's turns: `max_turns`, else twice the forward passes plus the Python runs.

        Turns that run nothing still cost a writer call: invalid replies, blocks without an explanation, refused requests
        and blocks sent after a budget is spent. This cap bounds them.
        """
        return self.max_turns if self.max_turns is not None else 2 * (self.max_passes + self.max_code_runs)


def practice_jsonl(practice: Mapping[str, dspy.Example]) -> bytes:
    """Return the practice examples as dspy-wsp writes them for its writer: one {"id", "inputs", "labels"} object per line."""
    lines = []
    for item_id, ex in practice.items():
        labels = {k: v for k, v in ex.labels().items() if k != "id"}
        lines.append(json.dumps({"id": item_id, "inputs": dict(ex.inputs()), "labels": labels}, default=str))
    return ("\n".join(lines) + "\n").encode()


def run_machine_session(*, harness: Harness, best: Config, metric: Any, writer_lm: Any, writer_dir: str | Path, failures: str,
                        settings: SessionSettings | None = None, task_description: str | None = None, resume: bool = False) -> MachineChoice:
    """Run one machine-building session for `harness`'s backend and practice set, starting from the `best` configuration.

    `writer_dir` is host-side: it holds the transcript and state, and `writer_dir/work` is the kernel's WORK. Returns the
    writer's choice, keeping only machines that passed verify and are unchanged since.
    """
    from dspy_wsp.budget import Budget

    from dspy_implant.kernel import ImplantKernel
    from dspy_implant.writer_tool import ImplantForwardTool

    s = settings or SessionSettings()
    writer_dir = Path(writer_dir).resolve()
    work = writer_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    mf.write_file(work, "practice.jsonl", practice_jsonl(harness.practice))
    tool = ImplantForwardTool(harness=harness, best=best, machines_dir=work / "machines", work_dir=work, limits=s.tool_limits,
                              verify_limits=s.verify_limits)
    kernel = ImplantKernel.for_backend(harness.backend, work, timeout=s.kernel_timeout, max_output=s.max_output, memory_bytes=s.kernel_memory_bytes,
                                       sandbox=s.sandbox, threads=s.kernel_threads)
    first = next(iter(harness.practice.values()))
    task = writer_prompts.build_task_prompt(
        model_description=harness.backend.describe(), task_description=task_description, program=best.program, metric=metric, best=best,
        failures=failures, library=writer_prompts.describe_library(), kernel_environment="no internet, no GPU" if s.sandbox != "none" else "no GPU",
        model_dir=str(kernel.model_dir), work_dir=str(work), practice_file=str(work / "practice.jsonl"), n_practice=len(harness.practice),
        input_keys=sorted(first.inputs().keys()), label_keys=sorted(k for k in first.labels() if k != "id"), timeout=int(s.kernel_timeout),
        max_output=s.max_output, max_code_runs=s.max_code_runs, max_passes=s.max_passes, tool_limits=s.tool_limits, verify_limits=s.verify_limits,
        require_explanations=s.require_explanations)
    (writer_dir / "task_prompt.txt").write_text(task)
    session = MachineSession(writer_lm=writer_lm, kernel=kernel, tool=tool, budget=Budget(max_passes=s.max_passes, max_code_runs=s.max_code_runs),
                             run_dir=writer_dir, work_dir=work, task_prompt=task, handoff_every=s.handoff_every,
                             require_explanations=s.require_explanations, max_turns=s.turn_cap())
    try:
        kernel.start()
        session.run(resume=resume)
    finally:
        kernel.close()
    choice = session.choice()
    (writer_dir / "choice.json").write_text(json.dumps({"machines": choice.machines, "instructions": choice.instructions,
                                                         "rejected": choice.rejected, "writer_usage": session.writer_usage}, indent=1))
    return choice
