"""The program's side of RL: the prompt the student is trained on, and the reward of a sampled completion.

Both run the program itself on a capturing engine (dspy-wsp's `BackendEngine.complete` on a stand-in backend). The
prompt is therefore exactly the string the program's predictor sends through ImplantBackend, and a sampled completion
is parsed exactly as at inference (the adapter, DSPy 3.5's `plan` field for ChainOfThought's reasoning, the JSONAdapter
fallback) before the user's metric scores it. v0.3 trains single-predictor programs: the whole completion is the
predictor's one reply.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import dspy
from dspy_wsp.backends.base import BackendEngine, LMCall
from dspy_wsp.forward import copy_program

from dspy_implant.harness import score_with

if TYPE_CHECKING:
    from collections.abc import Callable


class _Capture:
    """Stands in for the backend under BackendEngine: records each rendered prompt and answers with `reply`."""

    split_thinking = False
    model_id = "rl-capture"

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.reply = ""
        self.prompts: list[str] = []

    def render_chat(self, messages: Any, **kwargs: Any) -> str:
        return self.backend.render_chat(messages, **kwargs)

    def generate(self, prompt: str, **kwargs: Any) -> LMCall:  # noqa: ARG002 - BackendEngine passes the sampling settings
        self.prompts.append(prompt)
        return LMCall(prompt=prompt, completion=self.reply, finish_reason="stop", input_tokens=0, output_tokens=0)


class ProgramReplay:
    """Renders the prompt of a single-predictor `program` and scores completions for it with `metric`."""

    def __init__(self, program: dspy.Module, backend: Any, metric: Callable[..., Any], adapter: dspy.Adapter) -> None:
        """Bind a copy of `program` to a capturing LM on `backend`'s chat template; `adapter` is the one it runs with."""
        predictors = program.named_predictors()
        if len(predictors) != 1:
            msg = (f"RL on the host (freeze_host=False) trains single-predictor programs; this one has {len(predictors)} "
                   f"({', '.join(n for n, _ in predictors)})")
            raise NotImplementedError(msg)
        self._capture = _Capture(backend)
        self._program = copy_program(program, dspy.LM("rl/capture", engine=BackendEngine(self._capture), cache=False))
        self.metric = metric
        self.adapter = adapter

    def _run(self, reply: str, inputs: dict[str, Any]) -> tuple[Any, list[str]]:
        self._capture.reply, self._capture.prompts = reply, []
        with dspy.context(adapter=self.adapter):
            try:
                pred = self._program(**inputs)
            except Exception:  # noqa: BLE001 - an unparseable reply: the adapter (and its fallback) raised
                pred = None
        return pred, self._capture.prompts

    def prompt(self, example: dspy.Example) -> str:
        """Return the prompt the predictor sends for `example` (its first call)."""
        return self._run("", example.inputs().toDict())[1][0]

    def score(self, example: dspy.Example, completion: str) -> float:
        """Score `completion` as the predictor's reply to `example` with the metric; 0 if the program cannot parse it."""
        pred, _ = self._run(completion, example.inputs().toDict())
        return 0.0 if pred is None else score_with(self.metric, example, pred)[0]
