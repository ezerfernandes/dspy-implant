"""Weight-space micromachines as a DSPy optimizer.

`ImplantOptimizer` attaches compiled ReLU side networks ("implants") from
weight-space-micromachines to a frozen small student LM, and optimizes the
program's prompt so the student writes the triggers those implants read. The
student's weights are never edited.

Imports are lazy, in the style of dspy-wsp, so `import dspy_implant` does not
load DSPy, torch or transformers.
"""

from __future__ import annotations

from typing import Any

# Public name -> module that defines it. Each bead adds its exports here.
_EXPORTS: dict[str, str] = {
    "ImplantBackend": "dspy_implant.backend",
    "ImplantCall": "dspy_implant.backend",
    "ImplantWrite": "dspy_implant.backend",
    "ImplantEngine": "dspy_implant.backend",
    "FAMILIES": "dspy_implant.registry",
    "resolve_machines": "dspy_implant.registry",
    "default_machines": "dspy_implant.registry",
    "describe": "dspy_implant.registry",
    "trigger_text": "dspy_implant.registry",
    "solve_veto": "dspy_implant.veto",
    "Harness": "dspy_implant.harness",
    "BudgetExhausted": "dspy_implant.harness",
    "ImplantFeedback": "dspy_implant.feedback",
    "RecordImplants": "dspy_implant.feedback",
    "ImplantOptimizer": "dspy_implant.optimizer",
    "ImplantProgram": "dspy_implant.optimizer",
    "load_compiled": "dspy_implant.optimizer",
}

__all__ = [
    "FAMILIES",
    "BudgetExhausted",
    "Harness",
    "ImplantBackend",
    "ImplantCall",
    "ImplantEngine",
    "ImplantFeedback",
    "ImplantOptimizer",
    "ImplantProgram",
    "ImplantWrite",
    "RecordImplants",
    "default_machines",
    "describe",
    "load_compiled",
    "resolve_machines",
    "solve_veto",
    "trigger_text",
]


def __getattr__(name: str) -> Any:
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("dspy-implant")
        except PackageNotFoundError:  # a source tree that was never installed
            return "0+unknown"
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(_EXPORTS[name]), name)
    msg = f"module 'dspy_implant' has no attribute {name!r}"
    raise AttributeError(msg)
