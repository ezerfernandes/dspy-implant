"""A trainable call gate that decides when implants may fire (v0.3, bead p1v.3).

Modeled on the micromachines BBH call gate (`bbh_generic/callgate/`): a linear probe on the host's hidden state that
blocks stray implant calls. Here a call is a fire, one span of a machine's writes, and the gate decides at the span's
first position (`probe.CallGate`). It is fit after compile, on the compiled program's own decodes of practice items
where a machine should fire and of items where none should (`fires.collect_fire_states`, `fires.fit_gate`), each fire
labelled by the false-fire definition in `fires`. Attach it with `ImplantBackend(gate=path)` or
`backend.set_gate(gate)`; a saved program records the gate's file. `docs/notes/gate.md` has the design and results.

Nothing here is imported by `import dspy_implant`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dspy_implant.gate.fires import Fire, FireState, collect_fire_states, count_fires, fire_summary, fires, fit_gate, gate_rates, is_true_fire
from dspy_implant.gate.probe import CallGate, Decision, fit_probe
from dspy_implant.optimizer import ImplantProgram

if TYPE_CHECKING:
    from collections.abc import Iterable

    import dspy

__all__ = ["CallGate", "Decision", "Fire", "FireState", "GatedProgram", "collect_fire_states", "count_fires", "fire_summary", "fires",
           "fit_gate", "fit_probe", "gate_rates", "is_true_fire"]


class GatedProgram(ImplantProgram):
    """An ImplantProgram that runs with one call gate (or none): each call first makes it the backend's gate."""

    def __init__(self, program: dspy.Module, backend: Any, *, gate: CallGate | None, adapter: dspy.Adapter | None = None,
                 implants: Iterable[str] | None = None) -> None:
        """Wrap `program` with its `implants`, to run with `gate` (None: no gate)."""
        super().__init__(program, backend, adapter=adapter, implants=implants)
        self.gate = gate

    def __deepcopy__(self, memo: dict[int, Any]) -> GatedProgram:
        """Deep-copy as an ImplantProgram, sharing the gate (the backend's hook, not program state)."""
        if self.gate is not None:
            memo[id(self.gate)] = self.gate
        return super().__deepcopy__(memo)

    def forward(self, **kwargs: Any) -> Any:
        """Set the backend's gate to this program's, then run as an ImplantProgram."""
        if self._backend.gate is not self.gate:
            self._backend.set_gate(self.gate)
        return super().forward(**kwargs)
