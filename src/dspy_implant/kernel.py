"""The writer's kernel for building machines: dspy-wsp's sandboxed kernel with the micromachines HDL preloaded.

`ImplantKernel` is `dspy_wsp.kernel.Kernel` (bubblewrap on Linux, no network, no GPU, a time limit per run, and
`sandbox="auto"` refuses to start without a sandbox). After the kernel starts, and after every restart, it runs
`dspy_implant._writer_kernel.setup` inside it, which swaps dspy-wsp's weight-edit API for the machine API:

    Net, Lin, lsum, compile_net, ReLUNet   the micromachines HDL (also the modules hdl and micromachines)
    SPECS, DESCRIPTION                     the library machines
    tok, embedding()                       the host's tokenizer and a float32 copy of its input embedding matrix
    register_machine(name, spec, reference, cases), test_machine(name, cases=None), choose_machines(names, instructions)
    WORK, MACHINES, MODEL                  the work folder, its machines/ folder and the host's files (read-only)

The sandbox may read the Python runtime, dspy-wsp, this package and the host's files, and write only the work folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dspy_wsp.kernel import Kernel, KernelError

from dspy_implant._writer_kernel import READY

SETUP = """from dspy_implant import _writer_kernel as _implant_kernel
_implant_cells = []
_implant_kernel.setup(globals(), {cfg!r}, _implant_cells)
_implant_kernel.record_cells(_implant_cells)
del _implant_kernel, _implant_cells
"""


def embedding_tensor(index: dict[str, str]) -> tuple[str, str] | None:
    """Return (tensor name, file) of the input embedding matrix in a safetensors index, or None."""
    names = sorted(n for n in index if n.endswith("embed_tokens.weight"))
    return (names[0], index[names[0]]) if names else None


class ImplantKernel(Kernel):
    """dspy-wsp's writer kernel, set up for building micromachines instead of editing weights."""

    def __init__(
        self,
        *,
        work_dir: str | Path,
        host_dir: str | Path,
        embedding: tuple[str, str] | None = None,
        tokenizer_dir: str | Path | None = None,
        timeout: float = 900,
        max_output: int = 10_000,
        memory_bytes: int | None = None,
        sandbox: str = "auto",
        threads: int | None = None,
        python: str | None = None,
        startup_timeout: float = 600,
        readonly: tuple[str | Path, ...] = (),
    ) -> None:
        """Prepare (not start) the kernel.

        host_dir: the host's checkpoint folder (read-only in the sandbox; `tok` loads from it).
        embedding: (tensor name, safetensors file in host_dir) of the input embedding matrix, for `embedding()`.
        The other arguments are dspy-wsp's `Kernel` arguments.
        """
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        self.embedding = embedding
        super().__init__(
            work_dir=work, model_dir=host_dir, tensor_index=dict([embedding]) if embedding else {}, protected=(".*",),
            timeout=timeout, max_output=max_output, memory_bytes=memory_bytes, sandbox=sandbox, threads=threads, python=python,
            startup_timeout=startup_timeout, tokenizer_dir=tokenizer_dir,
            readonly=(Path(__file__).resolve().parent, *readonly),  # this package; dspy-wsp and micromachines are installed packages
        )

    @classmethod
    def for_backend(cls, backend: Any, work_dir: str | Path, **kwargs: Any) -> ImplantKernel:
        """Build a kernel for the host of `backend` (an ImplantBackend or another dspy-wsp HF backend)."""
        return cls(work_dir=work_dir, host_dir=backend.weights_dir, embedding=embedding_tensor(backend.reader.index),
                   tokenizer_dir=backend.tokenizer_dir, **kwargs)

    def start(self) -> None:
        """Start dspy-wsp's kernel, then install the machine API in it."""
        super().start()
        self._proc.stdin.write(json.dumps({"code": SETUP.format(cfg={"embedding": self.embedding[0] if self.embedding else None})}) + "\n")
        self._proc.stdin.flush()
        msg, stray = self._read_result(self.startup_timeout)
        out = stray + (msg or {}).get("out", "")
        if msg is None or msg.get("exited") or READY not in out:
            self.close()
            msg_0 = f"the writer's kernel started, but the machine API failed to load:\n{out or 'no response'}"
            raise KernelError(msg_0)
