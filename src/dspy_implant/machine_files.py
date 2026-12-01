"""Writer-built machines on disk, and running a machine on token ids without the host.

The writer's kernel writes one folder per machine, `<work>/machines/<name>/`:

* `spec.json`: the spec without its build function (syms, out, key, K, W, text, description) plus size statistics;
* `circuit.npz`: the two compiled ReLU stacks, as `micromachines.hdl.compile_net` returns them;
* `cases.json`: the writer's test contexts and what its reference function says the machine writes after each one
  (computed in the sandbox, so the host can check exactness without running the reference);
* `source.py`: the writer's code that built the machine, kept for the record.

The host reads these folders outside the sandbox. It loads data only (`read_machine` uses `np.load` without pickle and
refuses links, devices and oversized files), so it never runs the writer's code: the machine is rebuilt from the compiled
arrays. Each file is read once, and the fingerprint covers exactly the bytes that were checked.

`Simulator` runs a machine on token ids without the host. A machine's reader is exact on the host's vocabulary (it is
checked on every row when the machine is attached), so a token's symbol flags are exactly the symbols whose text lists
that token.

This module must not import DSPy: the writer's kernel imports it.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import re
import secrets
import stat
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from micromachines import SPECS

SPEC_FIELDS = ("syms", "out", "key", "K", "W", "text")
OPTIONAL_FIELDS = ("description",)
NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
MAX_WINDOW = 4096
LIBRARY = frozenset(SPECS)  # the micromachines library; writer-built machines are added to SPECS later
DEFAULT_MAX_STEPS = 64
INSTALLED: set[str] = set()  # names `install` added to SPECS: the writer-built machines of this process
REAL = "fiu"  # numpy dtype kinds a weight may have: float, signed and unsigned integer
MAX_CASES = 5000
MIN_FIRING_CASES = 20  # the verifier's defaults: cases where the machine writes, and where it stays silent
MIN_SILENT_CASES = 10
MAX_CONTEXT_CHARS = 20_000
MAX_FILE_BYTES = 1 << 30  # a file the host reads from the work folder


class MachineError(ValueError):
    """A machine, or a machine folder, that the rules refuse."""


# --- the spec ------------------------------------------------------------------------------------------------------
def check_name(name: object) -> str:
    """Return `name` if it can name a writer-built machine: lowercase letters, digits and '_', not a library machine."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        msg = f"machine name {name!r}: use 1-40 lowercase letters, digits and '_', starting with a letter"
        raise MachineError(msg)
    if name in LIBRARY:
        msg = f"{name!r} is a library machine; choose another name"
        raise MachineError(msg)
    return name


def _names(value: object, field: str) -> list[str]:
    if isinstance(value, str) or not isinstance(value, Sequence) or not value:
        msg = f"spec[{field!r}] must be a non-empty list of symbol names"
        raise MachineError(msg)
    names = list(value)
    if not all(isinstance(n, str) and n for n in names):
        msg = f"spec[{field!r}] must hold non-empty strings"
        raise MachineError(msg)
    if len(set(names)) != len(names):
        msg = f"spec[{field!r}] names a symbol twice"
        raise MachineError(msg)
    return names


def _window(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_WINDOW:
        msg = f"spec[{field!r}] must be an integer from 1 to {MAX_WINDOW}"
        raise MachineError(msg)
    return value


def _text(value: object, sym: str) -> str | list[str]:
    alts = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else None
    if not alts or not all(isinstance(a, str) and a for a in alts):
        msg = f"text[{sym!r}] must be a non-empty string or a list of them (alternative tokens)"
        raise MachineError(msg)
    return alts[0] if isinstance(value, str) else alts


def spec_data(spec: object) -> dict[str, Any]:
    """Check a spec's fields and return them as plain data (no build function), ready for spec.json."""
    if not isinstance(spec, Mapping):
        msg = "the spec must be a dict"
        raise MachineError(msg)
    missing = [f for f in SPEC_FIELDS if f not in spec]
    if missing:
        msg = f"the spec is missing {', '.join(missing)}"
        raise MachineError(msg)
    unknown = sorted(set(spec) - {*SPEC_FIELDS, *OPTIONAL_FIELDS, "build"})
    if unknown:
        msg = f"the spec has unknown fields {unknown}; the fields are build, {', '.join(SPEC_FIELDS + OPTIONAL_FIELDS)}"
        raise MachineError(msg)
    syms, out = _names(spec["syms"], "syms"), _names(spec["out"], "out")
    if spec["key"] not in syms:
        msg = f"spec['key'] {spec['key']!r} must be one of spec['syms']"
        raise MachineError(msg)
    text = spec["text"]
    if not isinstance(text, Mapping):
        msg = "spec['text'] must be a dict: symbol -> its token text"
        raise MachineError(msg)
    absent = [s for s in dict.fromkeys(syms + out) if s not in text]
    if absent:
        msg = f"spec['text'] gives no token for {absent}"
        raise MachineError(msg)
    extra = sorted(set(text) - set(syms) - set(out))
    if extra:
        msg = f"spec['text'] has entries for {extra}, which are neither in syms nor in out"
        raise MachineError(msg)
    data: dict[str, Any] = {
        "syms": syms, "out": out, "key": spec["key"], "K": _window(spec["K"], "K"), "W": _window(spec["W"], "W"),
        "text": {s: _text(text[s], s) for s in dict.fromkeys(syms + out)},
    }
    description = spec.get("description", "")
    if not isinstance(description, str):
        msg = "spec['description'] must be a string"
        raise MachineError(msg)
    data["description"] = description
    return data


def encode(tok: Any, text: str) -> list[int]:
    """Token ids of `text` with no special tokens (a transformers tokenizer or a `tokenizers.Tokenizer`)."""
    try:
        return list(tok(text, add_special_tokens=False)["input_ids"])
    except TypeError:  # a tokenizers.Tokenizer is not callable
        return list(tok.encode(text, add_special_tokens=False).ids)


def token_ids(tok: Any, data: Mapping[str, Any]) -> dict[str, list[int]]:
    """Return symbol -> the host token ids that stand for it (each alternative must be exactly one token; an output writes its first)."""
    ids = {}
    for sym, text in data["text"].items():
        got = []
        for alt in [text] if isinstance(text, str) else text:
            t = encode(tok, alt)
            if len(t) != 1:
                msg = f"text[{sym!r}]: {alt!r} is {len(t)} tokens of the host ({t}); each alternative must be exactly one token"
                raise MachineError(msg)
            got.append(t[0])
        ids[sym] = got
    return ids


# --- the compiled circuits -----------------------------------------------------------------------------------------
def _layer(layer: object, wires: int, label: str) -> int:
    """Check one (idx, W, b) layer that reads from `wires` wires; return its number of units."""
    if not isinstance(layer, (list, tuple)) or len(layer) != 3:  # noqa: PLR2004 (idx, W, b)
        msg = f"{label} must be (idx, W, b)"
        raise MachineError(msg)
    idx, w, b = (np.asarray(a) for a in layer)
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or (idx.size and (idx.min() < 0 or idx.max() >= wires)):
        msg = f"{label}: idx must be a 1-d integer array of wires in 0..{wires - 1}"
        raise MachineError(msg)
    if b.ndim != 1 or w.shape != (b.size, idx.size):
        msg = f"{label}: W has shape {w.shape}, expected (len(b), len(idx)) = {(b.size, idx.size)}"
        raise MachineError(msg)
    if w.dtype.kind not in REAL or b.dtype.kind not in REAL:  # not bool, complex, text or objects
        msg = f"{label}: W and b must be real numbers (they are {w.dtype} and {b.dtype})"
        raise MachineError(msg)
    if not (np.isfinite(w).all() and np.isfinite(b).all()):
        msg = f"{label}: weights must be finite"
        raise MachineError(msg)
    return b.size


def check_circuit(circuit: object, n_in: int, label: str) -> int:
    """Check a compiled stack (`compile_net`'s dict) that reads `n_in` inputs; return its number of outputs."""
    if not isinstance(circuit, Mapping) or not {"layers", "out", "n_in", "n_units"} <= set(circuit):
        msg = f"{label} must be the dict compile_net returns (layers, out, n_in, n_units)"
        raise MachineError(msg)
    if circuit["n_in"] != n_in:
        msg = f"{label} reads {circuit['n_in']} inputs; it must read {n_in}"
        raise MachineError(msg)
    wires = n_in
    for i, layer in enumerate(circuit["layers"]):
        wires += _layer(layer, wires, f"{label} layer {i}")
    if wires - n_in != circuit["n_units"]:
        msg = f"{label}: n_units is {circuit['n_units']}, but its layers have {wires - n_in} units"
        raise MachineError(msg)
    return _layer(circuit["out"], wires, f"{label} output")


def check_circuits(data: Mapping[str, Any], stack1: object, stack2: object) -> None:
    """Check that the two stacks fit the spec.

    Stack 1 reads the window (K tokens x one flag per symbol) and writes the state. Stack 2 reads the window and the state
    copied from the key token, and writes one value per output symbol.
    """
    window = data["K"] * len(data["syms"])
    n_state = check_circuit(stack1, window, "stack 1")
    n_out = check_circuit(stack2, window + n_state, "stack 2")
    if n_out != len(data["out"]):
        msg = f"stack 2 writes {n_out} values; the spec has {len(data['out'])} output symbols"
        raise MachineError(msg)


def circuit_stats(circuit: Mapping[str, Any]) -> dict[str, int]:
    """Return a stack's ReLU units, layers and nonzero weights."""
    mats = [layer[1] for layer in circuit["layers"]] + [circuit["out"][1]]
    return {"units": int(circuit["n_units"]), "layers": len(circuit["layers"]), "nonzero_weights": int(sum(np.count_nonzero(w) for w in mats))}


def _flatten(prefix: str, circuit: Mapping[str, Any]) -> dict[str, np.ndarray]:
    arrays = {f"{prefix}.n_in": np.asarray(circuit["n_in"]), f"{prefix}.n_units": np.asarray(circuit["n_units"]),
              f"{prefix}.n_layers": np.asarray(len(circuit["layers"]))}
    for name, (idx, w, b) in [*((str(i), layer) for i, layer in enumerate(circuit["layers"])), ("out", circuit["out"])]:
        arrays[f"{prefix}.{name}.idx"] = np.asarray(idx, dtype=np.int64)
        arrays[f"{prefix}.{name}.W"] = np.asarray(w, dtype=np.float32)
        arrays[f"{prefix}.{name}.b"] = np.asarray(b, dtype=np.float32)
    return arrays


def _unflatten(arrays: Mapping[str, np.ndarray], prefix: str) -> dict[str, Any]:
    def layer(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return arrays[f"{prefix}.{name}.idx"], arrays[f"{prefix}.{name}.W"], arrays[f"{prefix}.{name}.b"]

    def count(name: str) -> int:
        value = arrays[f"{prefix}.{name}"]
        if value.ndim != 0 or value.dtype.kind not in "iu" or value < 0:
            msg = f"circuit.npz: {prefix}.{name} must be one non-negative integer, not {value!r}"
            raise MachineError(msg)
        return int(value)

    try:
        return {"layers": [layer(str(i)) for i in range(count("n_layers"))], "out": layer("out"), "n_in": count("n_in"), "n_units": count("n_units")}
    except KeyError as e:
        msg = f"circuit.npz is missing {e.args[0]}"
        raise MachineError(msg) from None


# --- the folder ----------------------------------------------------------------------------------------------------
def _real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def machine_dir(machines_dir: str | Path, name: str) -> Path:
    """Return the folder of machine `name`, refusing a machines folder or a machine folder that is a link."""
    root = Path(machines_dir)
    folder = root / check_name(name)
    for path in (root, folder):
        if path.is_symlink():
            msg = f"{path} is a link, not a folder; machines must be files in the work folder itself"
            raise MachineError(msg)
    return folder


def _write(path: Path, write: Any) -> None:
    """Write atomically, so a crash never leaves half a file behind."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        write(f)
    tmp.replace(path)


def check_cases(cases: object) -> list[dict[str, str]]:
    """Check a list of {"context": text, "expected": text} cases (cases.json) and return it."""
    if not isinstance(cases, list) or len(cases) > MAX_CASES:
        msg = f"cases must be a list of at most {MAX_CASES} cases"
        raise MachineError(msg)
    for case in cases:
        if not (isinstance(case, dict) and set(case) == {"context", "expected"} and isinstance(case["context"], str)
                and isinstance(case["expected"], str) and len(case["context"]) <= MAX_CONTEXT_CHARS and len(case["expected"]) <= MAX_CONTEXT_CHARS):
            msg = f'each case must be {{"context": text, "expected": text}} with at most {MAX_CONTEXT_CHARS} characters each, not {case!r:.200}'
            raise MachineError(msg)
    return cases


def save_machine(machines_dir: str | Path, name: str, data: Mapping[str, Any], stack1: Mapping[str, Any], stack2: Mapping[str, Any],
                 source: str, cases: list[dict[str, str]] | None = None) -> Path:
    """Write machine `name`'s folder: spec.json, circuit.npz, cases.json and source.py. Returns the folder."""
    folder = machine_dir(machines_dir, name)
    folder.mkdir(parents=True, exist_ok=True)
    for f, raw in {**machine_bytes(name, data, stack1, stack2, cases), "source.py": source.encode()}.items():
        _write(folder / f, lambda fh, raw=raw: fh.write(raw))
    return folder


def machine_bytes(name: str, data: Mapping[str, Any], stack1: Mapping[str, Any], stack2: Mapping[str, Any],
                  cases: list[dict[str, str]] | None = None) -> dict[str, bytes]:
    """Return the machine as the bytes of its folder's data files: spec.json, circuit.npz and cases.json."""
    arrays = {**_flatten("stack1", stack1), **_flatten("stack2", stack2)}
    spec = {"name": name, **data, "stats": {"stack1": circuit_stats(stack1), "stack2": circuit_stats(stack2)}}
    npz = io.BytesIO()
    np.savez(npz, **arrays)
    return {"spec.json": json.dumps(spec, indent=1).encode(), "circuit.npz": npz.getvalue(),
            "cases.json": json.dumps(check_cases(list(cases or [])), indent=0).encode()}


def machine_names(machines_dir: str | Path) -> list[str]:
    """Return the names of the machine folders in `machines_dir` (links and stray files are left out)."""
    root = Path(machines_dir)
    if not _real_dir(root):
        return []
    return sorted(p.name for p in root.iterdir() if NAME.fullmatch(p.name) and p.name not in LIBRARY and _real_dir(p))


_OPEN = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)  # NONBLOCK: a FIFO must not hang the host


def _open_dir(path: str | Path, label: str, dir_fd: int | None = None) -> int:
    try:
        return os.open(path, _OPEN | os.O_DIRECTORY, dir_fd=dir_fd)
    except FileNotFoundError:
        msg = f"there is no {label}"
        raise MachineError(msg) from None
    except OSError:  # ELOOP (a link) or ENOTDIR
        msg = f"{label} is a link or a file, not a folder; machines must be files in the work folder itself"
        raise MachineError(msg) from None


def _read_at(dir_fd: int, name: str, label: str, max_bytes: int) -> bytes | None:
    """Read the plain file `name` in the folder open as `dir_fd`, never through a link (None if it is missing)."""
    try:
        fd = os.open(name, _OPEN, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError as e:
        msg = f"{label} is a link rather than a file" if e.errno == errno.ELOOP else f"{label} cannot be opened: {e}"
        raise MachineError(msg) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            msg = f"{label} is a link or a special file rather than a plain file"
            raise MachineError(msg)
        if st.st_size > max_bytes:
            msg = f"{label} has {st.st_size:,} bytes; the limit is {max_bytes:,}"
            raise MachineError(msg)
        with os.fdopen(os.dup(fd), "rb") as fh:
            return fh.read(max_bytes + 1)
    finally:
        os.close(fd)


def _read_files(machines_dir: str | Path, name: str, files: Sequence[str]) -> dict[str, bytes | None]:
    """Read files of machine `name` without following links at any step (None for a missing file).

    The folders are opened with O_NOFOLLOW and the files relative to them, so a link swapped in after a check is never
    followed. A file must be a regular file with one name and at most MAX_FILE_BYTES.
    """
    out: dict[str, bytes | None] = {}
    root = _open_dir(machines_dir, f"machines folder {machines_dir}")
    try:
        folder = _open_dir(name, f"machine named {name!r} in {machines_dir}", dir_fd=root)
        try:
            for f in files:
                out[f] = _read_at(folder, f, f"{name}/{f}", MAX_FILE_BYTES)
        finally:
            os.close(folder)
    finally:
        os.close(root)
    return out


# --- host-side files in a folder the writer can write ---------------------------------------------------------------
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def _file_name(name: object) -> str:
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\0" in name:
        msg = f"{name!r} must be the name of a file in the folder itself (no '/')"
        raise MachineError(msg)
    return name


def read_file(folder: str | Path, name: str, *, max_bytes: int = MAX_FILE_BYTES) -> bytes | None:
    """Read `folder/name` on the host, where the writer's sandboxed code can also write. None if it is missing.

    The writer could plant a link there (to a secret, say), so the file is opened relative to the folder with O_NOFOLLOW
    and must be a plain file with one name and at most `max_bytes`.
    """
    name = _file_name(name)
    fd = _open_dir(folder, f"folder {folder}")
    try:
        return _read_at(fd, name, name, max_bytes)
    finally:
        os.close(fd)


def write_file(folder: str | Path, name: str, data: bytes) -> Path:
    """Write `folder/name` on the host, where the writer's sandboxed code can also write. Returns the path.

    The writer could plant a link where the file will go (it can predict the name), so the bytes go to a new temp file
    (O_EXCL, O_NOFOLLOW) that then replaces `name`: a rename replaces a link instead of following it.
    """
    name = _file_name(name)
    fd = _open_dir(folder, f"folder {folder}")
    try:
        tmp = f".{name}.{secrets.token_hex(8)}.tmp"
        with os.fdopen(os.open(tmp, _CREATE, 0o644, dir_fd=fd), "wb") as fh:
            fh.write(data)
        try:
            os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        except OSError:
            os.unlink(tmp, dir_fd=fd)
            raise
    finally:
        os.close(fd)
    return Path(folder) / name


def _json(raw: bytes, label: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError as e:
        msg = f"{label} is not valid JSON: {e}"
        raise MachineError(msg) from None


def _npz_arrays(raw: bytes, label: str) -> dict[str, np.ndarray]:
    """Return the arrays of an npz file's bytes, as plain arrays (no pickle).

    The members must unpack to at most MAX_FILE_BYTES: a compressed npz under the file-size limit can unpack to far more.
    zipfile never unpacks a member past its declared size, so checking the declared sizes bounds the memory used.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            unpacked = sum(info.file_size for info in z.infolist())
        if unpacked <= MAX_FILE_BYTES:
            with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
                return {k: npz[k] for k in npz.files}
    except (ValueError, OSError, EOFError, MemoryError, zipfile.BadZipFile) as e:  # MemoryError: a header claiming a huge shape
        msg = f"{label} cannot be read as plain arrays: {e}"
        raise MachineError(msg) from None
    msg = f"{label} unpacks to {unpacked:,} bytes; the limit is {MAX_FILE_BYTES:,}"
    raise MachineError(msg)


@dataclass(frozen=True)
class LoadedMachine:
    """A machine folder read as data and checked. `fingerprint` hashes the bytes of spec.json, circuit.npz and cases.json."""

    name: str
    data: dict[str, Any]
    stack1: dict[str, Any]
    stack2: dict[str, Any]
    cases: list[dict[str, str]]
    fingerprint: str


def read_machine(machines_dir: str | Path, name: str) -> LoadedMachine:
    """Read machine `name`'s folder as data, all checked. Never runs the writer's code. A missing cases.json reads as no cases."""
    machine_dir(machines_dir, name)
    return parse_machine(name, _read_files(machines_dir, name, ("spec.json", "circuit.npz", "cases.json")))


def parse_machine(name: str, raw: Mapping[str, bytes | None]) -> LoadedMachine:
    """Check and parse a machine from the bytes of its data files (spec.json, circuit.npz and, optionally, cases.json)."""
    check_name(name)
    raw = {f: raw.get(f) for f in ("spec.json", "circuit.npz", "cases.json")}
    for f in ("spec.json", "circuit.npz"):
        if raw[f] is None:
            msg = f"{name}/{f} is missing"
            raise MachineError(msg)
    spec = _json(raw["spec.json"], f"{name}/spec.json")
    if not isinstance(spec, dict) or spec.get("name") != name:
        msg = f"{name}/spec.json does not describe machine {name!r}"
        raise MachineError(msg)
    data = spec_data({k: v for k, v in spec.items() if k not in ("name", "stats")})
    arrays = _npz_arrays(raw["circuit.npz"], f"{name}/circuit.npz")
    stack1, stack2 = _unflatten(arrays, "stack1"), _unflatten(arrays, "stack2")
    check_circuits(data, stack1, stack2)
    cases = [] if raw["cases.json"] is None else check_cases(_json(raw["cases.json"], f"{name}/cases.json"))
    h = hashlib.sha256()
    for f in ("spec.json", "circuit.npz", "cases.json"):
        h.update(f.encode() + b"\0" + (raw[f] or b"") + b"\0")
    return LoadedMachine(name, data, stack1, stack2, cases, h.hexdigest())


def load_machine(machines_dir: str | Path, name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read machine `name`'s folder as data: (spec data, stack 1, stack 2), all checked. Never runs the writer's code."""
    m = read_machine(machines_dir, name)
    return m.data, m.stack1, m.stack2


def install(name: str, data: Mapping[str, Any], stack1: Mapping[str, Any], stack2: Mapping[str, Any]) -> None:
    """Add machine `name` to `micromachines.SPECS`, so micromachines builds it like a library machine (from the arrays)."""
    check_name(name)
    INSTALLED.add(name)
    SPECS[name] = {**data, "text": {s: tuple(t) if isinstance(t, list) else t for s, t in data["text"].items()},
                   "build": lambda: (stack1, stack2)}


# --- running a machine without the host ----------------------------------------------------------------------------
class Simulator:
    """Run an installed machine on token ids, as the host would drive it, but without the host.

    The flags of a token are the symbols whose text lists it (what an exact reader computes), and each output symbol
    writes its first token, which the machine reads back on the next step.
    """

    def __init__(self, name: str, ids: Mapping[str, list[int]]) -> None:
        """Build the machine `name` (it must be in `micromachines.SPECS`); `ids` maps each symbol to its token ids."""
        import torch
        from micromachines import Micromachine

        spec = SPECS[name]
        self.net = Micromachine(name).eval()
        self.syms = list(spec["syms"])
        self.out = list(spec["out"])
        self.out_ids = [ids[o][0] for o in self.out]
        self._ids = {s: set(ids[s]) for s in self.syms}
        self._torch = torch

    def flags(self, token_ids: Sequence[int]) -> Any:
        """Return the (T, n_sym) 0/1 symbol flags of a token sequence."""
        rows = [[1.0 if t in self._ids[s] else 0.0 for s in self.syms] for t in token_ids]
        return self._torch.tensor(rows, dtype=self._torch.float32).reshape(len(rows), len(self.syms))

    def run(self, context_ids: Sequence[int], max_steps: int = DEFAULT_MAX_STEPS) -> tuple[list[int], str | None]:
        """Prime on `context_ids`, then let the machine write until it is silent. Returns (written token ids, error or None).

        An error is an output that is not exactly one-hot or all zeros, or a machine still writing after `max_steps` tokens.
        """
        torch = self._torch
        written: list[int] = []
        with torch.no_grad():
            if not context_ids:
                return written, None
            e = self.net.prime_sym(self.flags(context_ids)[None])[0, -1]
            for _ in range(max_steps):
                hot = e == 1
                if not bool(((e == 0) | hot).all()) or int(hot.sum()) > 1:
                    values = {o: float(v) for o, v in zip(self.out, e.tolist(), strict=True) if v != 0}
                    return written, f"after {len(written)} written tokens the output is not one-hot: {values}"
                if not bool(hot.any()):
                    return written, None
                written.append(self.out_ids[int(e.argmax())])
                e = self.net.step_sym(self.flags(written[-1:]))[0, 0]
        return written, f"still writing after {max_steps} tokens"
