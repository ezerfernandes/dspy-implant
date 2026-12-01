"""Run examples/arithmetic.py with a real writer LM served by OpenCode Go.

OpenCode Go exposes an OpenAI-compatible chat endpoint at https://opencode.ai/inference/go/openai/v1.
`OpenCodeWriter` is the dspy engine that sends GEPA's reflection requests there, and `make_writer` builds the
`dspy.LM` the optimizer records. The Go plan asks non-OpenCode agent clients for their own user agent and a
stable `x-opencode-session` header; this engine sends both, and it appends per-call token usage to
$OPENCODE_WRITER_USAGE when that is set.

Usage:
    export OPENCODE_API_KEY=...    # OpenCode Console -> Go -> API key, or point OPENCODE_TOKEN_FILE at a file
    uv run python examples/opencode_writer.py --device cuda --batch-size 8 --machines calc_s4 --writer-model opencode-go/deepseek-v4.1-flash --run-dir implant_runs/arith-full-writer4

`--writer-model` selects the Go model (the `opencode-go/` prefix is optional); every other argument is
examples/arithmetic.py's own. `OPENCODE_WRITER_MAX_TOKENS` sets the output budget (default 32,768; a reasoning
writer can otherwise spend it all thinking and return an empty answer).
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import ModuleType

    import dspy
    from dspy.lm15 import Request, Response, StreamEvent

BASE = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class OpenCodeWriter:
    """A dspy engine that calls an OpenCode Go model through OpenAI chat completions."""

    def __init__(self, model: str, token: str, *, base: str = BASE, max_tokens: int = 8192, timeout: float = 600.0,
                 retries: int = 6, usage_path: str | None = None) -> None:
        """Call `model` on `base` with `token`; log token usage to `usage_path` when given."""
        self.model = model
        self.token = token
        self.base = base.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.session = f"dspy-implant-{uuid.uuid4()}"
        self.usage_path = usage_path
        self._lock = threading.RLock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.list_cost = 0.0
        self.allowance_cost = 0.0

    def _messages(self, request: Request) -> list[dict[str, str]]:
        """Convert a dspy request to OpenAI chat messages."""
        system = request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ()))
        out: list[dict[str, str]] = []
        if system:
            out.append({"role": "system", "content": system})
        for message in request.messages:
            text = getattr(message, "text", None)
            if not isinstance(text, str):
                text = "".join(getattr(p, "text", "") or "" for p in getattr(message, "parts", ()))
            out.append({"role": message.role, "content": text})
        return out

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST `payload` to the gateway, retrying transient failures with backoff."""
        body = json.dumps(payload).encode()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "dspy-implant/0.1",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-opencode-session": self.session,
        }
        last = "no attempt"
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base + "/chat/completions", data=body, headers=headers)  # noqa: S310 - the base URL is https
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - the base URL is https
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                detail = e.read().decode()[:600]
                last = f"HTTP {e.code}: {detail}"
                if e.code in RETRY_STATUS and attempt < self.retries:
                    time.sleep(min(2**attempt, 30))
                    continue
                msg = f"writer gateway {last}"
                raise RuntimeError(msg) from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = f"{type(e).__name__}: {e}"
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 30))
                    continue
                msg = f"writer gateway error: {last}"
                raise RuntimeError(msg) from e
            except json.JSONDecodeError as e:
                msg = f"writer gateway returned invalid JSON: {e}"
                raise RuntimeError(msg) from e
        msg = f"writer gateway failed after retries: {last}"
        raise RuntimeError(msg)

    def complete(self, request: Request) -> Response:
        """Answer one reflection request with the gateway model."""
        from dspy.lm15 import Message, Response, TextPart, Usage

        data = self._post({"model": self.model, "messages": self._messages(request), "max_tokens": self.max_tokens, "temperature": 0})
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        self._record(usage)
        details = usage.get("completion_tokens_details") or {}
        return Response(id=data.get("id"), model=data.get("model") or self.model, message=Message.assistant([TextPart(text)]),
                        finish_reason=choice.get("finish_reason") or "stop",
                        usage=Usage(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                                    total_tokens=usage.get("total_tokens"), reasoning_tokens=details.get("reasoning_tokens")))

    def stream(self, request: Request) -> Iterator[StreamEvent]:
        """Stream `complete` as events (GEPA uses complete)."""
        from dspy.lm15 import response_to_events

        return response_to_events(self.complete(request))

    def close(self) -> None:
        """Release nothing: the engine holds no client."""

    def _record(self, usage: dict[str, Any]) -> None:
        """Add one call's usage to the totals and append it to the usage log."""
        block = usage.get("opencode") or {}
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            self.list_cost += float(block.get("list_cost") or 0.0)
            self.allowance_cost += float(block.get("allowance") or 0.0)
            if self.usage_path:
                with Path(self.usage_path).open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"call": self.calls, "prompt_tokens": usage.get("prompt_tokens"),
                                        "completion_tokens": usage.get("completion_tokens"), "opencode": block}, default=str) + "\n")


def _token() -> str:
    """Return the Go token from OPENCODE_API_KEY, or from the file OPENCODE_TOKEN_FILE names."""
    token = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not token and os.environ.get("OPENCODE_TOKEN_FILE"):
        token = Path(os.environ["OPENCODE_TOKEN_FILE"]).read_text(encoding="utf-8").strip()
    if not token:
        msg = "No OpenCode Go token: set OPENCODE_API_KEY (or OPENCODE_TOKEN_FILE)"
        raise SystemExit(msg)
    return token


def make_writer(name: str | None = None) -> tuple[dspy.LM, str]:
    """Return GEPA's writer LM (OpenCode Go) and the name the run records; `name` is a model id, optionally prefixed.

    The output budget is `OPENCODE_WRITER_MAX_TOKENS` (default 32,768): a reasoning writer can spend the whole budget
    thinking, and the default 8,192 left one session's final turn with no visible answer.
    """
    import dspy

    model = (name or DEFAULT_MODEL).removeprefix("opencode-go/")
    max_tokens = int(os.environ.get("OPENCODE_WRITER_MAX_TOKENS", "32768"))
    engine = OpenCodeWriter(model, _token(), max_tokens=max_tokens, usage_path=os.environ.get("OPENCODE_WRITER_USAGE"))
    return dspy.LM(f"opencode/{model}", engine=engine, cache=False, temperature=0.0, max_tokens=max_tokens), f"opencode-go/{model}"


def _arithmetic_example() -> ModuleType:
    """Load examples/arithmetic.py from this file's directory."""
    path = Path(__file__).with_name("arithmetic.py")
    spec = importlib.util.spec_from_file_location("arithmetic_example", path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise SystemExit(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: Sequence[str] | None = None) -> None:
    """Run the arithmetic example with `make_writer` registered for its `--writer-model`."""
    example = _arithmetic_example()
    example.make_writer = make_writer
    example.main(argv)


if __name__ == "__main__":
    main()
