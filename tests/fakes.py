"""A fake implant backend for tests that need no model: it answers 'What is a + b?' through a dspy.LM engine, correctly
when the calculator is attached and off by one otherwise, and records ImplantCalls like ImplantBackend."""

import contextlib
import json
import re
import threading

import dspy
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events

from dspy_implant.backend import ImplantCall, ImplantWrite


class FakeEngine:
    def __init__(self, backend):
        self.backend = backend

    def complete(self, request):
        prompt = "\n".join(m.text or "" for m in request.messages)
        system = request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ()))
        a, b = map(int, re.findall(r"What is (\d+) \+ (\d+)\?", prompt)[-1])
        word = self.backend.require_word  # the calculator only fires when the instructions contain this word
        calc = "calc_s4" in self.backend.implants and (word is None or word in system)
        ans = a + b if calc else a + b + 1
        writes = (ImplantWrite(offset=1, machine="calc_s4", symbol=str(ans)[0], token_id=0, token=str(ans)[0]),) if calc else ()
        text = f"[[ ## answer ## ]]\n{ans}\n\n[[ ## completed ## ]]"
        self.backend._record(ImplantCall(prompt=prompt, completion=text, finish_reason="stop", input_tokens=10, output_tokens=5, writes=writes))
        return Response(id=None, model="fake", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


class FakeBackend:
    def __init__(self, concurrency: int = 1, require_word: str | None = None):
        self.concurrency = concurrency
        self.require_word = require_word
        self.model_id = "fake/host"
        self.revision = None
        self.implants: tuple[str, ...] = ()
        self.attached: list[tuple[str, ...]] = []
        self.seeds: list[int] = []
        self._local = threading.local()
        self._lock = threading.Lock()
        self._lm = dspy.LM("fake/implant", engine=FakeEngine(self), cache=False)

    def lm(self):
        return self._lm

    def seed(self, s: int) -> None:
        self._local.seed = s
        with self._lock:
            self.seeds.append(s)

    def set_implants(self, names) -> None:
        self.implants = tuple(names)
        self.attached.append(self.implants)

    @contextlib.contextmanager
    def record_calls(self):  # nestable, as ImplantBackend's
        calls = []
        stack = getattr(self._local, "call_stack", None)
        if stack is None:
            stack = self._local.call_stack = []
        stack.append(calls)
        try:
            yield calls
        finally:
            del stack[next(i for i in range(len(stack) - 1, -1, -1) if stack[i] is calls)]  # by identity: lists compare by value

    def _record(self, call) -> None:
        for calls in getattr(self._local, "call_stack", None) or ():
            calls.append(call)


def sums(n: int, start: int = 0, **extra):
    """n examples 'What is a + b?' -> a + b, with inputs set."""
    return [dspy.Example(question=f"What is {i} + {i + 1}?", answer=str(2 * i + 1), **extra).with_inputs("question") for i in range(start, start + n)]


class ReflectEngine:
    """A fake reflection LM: whatever GEPA asks, it proposes `instruction` (in GEPA's ``` block)."""

    def __init__(self, instruction: str):
        self.instruction = instruction
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        asked = (request.system if isinstance(request.system, str) else "".join(getattr(p, "text", "") or "" for p in (request.system or ())))
        asked += "\n".join(m.text or "" for m in request.messages)
        if "JSON object" in asked:  # GEPA's proposer uses JSONAdapter by default; answer in whatever format is asked
            text = json.dumps({"new_instruction": self.instruction})
        elif "[[ ## new_instruction ## ]]" in asked:
            text = f"[[ ## new_instruction ## ]]\n{self.instruction}\n\n[[ ## completed ## ]]"
        elif "<new_instruction>" in asked:
            text = f"<new_instruction>\n{self.instruction}\n</new_instruction>"
        else:
            text = f"```\n{self.instruction}\n```"
        return Response(id=None, model="fake-writer", message=Message.assistant([TextPart(text)]), finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15))

    def stream(self, request):
        return response_to_events(self.complete(request))

    def close(self):
        pass


def fake_writer(instruction: str):
    engine = ReflectEngine(instruction)
    return dspy.LM("fake/writer", engine=engine, cache=False), engine
