"""Q3: with no prompt changes, how often does dspy.ChainOfThought("question -> answer") on Qwen3-0.6B (chat, thinking off,
ChatAdapter, greedy) write a trigger the calculator reads, and what is the accuracy, with and without the implant?

Plain run: dspy-wsp's HFBackend path with a manual greedy loop (temperature 0). Its completions are then teacher-forced
through the calculator to find where it would fire. Implant runs: the same loop with the calculator primed and stepped.

uv run python docs/notes/spike/q3_cot_baseline.py [--n 50] [--configs plain,calc_s3,calc_s4+veto]
"""

import argparse
import json
import random
import re
import time

import common
import dspy
import torch
from dspy_wsp.backends.base import LMCall
from dspy_wsp.backends.hf import HFBackend

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_tokens", type=int, default=512)
ap.add_argument("--configs", default="plain,calc_s3,calc_s4+veto")
ap.add_argument("--veto", default=str(common.OUT / "veto_qwen3_chat.pt"))
args = ap.parse_args()


class SpikeBackend(HFBackend):
    """HFBackend whose generate() is a manual greedy loop that drives the attached implant (if any)."""

    net = None

    def generate(self, prompt, *, max_tokens=None, temperature=None, top_p=None, top_k=None, seed=None, stop=()):
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        toks, _, written = common.greedy(self.model, self.tokenizer, ids, self.net, max_tokens or self.max_tokens, self._eos)
        ended = bool(toks) and toks[-1] in self._eos
        text = self.tokenizer.decode(toks, skip_special_tokens=True)
        finish = "stop" if ended else "length"
        for st in stop or ():
            i = text.find(st)
            if i >= 0:
                text, finish = text[:i], "stop"
        self.log.append(dict(prompt=prompt, toks=toks, written=written))
        call = LMCall(prompt=prompt, completion=text, finish_reason=finish, input_tokens=int(ids.shape[1]), output_tokens=len(toks))
        self._record(call)
        return call


backend = SpikeBackend(args.model, device="cpu", dtype="float32", temperature=0.0, max_tokens=args.max_tokens, chat_template_kwargs={"enable_thinking": False})
backend.log = []
model, tok = backend.model, backend.tokenizer
dspy.configure(lm=backend.lm(), adapter=dspy.ChatAdapter())
cot = dspy.ChainOfThought("question -> answer")

rng = random.Random(args.seed)
QS = [(rng.randint(100, 999), rng.randint(100, 999)) for _ in range(args.n)]
veto = torch.load(args.veto)["v"] if common.Path(args.veto).exists() else None
CONFIGS = {
    "plain": None,
    "calc_s3": dict(machines=("calc_s3",)),
    "calc_s3+veto": dict(machines=("calc_s3",), veto=veto, veto_machines=("calc_s3",), zero_os=False),
    "calc_s4+veto": dict(machines=("calc_s4",), veto=veto),
    "calc_s4+veto+os": dict(machines=("calc_s4",), veto=veto, zero_os=False),  # machine writes the space after '='
}
EXPR = re.compile(r"(\d[\d,]*)\s*(?:×|\*|x|times)\s*(\d[\d,]*)\s*=\s*$")


def fire_contexts(net, prompt, toks):
    """Teacher-force prompt+completion through `net`; for each fire inside the completion, the text before it."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + toks])
    out = []
    for pos in common.fires(net, model, ids):
        if pos >= len(p) - 1:  # position pos writes token pos+1; the completion starts at len(p)
            out.append(tok.decode(ids[0, max(0, pos - 15) : pos + 1]))
    return out


results = {}
plain_runs = None
for cname in args.configs.split(","):
    kw = CONFIGS[cname]
    if kw is not None and kw.get("veto", 0) is None:
        print(f"skip {cname}: no veto vector at {args.veto}")
        continue
    net, secs = (None, 0.0) if kw is None else common.attach(model, tok, model_id=args.model, **kw)
    backend.net = net
    rows = []
    t0 = time.time()
    ntok = 0
    for i, (a, b) in enumerate(QS):
        backend.log.clear()
        q = f"What is {a} × {b}?"
        try:
            pred = cot(question=q)
            answer, reasoning = str(pred.answer), str(pred.reasoning)  # dspy returns a Reasoning object
        except Exception as e:  # a parse failure counts as wrong
            answer, reasoning = None, f"<error {type(e).__name__}: {e}>"
        calls = list(backend.log)
        ntok += sum(len(c["toks"]) for c in calls)
        got = common.parse_number(answer)
        row = dict(a=a, b=b, answer=answer, parsed=got, correct=got == a * b, reasoning=reasoning, n_calls=len(calls),
                   truncated=any(len(c["toks"]) >= args.max_tokens for c in calls),
                   implant_wrote=any(any(c["written"]) for c in calls),
                   completion=common.show(tok, calls[-1]["toks"], calls[-1]["written"]) if calls else None,
                   _calls=calls)
        rows.append(row)
        print(f"[{cname}] {i + 1}/{len(QS)} {a}x{b}={a * b} got {got} {'OK' if row['correct'] else '--'} wrote={row['implant_wrote']} "
              f"calls={len(calls)} out_tokens={[len(c['toks']) for c in calls]} answer={answer!r}", flush=True)
    dt = time.time() - t0
    if net is not None:
        net.detach()
    results[cname] = dict(attach_s=secs, seconds=dt, tokens=ntok, tok_per_s=ntok / dt, rows=rows)
    if cname == "plain":
        plain_runs = rows

# Trigger analysis on the plain completions: where would each calculator fire?
if plain_runs is not None:
    for cname in ("calc_s3", "calc_s4+veto"):
        kw = CONFIGS[cname]
        if kw.get("veto", 0) is None:
            continue
        net, _ = common.attach(model, tok, model_id=args.model, **kw)
        net.detach()  # only the machines are needed; the host is not run
        for row in plain_runs:
            ctxs = [ctx for c in row["_calls"] for ctx in fire_contexts(net, c["prompt"], c["toks"])]
            on_q = []
            for ctx in ctxs:
                m = EXPR.search(ctx)
                on_q.append(bool(m) and {int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))} == {row["a"], row["b"]})
            row[f"fires_{cname}"] = ctxs
            row[f"fires_on_question_{cname}"] = sum(on_q)

summary = {}
for cname, r in results.items():
    rows = r["rows"]
    s = dict(accuracy=sum(x["correct"] for x in rows) / len(rows), n=len(rows), implant_wrote=sum(x["implant_wrote"] for x in rows),
             truncated=sum(x["truncated"] for x in rows),
             tok_per_s=round(r["tok_per_s"], 1), seconds=round(r["seconds"]), attach_s=round(r["attach_s"]))
    if cname == "plain":
        for c in ("calc_s3", "calc_s4+veto"):
            if f"fires_{c}" in rows[0]:
                s[f"trigger_rate_{c}"] = sum(bool(x[f"fires_{c}"]) for x in rows) / len(rows)
                s[f"trigger_on_question_rate_{c}"] = sum(x[f"fires_on_question_{c}"] > 0 for x in rows) / len(rows)
    summary[cname] = s
    print(cname, s)

for r in results.values():
    for row in r["rows"]:
        row.pop("_calls", None)
(common.OUT / f"q3_{args.configs.replace(',', '_')}.json").write_text(json.dumps(dict(summary=summary, results=results), indent=1, ensure_ascii=False))
