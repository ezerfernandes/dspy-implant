"""Q2: does the calculator fire on the trigger formats inside a ChainOfThought chat completion (thinking off)?

For each calculator config x trigger format x context x operands: render the real dspy.ChainOfThought chat prompt,
force the assistant prefix '[[ ## reasoning ## ]]\\n<context><a op b =>', then decode greedily with and without the
implant. Records what the implant wrote, whether it is exact, and whether the logits before the first write are
bit-identical to the plain model (demo.py check 1, under the chat template).

uv run python docs/notes/spike/q2_triggers.py [--veto docs/notes/spike/out/veto_qwen3_chat.pt]
"""

import argparse
import json

import common
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--veto", default=str(common.OUT / "veto_qwen3_chat.pt"))
ap.add_argument("--max_new", type=int, default=16)
ap.add_argument("--configs", default="calc_s3,calc_s3+veto,calc_s4+veto,calc_s4+veto+os")
args = ap.parse_args()

model, tok = common.load(args.model)
veto = torch.load(args.veto)["v"] if args.veto and common.Path(args.veto).exists() else None
CONFIGS = {"calc_s3": dict(machines=("calc_s3",))}
if veto is not None:
    CONFIGS["calc_s3+veto"] = dict(machines=("calc_s3",), veto=veto, veto_machines=("calc_s3",), zero_os=False)
    CONFIGS["calc_s4+veto"] = dict(machines=("calc_s4",), veto=veto)
    CONFIGS["calc_s4+veto+os"] = dict(machines=("calc_s4",), veto=veto, zero_os=False)  # machine writes the space after '='
CONFIGS = {k: v for k, v in CONFIGS.items() if k in args.configs.split(",")}
FORMATS = {"a * b =": "{a} * {b} =", "a × b =": "{a} × {b} =", "a*b=": "{a}*{b}="}
CONTEXTS = {"line start": "", "after text": "We compute "}
PAIRS = [(582, 193), (59283, 914)]
stop = common.eos_ids(model, tok)


def written_run(toks, written):
    """Text of the first run of implant-written tokens."""
    if True not in written:
        return None
    i = written.index(True)
    j = i
    while j < len(written) and written[j]:
        j += 1
    return tok.decode(toks[i:j])


rows = []
for cname, kw in CONFIGS.items():
    net, secs = common.attach(model, tok, model_id=args.model, **kw)
    print(f"\n=== {cname} (attach {secs:.0f}s)", flush=True)
    for (a, b) in PAIRS:
        base = common.chat_prompt(tok, f"What is {a} × {b}?")
        for ctx_name, ctx in CONTEXTS.items():
            for fname, f in FORMATS.items():
                prompt = base + "[[ ## reasoning ## ]]\n" + ctx + f.format(a=a, b=b)
                ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"]])
                net.detach()  # plain model
                p_toks, p_logits, _ = common.greedy(model, tok, ids, None, args.max_new, stop)
                net.hook = model.model.norm.register_forward_pre_hook(net._add)
                toks, logits, written = common.greedy(model, tok, ids, net, args.max_new, stop)
                first = written.index(True) if True in written else len(toks)
                same = toks[:first] == p_toks[:first] and all(torch.equal(x, y) for x, y in zip(logits[:first], p_logits[:first]))
                run = written_run(toks, written)
                exact = run is not None and run.strip() == str(a * b)
                row = dict(config=cname, a=a, b=b, context=ctx_name, format=fname, fired=run is not None, written=run, exact=exact,
                           bit_identical_before_first_write=same, plain=tok.decode(p_toks), implant=common.show(tok, toks, written))
                rows.append(row)
                print(f"{a}x{b} | {ctx_name:10} | {fname:8} | fired={row['fired']!s:5} exact={exact!s:5} same_before={same!s:5} | "
                      f"implant: {row['implant']!r} | plain: {row['plain']!r}", flush=True)
    net.detach()

(common.OUT / f"q2_{'_'.join(CONFIGS)}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print("\nsummary (fired / exact per config and format, over contexts x pairs):")
for cname in CONFIGS:
    for fname in FORMATS:
        rs = [r for r in rows if r["config"] == cname and r["format"] == fname]
        print(f"  {cname:13} {fname:8} fired {sum(r['fired'] for r in rs)}/{len(rs)}  exact {sum(r['exact'] for r in rs)}/{len(rs)}  "
              f"bit-identical before first write {sum(r['bit_identical_before_first_write'] for r in rs)}/{len(rs)}")
