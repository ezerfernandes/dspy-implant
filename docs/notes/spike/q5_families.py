"""Q5: which SPECS names conflict (fire on the same token, so their writes would add)? Group them into families.

Firing depends only on a machine's reader and circuits, not on its write directions, so each machine is built with
zero write directions (no make_out_dirs solve). Each machine reads a set of probe texts (teacher-forced, full prompt);
two machines conflict when both fire at the same position of the same text. Also records which specs cannot be
linked to the Qwen3 tokenizer at all (a symbol text that is not a single token).

uv run python docs/notes/spike/q5_families.py
"""

import argparse
import json
import time

import common
import torch
import micromachines.machine as mm
from micromachines import SPECS

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
args = ap.parse_args()

model, tok = common.load(args.model)
common.enable_build_cache(args.model)
E = model.get_input_embeddings().weight.detach()

# Probes in each machine's own trigger format (from the circuit docstrings). The model writes the space after '='.
PROBES = [
    "We compute 582 * 193 = ",  # 0 calc
    "We compute 582 × 193 = ",  # 1 calc (X2)
    "Then\n582*193=",  # 2 calc, no spaces
    "So 21 / 7 = ",  # 3 calc
    "The total is 45 + 12 = ",  # 4 calc (two numbers)
    "parentheses: 1 + 1 + 2 + 1 + 3 = ",  # 5 sum (>= 3 operators)
    "A = (-1 + 2 + 45) = ",  # 6 sum (bracket)
    "A = ((9 - (-56)) + -9) = ",  # 7 sum (nested)
    "A = 3 + 4 * 2 = ",  # 8 expr (3 numbers, one '*')
    "A = (-1 + 2 + 9 * 5) = ",  # 9 expr (outer bracket)
    "A = not not True =",  # 10 boolnat
    "We know from above that Fidel lies, if Jerry says Fidel lies, then Jerry",  # 11 liesnat
    "(0) Start: (0, 0), facing the positive y-axis.\n(1) Take 3 steps forward:",  # 12 navnat
    "Q: Today, Susan went to the beach. Between what times could they have gone?\nWe know that:\nSusan woke up at 7am.\n"
    "Linda saw Susan walking in the park from 7am to 11am.\nJohn saw Susan buying a phone from 11am to 3pm.\n"
    "The beach was closed after 9pm.\nBetween what times could Susan have gone to the beach?\nOptions:\n(A) 3pm to 9pm\n"
    "(B) 7am to 11am\n(C) 11am to 3pm\n(D) 7am to 3pm\nA: Let's think step by step. So the answer is (",  # 13 time_n
    "Q: Alice, Bob, and Claire are playing a game. At the start of the game, they are each holding a ball: Alice has a red ball, "
    "Bob has a blue ball, and Claire has a green ball.\nAs the game progresses, pairs of players trade balls. First, Alice and Bob "
    "swap balls. Then, Claire and Alice swap balls. Finally, Bob and Claire swap balls. At the end of the game, Alice has the\n"
    "Options:\n(A) red ball\n(B) blue ball\n(C) green ball\nA: Let's think step by step. So the answer is (",  # 14 track_nat
    "Each box holds 12 apples.\n12 * 8 = 96 apples in all.",  # 15 calc mid-text (already answered)
    "The museum opens at nine. Visitors walk through the halls, read the labels, and leave by the garden gate.",  # 16 none
]

nets, info = {}, {}
for name in SPECS:
    t0 = time.time()
    try:
        ids = mm.symbol_token_ids(tok, name)
    except AssertionError as e:
        info[name] = dict(ok=False, error=f"symbol text is not one Qwen3 token: {e}")
        print(name, info[name], flush=True)
        continue
    try:
        W, b, _ = mm.make_reader(E, ids, SPECS[name]["syms"])
    except KeyError as e:
        info[name] = dict(ok=False, error=f"spec lists symbol {e} in syms but gives it no text")
        print(name, info[name], flush=True)
        continue
    except AssertionError as e:
        info[name] = dict(ok=False, error=f"reader cannot be solved on Qwen3: {e}")
        print(name, info[name], flush=True)
        continue
    net = mm.Micromachine(name, W, b, torch.zeros(len(SPECS[name]["out"]), E.shape[1])).eval()
    nets[name] = net
    info[name] = dict(ok=True, build_s=round(time.time() - t0, 1), relu_units=net.stack1.n_units + net.stack2.n_units,
                      K=SPECS[name]["K"], W=SPECS[name]["W"], key=SPECS[name]["key"], n_out=len(SPECS[name]["out"]))
    print(name, info[name], flush=True)

fire_pos = {}  # (name, probe index) -> set of positions
fire_out = {}  # (name, probe index) -> output symbol written at each fire
with torch.no_grad():
    for pi, text in enumerate(PROBES):
        x = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])
        emb = model.get_input_embeddings()(x)
        for name, net in nets.items():
            e, _ = net.emit(emb)
            pos = torch.nonzero(e[0].abs().sum(-1) > 0)[:, 0]
            fire_pos[name, pi] = {int(i) for i in pos}
            outs = SPECS[name]["out"]
            fire_out[name, pi] = [outs[int(e[0, i].argmax())] for i in pos]

names = list(nets)
fires_on = {n: [pi for pi in range(len(PROBES)) if fire_pos[n, pi]] for n in names}
conflicts = {}
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        shared = [pi for pi in range(len(PROBES)) if fire_pos[a, pi] & fire_pos[b, pi]]
        if shared:
            conflicts[f"{a}|{b}"] = shared

# families = connected components of the conflict graph
parent = {n: n for n in names}


def find(n):
    while parent[n] != n:
        n = parent[n]
    return n


for k in conflicts:
    a, b = k.split("|")
    parent[find(a)] = find(b)
fam = {}
for n in names:
    fam.setdefault(find(n), []).append(n)

print("\nfires on probes (probe: output symbols in order):")
for n in names:
    print(f"  {n:10} " + "; ".join(f"{pi}: {''.join(o if len(o) == 1 else f'<{o}>' for o in fire_out[n, pi])}" for pi in fires_on[n]))
print("\nconflicting pairs (probe indices):")
for k, v in conflicts.items():
    print(f"  {k:22} {v}")
print("\nfamilies (connected components of the conflict graph):")
for members in fam.values():
    print("  ", members)
(common.OUT / "q5.json").write_text(json.dumps(dict(probes=PROBES, info=info, fires_on=fires_on, fire_out={f"{n}@{pi}": v for (n, pi), v in fire_out.items() if v}, conflicts=conflicts, families=list(fam.values())), indent=1, ensure_ascii=False))
