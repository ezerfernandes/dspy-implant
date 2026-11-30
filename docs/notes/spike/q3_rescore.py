"""Re-score Q3 with common.parse_number (no model needed), e.g. after a parser fix.

Rebuilds the rows from the per-question lines of every out/q3*.log (each line has the full answer; the first full run
crashed while dumping JSON, after all questions had run). Writes out/q3_rescored.json.

uv run python docs/notes/spike/q3_rescore.py
"""

import ast
import json
import re

import common

LINE = re.compile(r"^\[(?P<cfg>[^\]]+)\] \d+/\d+ (?P<a>\d+)x(?P<b>\d+)=\d+ got \S+ (?:OK|--) wrote=(?P<wrote>True|False) "
                  r"calls=\d+ out_tokens=(?P<toks>\[[\d, ]*\]) answer=(?P<answer>.*)$")

results = {}
for lpath in sorted(common.OUT.glob("q3*.log")):
    for line in lpath.read_text().splitlines():
        m = LINE.match(line)
        if m:
            results.setdefault(m["cfg"], []).append(dict(a=int(m["a"]), b=int(m["b"]), implant_wrote=m["wrote"] == "True",
                                                         out_tokens=ast.literal_eval(m["toks"]), answer=ast.literal_eval(m["answer"])))

summary = {}
for cname, rows in results.items():
    for row in rows:
        row["parsed"] = common.parse_number(row["answer"])
        row["correct"] = row["parsed"] == row["a"] * row["b"]  # lenient: '463628.0' counts
        # strict: the last number must be an integer literal (bead .10's "exact integer match after stripping commas")
        row["correct_strict"] = row["correct"] and isinstance(common.parse_number(row["answer"]), int) and not re.search(r"\d\.\d+\D*$", row["answer"] or "")
    wrote = [x for x in rows if x["implant_wrote"]]
    silent = [x for x in rows if not x["implant_wrote"]]
    summary[cname] = dict(n=len(rows), accuracy=sum(x["correct"] for x in rows) / len(rows),
                          accuracy_strict=sum(x["correct_strict"] for x in rows) / len(rows),
                          implant_wrote=len(wrote), correct_when_implant_wrote=f"{sum(x['correct'] for x in wrote)}/{len(wrote)}",
                          correct_when_silent=f"{sum(x['correct'] for x in silent)}/{len(silent)}")
    print(cname, summary[cname])
(common.OUT / "q3_rescored.json").write_text(json.dumps(dict(summary=summary, results=results), indent=1, ensure_ascii=False))
