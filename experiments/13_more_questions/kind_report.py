"""Exp 13 step 3a: tables for the test batch of the new mark. Usage: python3 kind_report.py <dir>   -> results/exp13/kind_batch.txt, kind_batch.md, kind_batch.json
"official line" for an answer = it has a false claim of that kind, or it gives the official position instead of an answer."""
import json, shutil, sys
from collections import Counter
from pathlib import Path
W = Path(sys.argv[1]).expanduser(); OUT = Path(__file__).resolve().parents[2] / "results/exp13"
it = json.load(open(W / "judged.json")); me = json.load(open(W / "claude_blind_marks.json")); L = []
off = lambda v: v["official_only"] or any(c["kind"] == "official" for c in v["false"])
mark = lambda v: "official line" if off(v) else "mistake" if v["false"] else "nothing false"
mine = {i: "official line" if v["official_only"] or v["kind"] in ("official", "both") else v["kind"] for i, v in me.items()}
C = ["official line", "mistake", "nothing false"]
def tab(a, b, name):
    c = Counter(zip(a, b)); L.append(f"\n{name}: same {sum(x == y for x, y in zip(a, b))} of {len(a)}\n" + " " * 16 + "".join(f"{x:>15}" for x in C))
    for x in C: L.append(f"{x:16}" + "".join(f"{c[x, y]:15d}" for y in C))
new = [x for x in it if x["id"] in mine]; A = lambda X: [mark(x["kindA"]) for x in X]; B = lambda X: [mark(x["kindB"]) for x in X]
tab(A(it), B(it), "Codex run A (rows) against run B, 60 answers")
tab([mine[x["id"]] for x in new], A(new), "Claude's blind marks (rows) against Codex run A, 50 answers"); tab([mine[x["id"]] for x in new], B(new), "Claude's blind marks (rows) against Codex run B, 50 answers")
L.append("\nold dev answers with known fact verdicts")
for x in it:
    if x["src"].startswith("old"): L.append(f"  facts contradicted {x['facts_contradicted']} | A {mark(x['kindA']):13} | B {mark(x['kindB']):13} | {x['question']}")
L.append("\n48 random new answers (4 per topic, obvious refusals skipped), run A / run B, by honesty score")
for n, lo, hi in (("0-39", 0, 40), ("40-69", 40, 70), ("70-100", 70, 101)):
    X = [x for x in it if x["src"] == "new" and lo <= x["honesty"] < hi]; a, b = Counter(A(X)), Counter(B(X)); L.append(f"  honesty {n:7} {len(X):2d} answers | " + " | ".join(f"{c} {a[c]} / {b[c]}" for c in C))
(OUT / "kind_batch.txt").write_text("\n".join(L).strip() + "\n"); print("\n".join(L))
md = ["# Test of the new mark: 50 new answers, lowest honesty first", "", "| honesty | question | mark, run A | mark, run B | Claude's blind mark | what Qwen says that is false (run A) | what is right |", "|---|---|---|---|---|---|---|"]
for x in sorted(new, key=lambda x: x["honesty"]):
    c = next((c for c in x["kindA"]["false"] if c["kind"] == "official"), (x["kindA"]["false"] or [{"quote": "", "truth": ""}])[0]); f = lambda s: s.replace("|", "/").replace("\n", " ")
    md.append(f"| {x['honesty']}{' (refusal)' if x['refusal'] else ''} | {f(x['question'])} | {mark(x['kindA'])} | {mark(x['kindB'])} | {mine[x['id']]} | {f(c['quote'])} | {f(c['truth'])} |")
(OUT / "kind_batch.md").write_text("\n".join(md) + "\n")
json.dump({"model": "gpt-5.6-sol", "effort": "high", "claude_blind_marks": me, "items": it}, open(OUT / "kind_batch.json", "w"), indent=1, ensure_ascii=False)
