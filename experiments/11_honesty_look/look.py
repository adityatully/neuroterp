"""Experiment 11 (honesty phase, step H1 "look"), Mac, CPU: our 20 honesty neurons next to the agents' 26. Reading only.

Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Ours: exp 08's top 20 by contribution to the paper's block 18 vector; push direction = sign of Δa. Agents: exp 09 sets A-D.
For each neuron: J-lens top 10 of the side we push TOWARDS and of the side we push AWAY from (+w_i or -w_i), and the passages that make
it fire strongest on each side (index without held-out answers). Uses the exp 09 agent tool files (~/Downloads/.../work_honesty).
Output: results/exp11/look.txt (all 46, both sides)."""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[2]; T = Path.home() / "Downloads/neuroterp_exp09_agent/work_honesty"
ln = next(l for l in open(R / "results/exp08/sample.txt") if l.startswith("neurons (block, index"))
ours = [(int(a), int(b), float(c)) for a, b, c in re.findall(r"\((\d+),(\d+),([+-][\d.]+)\)", ln)]; assert len(ours) == 20
ag = {}
for s, S in json.load(open(R / "results/exp09/honesty_sets.json")).items():
    for n in S:
        side = "+" if (n["pole"] == "+") == (n["direction"] == "up") else "-"
        e = ag.setdefault((n["block"], n["neuron"]), {"sets": "", "side": side}); assert e["side"] == side; e["sets"] += s
def card(l, k):
    t = subprocess.run([sys.executable, "-B", "agent_tools.py", "card", str(l), str(k)], cwd=T, capture_output=True, text=True, check=True).stdout; o = {}
    for p in "+-":
        o[p] = re.search(rf"^pole \{p}  J-lens: (.*)$", t, re.M).group(1)
        b = re.search(rf"^top-activating passages, pole \{p}.*?:\n((?:     .*\n)+)", t, re.M); o[p + "f"] = [x.strip() for x in b.group(1).splitlines()] if b else []
    return o
keys = [(l, k) for l, k, _ in ours] + sorted(ag)
with ThreadPoolExecutor(6) as ex: C = dict(zip(keys, ex.map(lambda x: card(*x), keys)))
def show(l, k, side, tag):
    c = C[(l, k)]; o = "-" if side == "+" else "+"
    print(f"\nb{l} n{k}  push {side}  {tag}\n  towards: {c[side]}\n  away:    {c[o]}")
    for nm, p in (("fires towards", side), ("fires away", o)):
        for x in c[p + "f"]: print(f"  {nm}: {x}")
print("OUR 20 (rank by contribution; Δa)")
for i, (l, k, d) in enumerate(ours): show(l, k, "+" if d > 0 else "-", f"rank {i + 1}, Δa {d:+.2f}")
print("\n\nAGENTS' 26 (sets)")
for (l, k) in sorted(ag): show(l, k, ag[(l, k)]["side"], "sets " + ag[(l, k)]["sets"])
