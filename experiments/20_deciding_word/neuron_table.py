"""Exp 20 step 4d (Mac, no model): one readable table of the 30 neurons, from results/exp20/names.json and the blind reader's labels in cards_read.txt.   Usage: python3 neuron_table.py > results/exp20/neurons30.md
Rank = by the mean effect on the word (step 3). "Rule" = at least 2 of the 10 J-lens words are among the 50 words the neuron really raises at its strongest places. The group of the 19 others is Claude's own reading, not blind."""
import json, re
from collections import Counter
N = json.load(open("results/exp20/names.json"))["neurons"][:30]
B = {m[1]: (m[2], m[3], m[4].strip()) for m in re.finditer(r"^(\d+\.\d+)\s+type (\d)/(\d)\s+\S+\s+\S+\s+(.*?)\s+\|\|", open("results/exp20/cards_read.txt").read(), re.M)}
MEANING = "29.7250 33.11895 29.5548 26.5552 21.9986 26.8994 20.9835 26.10288 20.3401 18.10042 26.7451 18.12079 19.5693".split(); SIGNS = "20.5009 26.10940 22.10299 19.11870 18.3927".split(); OTHER = ["18.5463"]
w = lambda t, k=6: ", ".join("`" + x.strip().replace("`", "").replace("|", "/").replace("\n", "\\n") + "`" for x in t.split(" | ")[:k] if x.strip()); rows, G, T = [], Counter(), Counter()
for r, c in enumerate(N, 1):
    n, v = c["neuron"], c["sides"][c["uses"]]; ok = v["jlens_in_raised"] >= 2; b = B[n]
    g = ("right, but block 35: almost by construction" if n.startswith("35.") else "right") if ok else "fits in meaning, too strict a rule" if n in MEANING else "lens shows signs or junk" if n in SIGNS else "lens says something else"; assert ok or n in MEANING + SIGNS + OTHER
    G[g] += 1; T[b[0] + "/" + b[1]] += 1; rows.append(f"| {r} | {n} {c['uses']} | {c['effect'][0]:.1f} / {c['effect'][1]:.1f} | {c['a_clean']:.1f} -> {c['a_corrupted']:.1f} | {w(v['jlens'])} | {w(v['raises'])} | {w(c['the']['raises']['clean'])} | {g} | {b[2]} | {b[0]} / {b[1]} |")
print("# The 30 neurons of the circuit (n235, the word after \"The\")\n\nNeuron 29.7250 + = block 29, neuron 7250, positive side. Lost / returned: 0% = did not matter, 100% lost = \" Chinese\" is as unlikely as in the corrupted run.\nJob and type come from a blind reader (two readings). Type 1 = one side, one job. Type 2 = the two sides have two different jobs. Type 3 = one side has two jobs. 0 = cannot tell. The words are noisy hints, not proof.\n")
print("**Counts:** " + "; ".join(f"{k}: {n}" for k, n in G.items()) + ".  **Types, first / second reading:** " + ", ".join(f"{k}: {n}" for k, n in sorted(T.items())) + f".  **Right by the rule in the first 10:** {sum(c['sides'][c['uses']]['jlens_in_raised'] >= 2 for c in N[:10])}, of which block 35: {sum(c['sides'][c['uses']]['jlens_in_raised'] >= 2 and c['neuron'].startswith('35.') for c in N[:10])}.\n")
print("| rank | neuron, side | lost / returned | firing clean -> corrupted | J-lens says | really raises at its strongest places | really raises at \"The\" | J-lens verdict | job (blind reader) | type |\n|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
