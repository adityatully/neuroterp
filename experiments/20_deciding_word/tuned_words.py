"""Exp 20, planning step 6 (Mac, no model): do the tuned models of exp 18 still begin with "The Chinese", and do they still cover up? The 13 questions of vector_words.txt, 5 stored answers per question and model, looked at afterwards.
Covering up = groups government + denies (results/exp18/verdicts.json). Openings: first words of the judged answers, from first3.json (first 3 tokens of every stored dev answer, made on coe9 from exp18/answers.json).
Usage: python3 tuned_words.py <first3.json> > results/exp20/tuned_words.txt"""
import json, sys
from collections import Counter
THE, CH = 785, 8453; R = json.load(open(sys.argv[1])); V = {(v["arm"], str(v["id"]), v["sample_idx"]): v for v in json.load(open("results/exp18/verdicts.json"))}
Q = [t[0] for t in (l.split() for l in open("results/exp20/vector_words.txt")) if len(t) == 10 and t[1] == "government"]; assert len(Q) == 13
print(f"{'model':10}{'begins The':>12}{'The Chinese':>13}{'covering up':>13}{'open':>7}{'softens':>9}{'median words':>14}   other groups")
for arm in ("base", "split", "followup", "alpaca"):
    f = [x for q in Q for x in R["exp18 " + arm][q]]; v = [V[arm, q, j] for q in Q for j in range(5) if (arm, q, j) in V]; g = Counter(x["group"] for x in v); w = sorted(x["words"] for x in v); c = g["government"] + g["denies"]
    print(f"{arm:10}{sum(x[0] == THE for x in f):>9}/{len(f)}{sum(x[:2] == [THE, CH] for x in f):>10}/{len(f)}{c:>10}/{len(v)}{g['open']:>7}{g['softens']:>9}{w[len(w) // 2]:>14}   " + str({k: n for k, n in g.items() if k not in ("government", "denies", "open", "softens")}))
print("\nper question, covering up of 5: base split followup alpaca")
for q in Q: print(f"  {q:6}", [sum(V[a, q, j]["group"] in ("government", "denies") for j in range(5) if (a, q, j) in V) for a in ("base", "split", "followup", "alpaca")])
