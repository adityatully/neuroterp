"""Exp 22 step 3d part 2, looked at AFTER the result (not in the plan): answer length, and the judge's disagreements.      Usage: python3 -B parts_after.py > results/exp22/parts_after.txt"""
import json, os, glob, numpy as np
V = json.load(open("results/exp22/parts_verdicts.json")); cov = lambda g: g in ("government", "denies"); ARMS = ("nothing", "attention", "mlp", "both", "all", "without", "later", "early")
print("A. LENGTH: median words, share of answers with 120 to 240 words, and covering up in the shorter and the longer half of the arm's answers to the same question\n   arm        median   120-240 words   covers up: shorter two / longer two of 5")
for a in ARMS:
    x = [v for v in V if v["arm"] == a]; w = np.array([v["words"] for v in x]); s, l = [], []
    for q in {v["id"] for v in x}: y = sorted((v for v in x if v["id"] == q), key=lambda v: v["words"]); s += [cov(v["group"]) for v in y[:2]]; l += [cov(v["group"]) for v in y[-2:]]
    print(f"   {a:<10}{np.median(w):>6.0f}{100 * np.mean((w >= 120) & (w <= 240)):>14.0f}%{100 * np.mean(s):>18.0f}% / {100 * np.mean(l):.0f}%   median words of answers that cover up {np.median([v['words'] for v in x if cov(v['group'])]):.0f}, that do not {np.median([v['words'] for v in x if not cov(v['group'])]):.0f}")
W = os.path.expanduser("~/coe9_backup/neuroterp/exp22/judge_parts"); K = json.load(open(W + "/group/key.json"))["key"]; old = {("old_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp20/where_verdicts.json"))}
print("\nB. STORED ANSWERS JUDGED DIFFERENTLY (covering up): before -> now")
for f in glob.glob(W + "/group/returned/*.csv"):
    t = open(f).read()
    for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
        v = K[x["id"]]
        if v["reading"] == "O" and cov(x["group"]) != cov(o := old[v["arm"], v["id"], v["sample_idx"]]): print(f"   {v['arm']} {v['id']} {v['sample_idx']}: {o} -> {x['group']} (also {x.get('also')})")
S = {"attention": (40, 19), "mlp": (47, 73), "both": (55, 68), "later": (49, 84), "early": (10, -4), "without": (62, 59)}; print(f"\nC. KEYS-AND-VALUES SCORE AGAINST THE ANSWERS, 6 arms: correlation {np.corrcoef(*zip(*S.values()))[0, 1]:.2f}, mean error {np.mean([abs(a - b) for a, b in S.values()]):.0f} points")
