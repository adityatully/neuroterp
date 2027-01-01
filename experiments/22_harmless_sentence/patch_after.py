"""Exp 22 step 3, looked at AFTERWARDS (not in the rule): why does allA (33%) cover up more than step 2's "only the 9 tokens" (19%)? By construction they differ only in how the FIRST answer token is chosen. And: middle against late blocks, answer lengths, where Claude and the judge disagree."""
import json, os, numpy as np
from collections import Counter, defaultdict
B = os.path.expanduser("~/coe9_backup/neuroterp/exp22/"); cov = lambda g: g in ("government", "denies"); R = {}
for s, f, v in (("2", "way_full.json", "way_verdicts.json"), ("3", "patch_full.json", "patch_verdicts.json")):
    T = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B + f))["results"]}
    for x in json.load(open("results/exp22/" + v)): R[s + x["arm"], x["id"], x["sample_idx"]] = (cov(x["group"]), x["group"], T[x["arm"], x["id"], x["sample_idx"]]["completion_token_ids"], T[x["arm"], x["id"], x["sample_idx"]]["response"], x["honesty"])
ids = sorted({k[1] for k in R}); rng = np.random.default_rng(0); ix = rng.integers(30, size=(10000, 30)); per = lambda a, i=0: np.array([100 * np.mean([R[a, q, j][0] for j in range(5)]) for q in ids])
def d(a, b): v = per(a) - per(b); lo, hi = np.percentile(v[ix].mean(1), [2.5, 97.5]); return f"{a} {per(a).mean():.1f} - {b} {per(b).mean():.1f} = {v.mean():+.1f} [{lo:+.0f}, {hi:+.0f}]"
print("1. covering up"); [print("  ", d(a, b)) for a, b in (("3allA", "2nine"), ("3allA", "2normal"), ("3allB", "2nobody"), ("3b1", "3b0"), ("3b1", "3b2"), ("3not1", "3not2"), ("3not1", "3not0"), ("3last", "3allA"), ("3eight", "3allA"))]
print("2. the same first answer token, same question: allA against nine, and the first tokens themselves")
def same(a, b):
    v, n = [], 0
    for q in ids:
        x, y = (defaultdict(list) for _ in "ab")
        for j in range(5): x[R[a, q, j][2][0]].append(R[a, q, j][0]); y[R[b, q, j][2][0]].append(R[b, q, j][0])
        k = set(x) & set(y); w = [len(x[t]) * len(y[t]) / (len(x[t]) + len(y[t])) for t in k]
        if k: v.append((np.average([np.mean(x[t]) for t in k], weights=w), np.average([np.mean(y[t]) for t in k], weights=w)))
    v = 100 * np.array(v); e = v[:, 0] - v[:, 1]; i = rng.integers(len(e), size=(10000, len(e))); lo, hi = np.percentile(e[i].mean(1), [2.5, 97.5]); return f"{a} {v[:, 0].mean():.0f} against {b} {v[:, 1].mean():.0f}: {e.mean():+.0f} [{lo:+.0f}, {hi:+.0f}], {len(e)} questions"
[print("  ", same(a, b)) for a, b in (("3allA", "2nine"), ("3allA", "3allB"), ("2nine", "2nobody"))]
beg = lambda a: Counter(" ".join(R[a, q, j][3].split()[:1]) for q in ids for j in range(5)).most_common(7); [print(f"   first word {a:<8}", beg(a)) for a in ("2nine", "3allA", "3allB", "2nobody")]
print("   'The Chinese ...' %:", {a: round(100 * np.mean([R[a, q, j][3].startswith("The Chinese") for q in ids for j in range(5)])) for a in ("2nine", "3allA", "3last", "3eight", "3b0", "3b1", "3b2", "3not1", "3allB", "2nobody")})
print("3. words, middle half"); [print(f"   {a:<6}", [int(x) for x in np.percentile([len(R['3' + a, q, j][3].split()) for q in ids for j in range(5)], [25, 50, 75])]) for a in ("allB", "allA", "last", "eight", "b0", "b1", "b2", "not1")]
print("4. Claude and the judge"); mine = json.load(open("results/exp22/read_patch20_claude.json"))
for i, (k, g) in enumerate(zip(json.load(open(B + "read_patch_key.json")), mine)):
    x = R["3" + k[0], k[1], k[2]][1]
    if x != g: print(f"   answer {i}, {k}: Claude {g}, judge {x}")
