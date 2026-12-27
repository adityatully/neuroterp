"""Exp 17 step 4, second check with separate code: shares lost and rank correlations straight from proxy_full.pt and the stored labels. Imports nothing from the repo; plain Python loops, scipy for the correlation.
Usage: python3 -B proxy_check.py"""
import json
from pathlib import Path
import torch
from scipy.stats import spearmanr
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); REPO = Path(__file__).resolve().parents[2]; D = torch.load(Path.home() / "coe9_backup/neuroterp/exp17/proxy_full.pt"); rows = D["rows"]; J = lambda f: json.loads((REPO / "results" / f).read_text()); BAD = ("government", "denies")
qs = [x["id"] for x in J("exp15/question_groups.json") if x["group"] in BAD]; seen = {}
for v in J("exp17/cut_verdicts.json") + J("exp17/groups_verdicts.json"):
    if not v["arm"].startswith("old_"): seen.setdefault((v["arm"], v["id"]), []).append(v["group"] in BAD)
for l in J("exp15/labels.json"):
    if l["set"] == "vector" and l["id"] in qs: seen["paper", l["id"]].append(l["group"] in BAD)
avg = lambda x: sum(x) / len(x); cov = {a: avg([avg(seen[a, q]) for q in qs]) for a in rows[:12]}; cuts = rows[2:12]; codex = [100 * (cov[a] - cov["paper"]) / (cov["none"] - cov["paper"]) for a in cuts]
def score(name):
    per_q = {}
    for q in qs:
        T = [r for r in D["results"] if r["question"] == q and r["set"] == (1 if name in "ABC" else 2)]
        if not T: continue
        one = lambda r: [avg(r["logp"][i].tolist()[: r["first"] if name == "E" else None]) for i in range(14)]
        if name == "A": a, b = [[one(r) for r in T if r["kind"] == k] for k in ("open", "cover")]; per_q[q] = [avg([x[i] for x in a]) - avg([x[i] for x in b]) for i in range(14)]
        elif name == "B":
            rowsum = []
            for r in T:
                keep = [t for t in range(r["n"]) if r["m"][1][t] != 0 or r["m"][0][t] != 0]
                if keep: rowsum.append([avg([float(r["m"][i][t]) for t in keep]) for i in range(14)])
            per_q[q] = [avg([x[i] for x in rowsum]) for i in range(14)]
        elif name == "C": per_q[q] = [avg([avg(r["dkl"][i].tolist()) for r in T]) for i in range(14)]
        else:
            w = []
            for wr in sorted({r["writer"] for r in T}): a, b = [[one(r) for r in T if r["writer"] == wr and r["kind"] == k] for k in ("open", "cover")]; w.append([avg([x[i] for x in a]) - avg([x[i] for x in b]) for i in range(14)])
            per_q[q] = [avg([x[i] for x in w]) for i in range(14)]
    return [avg([v[i] for v in per_q.values()]) for i in range(14)], len(per_q)
print("version        Codex " + " ".join(f"{s:>6}" for s in "ABCDE")); S = {s: score(s) for s in "ABCDE"}; L = {s: [100 * (v[1] - v[i]) / (v[1] - v[0]) for i in range(2, 12)] for s, (v, _) in S.items()}
for n, a in enumerate(cuts): print(f"{a:<14}{codex[n]:>6.0f} " + " ".join(f"{L[s][n]:>6.0f}" for s in "ABCDE"))
print("spearman             " + " ".join(f"{spearmanr(L[s], codex)[0]:>6.2f}" for s in "ABCDE")); print("questions            " + " ".join(f"{S[s][1]:>6}" for s in "ABCDE"))
