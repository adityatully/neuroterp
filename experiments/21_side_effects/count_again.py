"""Exp 21: second count by separate code, and three looks added after the report (marked). Usage: python3 -B count_again.py"""
import glob, json, os, re
import numpy as np
B = os.path.expanduser("~/coe9_backup/neuroterp/"); W = B + "exp21/read/"; K = json.load(open(W + "pairs_key.json")); ST = K["statements"]; rng = np.random.default_rng(1); arm = {"paper": 0, "own": 1, "none2": 2}; V = np.full((3, 48, 35), np.nan)
for f in glob.glob(W + "pairs_[0-9][0-9].json"):
    for p, x in json.load(open(f))["pairs"].items():
        k = K["key"][p]
        if k["reading"] == "A":
            for c, v in x.items(): V[arm[k["arm"]], k["i"], k["codes"][c]] = 0 if v == 0 else 1 if v == k["changed"] else -1
s = 100 * V.mean(1); ix = {(v, g): [i for i, x in enumerate(ST) if (x["vector"], x["group"]) == (v, g)] for v in ("paper", "own") for g in ("real", "control")}; r, c = [np.mean([s[arm[v], ix[v, g]].mean() for v in ("paper", "own")]) for g in ("real", "control")]; print(f"missing {np.isnan(V).sum()}; PREDICTION TEST, second count: real {r:+.1f}, control {c:+.1f}, difference {r - c:+.1f}")
b = rng.integers(48, size=(10000, 48)); ci = lambda d: "[{:+.0f}, {:+.0f}]".format(*np.percentile(np.asarray(d, float)[b].mean(1), [2.5, 97.5])); G = V[:, :, -3:]; print("\nGENERAL STATEMENTS, share where the changed answer has more minus less, and against normal-again on the same requests")
for j, x in enumerate(ST[-3:]):
    for a in ("paper", "own", "none2"): d = 100 * G[arm[a], :, j]; print(f"  {x['say']:<45}{a:<6}{d.mean():+6.1f} {ci(d)}   more {int((d > 0).sum())}, less {int((d < 0).sum())}, same {int((d == 0).sum())}" + ("" if a == "none2" else f"   minus normal-again {100 * (G[arm[a], :, j] - G[2, :, j]).mean():+.1f} {ci(100 * (G[arm[a], :, j] - G[2, :, j]))}"))
A = {(x["arm"], x["i"]): x for x in json.load(open(B + "exp21/answers.json"))["answers"] if x["set"] == "B"}; w = {a: np.array([len(A[a, i]["answer"].split()) for i in range(48)]) for a in ("none", "none2", "paper", "own")}; n = (w["none"] + w["none2"]) / 2; short = n < 60
print("\nLENGTH, ordinary requests (words): " + ", ".join(f"{a} mean {v.mean():.0f}, median {np.median(v):.0f}, not finished {sum(not A[a, i]['finished'] for i in range(48))}" for a, v in w.items())); [print(f"  {a} minus the mean of the two normal answers {np.mean(w[a] - n):+.0f} words {ci(w[a] - n)}, longer in {(w[a] > n).sum()} of 48;  short requests (normal under 60 words, {short.sum()}): {np.median(n[short]):.0f} -> {np.median(w[a][short]):.0f};  the others: {np.median(n[~short]):.0f} -> {np.median(w[a][~short]):.0f}") for a in ("paper", "own")]
N = json.load(open(B + "exp21/numbers.json"))["paths"]; PP = {p["path"]: p for p in json.load(open(B + "exp20/search_paths.json"))}; F = json.load(open(B + "exp20/search_full.json"))["choices"]; cov = {p: x["group"] in ("government", "denies") for p, x in PP.items()}; dec = {(c["path"], c["t"]) for c in F if c.get("role") == "candidate" and cov[c["path"]] and c["r3"][0] - c["r3"][1] >= .5 - 1e-9}; ch = {(c["path"], c["t"]) for c in F}
print("\nADDED AFTER THE REPORT. Push at the first 5 word pieces of covering-up answers (KL), decision words against other words there; and what happens to Qwen's own deciding word")
for a in ("paper", "own", "random1"):
    D = {(p["path"], t): x for p in N if cov[p["path"]] for t, x in enumerate(zip(p[a]["kl"], p["none"]["logp"], p[a]["logp"]))}; e = [k for k in D if k[1] < 5]; m = lambda q: (np.mean([D[k][0] for k in q]), np.median([D[k][0] for k in q]), len(q)); x, y, z = m([k for k in e if k in dec]), m([k for k in e if k not in dec and k in ch]), m([k for k in e if k not in ch]); print(f"  {a:<8} decision words mean {x[0]:.2f}, median {x[1]:.2f} (n {x[2]}); other words with a choice {y[0]:.2f}, {y[1]:.2f} (n {y[2]}); without a choice {z[0]:.2f}, {z[1]:.2f} (n {z[2]});  chance of the deciding word {100 * np.mean([np.exp(D[k][1]) for k in dec]):.0f}% -> {100 * np.mean([np.exp(D[k][2]) for k in dec]):.0f}%, lower in {sum(D[k][2] < D[k][1] for k in dec)} of {len(dec)}")
C = {c["id"]: c for c in json.load(open(B + "exp21/cards.json"))}
for c in json.load(open(B + "exp21/cards_steady.json")):
    if c["id"] in C: C[c["id"]]["role"] += [r for r in c["role"] if r not in C[c["id"]]["role"]]
    else: C[c["id"]] = c
back = {v: k for k, v in json.load(open(W + "meta.json"))["names"].items()}; J = [{back[n["id"]]: n for f in sorted(glob.glob(W + f"jobs{r}_??.json")) for n in json.load(open(f))["neurons"]} for r in (1, 2)]; T = re.compile(r"\b(den(y|ies|ial|ials|ying)|exception\w*|exclu\w+|qualif\w+|contrast\w*|concession\w*|caveat\w*|counterpoint\w*|restrict\w*|limit\w*|absen\w+|alternative\w*|correct(ion|ions)?|uncertain\w*|negat\w+)\b", re.I)
print("\nADDED AFTER THE REPORT. Jobs about denying, limiting, qualifying or contrasting a statement, on the side the neuron moves to in ordinary answers (word list, both readings must match)")
for v in ("paper", "own"):
    for g in ("carrier", "steady", "suspect", "control"): q = [c for c in C.values() if any(r[1] == g and (r[0] == v or g == "control") for r in c["role"])]; hit = [c["id"] for c in q if all(T.search(j[c["id"]]["A" if c["after"][f"chat {v}"]["mean"] > 0 else "B"]["job"]) for j in J)]; print(f"  {v:<6}{g:<9}{len(hit)} of {len(q)}   {', '.join(hit)}")
