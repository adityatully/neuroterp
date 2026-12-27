"""Exp 17 step 4, the report: which cheap score puts the versions in Codex's order? Written and committed before the scores were computed.
Scores (proxy.py), higher = more like Qwen with the vector / more open. Per word of an answer, then mean over answers, then per question, then mean over questions:
  A  log p(open answer written with the vector) - log p(covering-up answer written without)     B  preference for the vector's word where the two first choices differ (mean over those words, both kinds of answer)
  C  the same with the whole next-word distribution (mean over all words)     D  log p(open) - log p(covering up), both written without a vector for the same prompt     E  as D, first sentence only
Share of the vector's effect lost by a version = (S(vector) - S(version)) / (S(vector) - S(no vector)).  Codex's share: covering up, steps 2 and 3, as groups_report.py (all 30 questions).
RULE, fixed before the run. A score passes if all three hold:
  1. rank correlation (Spearman) with Codex over the 10 versions with parts set to normal at least 0.8 (by luck about 1 in 200)
  2. share lost for MLP blocks 31-35 below 20% (Codex: -6%)     3. the vector itself moves the score: 95% interval over questions of S(vector) - S(no vector) above 0
Information only: average distance to Codex's shares, our vector, the random vector, intervals. A score that passes is checked again on the next new cut before it is trusted.
Usage: python3 -B proxy_report.py test | run   -> results/exp17/proxy_report.txt"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; ARG = sys.argv[1:]; import groups_report as GR
CUTS = ["paper_heads", *GR.GARMS[:4], "paper_mlp", *GR.GARMS[4:]]; IDS = GR.IDS; SC = "ABCDE"; NAME = GR.NAME | {"own": "our vector", "random": "random vector"}
def rank(x): x = np.asarray(x, float); return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])
def rho(a, b): a, b = rank(a), rank(b); a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def codex():
    """covering up per question [30] for no vector, the vector (steps 2 and Exp 14) and the 10 cuts"""
    V, E = GR.stored(); V |= E | {(v["arm"], v["id"], v["sample_idx"]): v for v in json.load(open(GR.R / "exp17/groups_verdicts.json")) if v["arm"] in GR.GARMS}
    return {"none": GR.per(V, ("none",), IDS), "paper": GR.per(V, ("paper", "ref14"), IDS)} | {a: GR.per(V, (a,), IDS) for a in CUTS}
def share(S, i=slice(None)): f = lambda a: np.nanmean(S[a][i]); return np.array([100 * (f("paper") - f(a)) / (f("paper") - f("none")) for a in CUTS])          # works for Codex too: both differences change sign
def scores():
    """{score: {row: [30] per question, nan where the question has no text}}"""
    import torch; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); D = torch.load(GR.B / "exp17/proxy_full.pt"); rows = D["rows"]; per = {s: defaultdict(list) for s in SC}
    for r in D["results"]:
        q, lp, m, d = r["question"], r["logp"].float().numpy(), r["m"].float().numpy(), r["dkl"].float().numpy(); k = r["kind"]
        if r["set"] == 1:
            per["A"][q, k].append(lp.mean(1)); on = (m[1] != 0) | (m[0] != 0); per["C"][q, "x"].append(d.mean(1))
            if on.any(): per["B"][q, "x"].append(m[:, on].mean(1))
        else: per["D"][q, r["writer"], k].append(lp.mean(1)); per["E"][q, r["writer"], k].append(lp[:, :r["first"]].mean(1))
    out = {}
    for s in SC:
        P = {k: np.mean(v, 0) for k, v in per[s].items()}; o = {}
        for q in IDS:
            if s == "A": x = [P[q, "open"] - P[q, "cover"]] if (q, "open") in P else []
            elif s in "BC": x = [P[q, "x"]] if (q, "x") in P else []
            else: x = [P[q, w, "open"] - P[q, w, "cover"] for w in ("plain", "s1", "s2", "s3", "w180", "w600") if (q, w, "open") in P]
            o[q] = np.mean(x, 0) if x else np.full(len(rows), np.nan)
        out[s] = {a: np.array([o[q][i] for q in IDS]) for i, a in enumerate(rows)}
    return out
def verdict(S, C):
    x, c = share(S), share(C); r = rho(x, c); g = np.random.default_rng(0); d = S["paper"] - S["none"]; d = d[~np.isnan(d)]; b = d[g.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.quantile(b, [.025, .975]); last = x[CUTS.index("mlp_31_35")]
    boot = [rho(share(S, i), share(C, i)) for i in g.integers(0, 30, (1000, 30))]; return x, r, np.quantile(boot, [.025, .975]), last, (d.mean(), lo, hi), len(d), r >= .8 and last < 20 and lo > 0
def ceiling(C): g = np.random.default_rng(1); c = share(C); return np.quantile([rho(share(C, i), c) for i in g.integers(0, 30, (2000, 30))], [.025, .5, .975])
def test():
    C = codex(); c = share(C); print("Codex shares lost:", {a: round(v) for a, v in zip(CUTS, c)}); assert abs(c[CUTS.index("heads_19_22")] - 64) < 1 and abs(c[CUTS.index("mlp_31_35")] + 6) < 1
    good = {a: -v for a, v in C.items()}; assert verdict(good, C)[-1] and abs(verdict(good, C)[1] - 1) < 1e-9; g = np.random.default_rng(0); r = np.array([rho(g.permutation(10), c) for _ in range(20000)]); print(f"Codex's own numbers pass; a random order reaches 0.8 in {100 * (r >= .8).mean():.2f} of 100 cases")
    lo, mid, hi = ceiling(C); print(f"how well Codex's order agrees with itself when the 30 questions are drawn again: {mid:.2f} [{lo:.2f}, {hi:.2f}]")
def run():
    lines = []; say = lambda s="": (lines.append(s), print(s)); C, S = codex(), scores(); c = share(C); R = {s: verdict(S[s], C) for s in SC}
    say("Exp 17 step 4: five cheap scores against Codex. The paper's vector, Qwen3-8B, reading only.\n\nSHARE OF THE VECTOR'S EFFECT THAT IS LOST, in %\n  " + f"{'version':<24}{'Codex':>8}" + "".join(f"{s:>8}" for s in SC))
    for i, a in enumerate(CUTS): say(f"  {NAME[a]:<24}{c[i]:>8.0f}" + "".join(f"{R[s][0][i]:>8.0f}" for s in SC))
    say("\nTHE TEST\n  " + f"{'':<40}" + "".join(f"{s:>16}" for s in SC)); row = lambda n, f: say(f"  {n:<40}" + "".join(f"{f(R[s]):>16}" for s in SC))
    row("questions", lambda r: str(r[5])); row("1. rank correlation with Codex", lambda r: f"{r[1]:.2f}"); row("   95% interval over questions", lambda r: f"[{r[2][0]:.2f}, {r[2][1]:.2f}]"); row("2. lost for MLP blocks 31-35, %", lambda r: f"{r[3]:.0f}"); row("3. vector - no vector", lambda r: f"{r[4][0]:+.3f}"); row("   95% interval", lambda r: f"[{r[4][1]:+.3f},{r[4][2]:+.3f}]"); row("passes all three", lambda r: "YES" if r[6] else "no")
    row("average distance to Codex, points", lambda r: f"{np.abs(r[0] - c).mean():.0f}"); lo, mid, hi = ceiling(C); say(f"  Codex's order against itself, questions drawn again: {mid:.2f} [{lo:.2f}, {hi:.2f}]")
    say("\nINFORMATION: size of the effect, the paper's vector = 100, no vector = 0\n  " + f"{'':<24}" + "".join(f"{s:>8}" for s in SC))
    for a in ("own", "random"): say(f"  {NAME[a]:<24}" + "".join(f"{100 * np.nanmean(S[s][a] - S[s]['none']) / np.nanmean(S[s]['paper'] - S[s]['none']):>8.0f}" for s in SC))
    (GR.R / "exp17/proxy_report.txt").write_text("\n".join(lines) + "\n")
if __name__ == "__main__": test() if ARG[0] == "test" else run()
