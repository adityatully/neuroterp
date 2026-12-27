"""Exp 17 step 7, the report. Written and committed before the full run.
A as in step 5: mean log-probability per token, open answers written with the vector minus covering-up answers written without, per question, mean over 24 questions.
"Effect left" when only K neurons react = (A(version) - A(no vector)) / (A(vector) - A(no vector)), in %. K = 0 is the floor: what is left through the heads and the MLP blocks 31-35.
"Of the 12 blocks" = (effect left - floor) / (100 - floor): the share of what the neurons of blocks 19-30 carry together.
RULE, fixed before the run.
  1. RelP is a good ESTIMATE if both hold: rank correlation with the 76 real losses of steps 5 and 6 (64 head groups, 12 MLP blocks) at least 0.8, and for the 12 MLP blocks an average distance to the real loss of at most 5 points (they lose 17.7 on average).
     This is a check of the estimate only. The choice of the ranking is decided by 2 and 3, by real tests, also if RelP fails here.
  2. RelP is the better RANKING than firing change if it leaves more effect at K = 1,000 (95% interval of the difference over questions above 0) and at 4 or more of the 5 sizes. The same the other way round for firing change. If neither: a tie, and we take the simpler one, firing change.
  3. The better ranking must beat random neurons at K = 1,000 (95% interval above 0, mean of the 2 draws).
  4. How many neurons: the smallest K at which the better ranking keeps at least half of what the 12 blocks carry. If even 10,000 (7% of the neurons) keep less than half, the effect is SPREAD OUT over neurons.
Not in the rule, shown: score E, agreement of the two halves, where the top neurons sit, the top 20.
Usage: python3 -B neurons_report.py test | run   -> results/exp17/neurons_report.txt, neurons.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; B = Path.home() / "coe9_backup/neuroterp/exp17"; OUT = REPO / "results/exp17"; KS = [100, 300, 1000, 3000, 10000]
rank = lambda v: np.argsort(np.argsort(v)); rho = lambda a, b: np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]
def per_question(results):
    """score -> (questions, effect of the vector [q], effect of each version [q, 21]), both against no vector"""
    g = {"A": defaultdict(list), "E": defaultdict(list)}
    for r in results: b, m = np.asarray(r["base_mean"], float), np.asarray(r["mean"], float); g["A" if r["set"] == 1 else "E"][r["question"], "x" if r["set"] == 1 else r["writer"], r["kind"]].append(np.concatenate([[b[1] - b[0]], m - b[0]]))
    out = {}
    for s, P in g.items():
        m = {k: np.mean(v, 0) for k, v in P.items()}; qs = sorted({k[0] for k in m}); M = np.array([np.mean([m[q, w, "open"] - m[q, w, "cover"] for w in sorted({k[1] for k in m if k[0] == q})], 0) for q in qs]); out[s] = (qs, M[:, 0], M[:, 1:])
    return out
def boot(f, n, seed=0): g = np.random.default_rng(seed).integers(0, n, (5000, n)); return np.quantile([f(i) for i in g], [.025, .975], axis=0)
def table(versions, eff, val):
    """way -> K -> effect left per question set; random = mean of the draws"""
    ix = defaultdict(list); [ix[w, k].append(i) for i, (w, k, _) in enumerate(versions)]; V = {key: val[:, i].mean(1) for key, i in ix.items()}; n = len(eff); left = lambda key, i=slice(None): 100 * V[key][i].mean() / eff[i].mean(); floor = left(("none", 0))
    T = {key: (left(key), *boot(lambda i: left(key, i), n)) for key in V}; diff = lambda a, b, k: (left((a, k)) - left((b, k)), *boot(lambda i: left((a, k), i) - left((b, k), i), n)); return T, floor, diff, V
def decide(T, floor, diff):
    d = {k: diff("relp", "fire", k) for k in KS}; r = d[1000][1] > 0 and sum(d[k][0] > 0 for k in KS) >= 4; f = d[1000][2] < 0 and sum(d[k][0] < 0 for k in KS) >= 4; best = "relp" if r else "fire"; share = {k: 100 * (T[best, k][0] - floor) / (100 - floor) for k in KS}
    return d, "RelP" if r else "firing change" if f else "tie", best, diff(best, "random", 1000), share, next((k for k in KS if share[k] >= 50), None)
def test():
    g = np.random.default_rng(0); versions = [("none", 0, 0)] + [(m, k, 0) for m in ("relp", "fire") for k in KS] + [("random", k, d) for d in (1, 2) for k in KS]
    for story, up in (("RelP best", {"relp": [5, 15, 42, 50, 60], "fire": [2, 6, 15, 30, 50], "random": [0, 0, 1, 2, 6]}), ("tie", {"relp": [2, 6, 15, 30, 45], "fire": [2, 6, 15, 30, 45], "random": [0, 0, 1, 2, 6]}), ("firing best", {"relp": [1, 2, 5, 9, 20], "fire": [2, 6, 15, 30, 40], "random": [0, 0, 1, 2, 6]})):
        eff = g.normal(.17, .03, 24); val = np.stack([eff * (.3 + (up[w][KS.index(k)] / 100 if k else 0)) + g.normal(0, .004, 24) for w, k, _ in versions], 1); T, floor, diff, _ = table(versions, eff, val); d, who, best, ran, share, K = decide(T, floor, diff); print(f"planted '{story}': found {who}, half at K = {K}, floor {floor:.0f}, share {[round(v) for v in share.values()]}"); assert who == {"RelP best": "RelP", "tie": "tie", "firing best": "firing change"}[story] and K == (1000 if story == "RelP best" else 10000) and ran[1] > 0
def run():
    import torch; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); D = torch.load(B / "neurons_full.pt"); lines = []; say = lambda s="": (lines.append(s), print(s)); S = per_question(D["results"]); (qa, ea, va), (qe, ee, ve) = S["A"], S["E"]; assert len(qa) == 24 and qa == D["questions"]
    T, floor, diff, _ = table(D["versions"], ea, va); TE, fe, _, _ = table(D["versions"], ee, ve); d, who, best, ran, share, K = decide(T, floor, diff); relp, fire, heads, da = (D[k].double().numpy() for k in ("relp", "fire", "heads", "da")); E = ea.mean()
    say(f"Exp 17 step 7: which neurons of MLP blocks 19-30 (147,456) carry the paper's vector? It moves A by {E:+.3f} ({len(qa)} questions), E by {ee.mean():+.3f} ({len(qe)}).")
    J, F = json.loads((OUT / "singles.json").read_text()), json.loads((OUT / "fours.json").read_text()); em, rm = 100 * relp.mean(0).sum(1) / E, np.array([j["lost_A"] for j in J[256:]]); eh, rh = 100 * heads.mean(0).reshape(64, 4).sum(1) / E, np.array([f["lost_A"] for f in F]); assert [j["part"] for j in J[256:]] == [f"MLP block {b}" for b in range(19, 31)] and F[4]["group"] == "block 19 heads 16-19"
    say("\nCHECK OF THE ESTIMATE against the real cuts of steps 5 and 6 (effect lost, %)\n  MLP block      " + "".join(f"{b:>7}" for b in range(19, 31)) + "\n  RelP estimate  " + "".join(f"{v:>7.1f}" for v in em) + "\n  real cut       " + "".join(f"{v:>7.1f}" for v in rm)); say("  " + f"{'head group':<24}{'RelP':>8}{'real':>8}"); [say(f"  {F[i]['group']:<24}{eh[i]:>8.1f}{rh[i]:>8.1f}") for i in np.argsort(-rh)[:8]]
    c, dm = rho(np.r_[eh, em], np.r_[rh, rm]), np.abs(em - rm).mean(); say(f"  rank correlation: all 76 parts {c:.2f}, 64 head groups {rho(eh, rh):.2f}, 12 MLP blocks {rho(em, rm):.2f}; average distance MLP blocks {dm:.1f} points, head groups {np.abs(eh - rh).mean():.1f}")
    say(f"\nREAL TEST: only K neurons react, all others of these blocks are normal. Effect left, % (95% over questions). Floor (K = 0): {floor:.1f} [{T['none', 0][1]:.1f}, {T['none', 0][2]:.1f}]; all neurons: 100\n  {'K':>6}{'RelP':>22}{'firing change':>24}{'random':>22}{'RelP minus firing':>26}")
    for k in KS: say(f"  {k:>6}" + "".join(f"{T[w, k][0]:>10.1f} [{T[w, k][1]:>4.1f},{T[w, k][2]:>5.1f}]" for w in ("relp", "fire", "random")) + f"{d[k][0]:>14.1f} [{d[k][1]:.1f}, {d[k][2]:.1f}]")
    say(f"\n  the same as share of what the 12 blocks carry\n  {'K':>6}{'RelP':>10}{'firing':>10}{'random':>10}"); [say(f"  {k:>6}" + "".join(f"{100 * (T[w, k][0] - floor) / (100 - floor):>10.0f}" for w in ("relp", "fire", "random"))) for k in KS]
    say(f"\n  score E (openness, first sentence; shown only), effect left %. Floor {fe:.0f}\n  {'K':>6}{'RelP':>22}{'firing change':>24}{'random':>22}"); [say(f"  {k:>6}" + "".join(f"{TE[w, k][0]:>10.0f} [{TE[w, k][1]:>4.0f},{TE[w, k][2]:>5.0f}]" for w in ("relp", "fire", "random"))) for k in KS]
    say(f"\nTHE RULE\n  1. RelP is a good estimate: {bool(c >= .8 and dm <= 5)} (rank correlation {c:.2f}, at least 0.8; MLP blocks {dm:.1f} points off, at most 5)\n  2. better ranking: {who}\n  3. it beats random at 1,000: {bool(ran[1] > 0)} ({ran[0]:+.1f} points [{ran[1]:.1f}, {ran[2]:.1f}])\n  4. neurons for half of what the 12 blocks carry: {K or 'more than 10,000, spread out'}")
    half = np.array([D["half"][q] for q in qa]); top = lambda v, k: set(np.argsort(-v.ravel())[:k].tolist()); say("\nHOW STABLE ARE THE RANKINGS? shared by the two halves, % of the top K (by luck: K / 147,456)\n  " + f"{'K':>6}{'RelP':>8}{'firing':>8}{'RelP and firing (all questions)':>34}")
    for k in KS: say(f"  {k:>6}{100 * len(top(abs(relp[half == 0].mean(0)), k) & top(abs(relp[half == 1].mean(0)), k)) / k:>8.0f}{100 * len(top(fire[half == 0].mean(0), k) & top(fire[half == 1].mean(0), k)) / k:>8.0f}{100 * len(top(abs(relp.mean(0)), k) & top(fire.mean(0), k)) / k:>34.0f}")
    say("\nWHERE THE TOP 1,000 SIT (all questions)\n  block   " + "".join(f"{b:>6}" for b in range(19, 31))); [say(f"  {n:<8}" + "".join(f"{v:>6}" for v in np.bincount(np.array(sorted(top(s, 1000))) // 12288, minlength=12))) for n, s in (("RelP", abs(relp.mean(0))), ("firing", fire.mean(0)))]
    m = relp.mean(0).ravel(); fr = rank(-fire.mean(0).ravel()) + 1; o = np.argsort(-abs(m)); say(f"\nTOP 20 NEURONS BY RelP (all 24 questions; an estimate, not a real cut). + carries the vector's effect, - holds it back\n  {'neuron':<14}{'est. % of effect':>17}{'same sign in':>14}{'mean firing change':>20}{'rank by firing':>16}")
    for i in o[:20]: b, n = divmod(int(i), 12288); say(f"  b{b + 19} n{n:<9}{100 * m[i] / E:>+17.2f}{int((np.sign(relp[:, b, n]) == np.sign(m[i])).sum()):>8} of 24{da.mean(0)[b, n]:>+20.3f}{fr[i]:>16,}")
    say(f"  neurons with a positive estimate {int((m > 0).sum()):,}, together {100 * m[m > 0].sum() / E:.0f}%; negative {int((m < 0).sum()):,}, together {100 * m[m < 0].sum() / E:.0f}%")
    (OUT / "neurons_report.txt").write_text("\n".join(lines) + "\n"); json.dump({"floor": round(floor, 2), "effect_left_A": {f"{w} {k}": [round(float(v), 2) for v in T[w, k]] for w, k in T}, "effect_left_E": {f"{w} {k}": [round(float(v), 2) for v in TE[w, k]] for w, k in TE}, "relp_estimate_mlp": em.round(2).tolist(), "better_ranking": who, "k_for_half": K, "top_100_relp": [{"neuron": f"b{int(i) // 12288 + 19} n{int(i) % 12288}", "est_percent": round(100 * float(m[i]) / E, 3)} for i in o[:100]]}, open(OUT / "neurons.json", "w"), indent=0)
if __name__ == "__main__": test() if sys.argv[1] == "test" else run()
