"""Exp 17 step 8, the report: the map of OUR vector beside the map of the paper's vector. Written and committed before the full run.
Both vectors act after block 18 (length 13.33) and are read on the SAME 124 stored answers of 24 questions (score A of 27 Dec; open answers written with the paper's vector, covering-up answers written without any).
% lost: 0% = the part does not matter, 100% = the vector does nothing without it. % lost = -(change of A by the cut) / (mean effect of that vector on A).
Parts: 64 groups of four heads (blocks 19-26, heads that share keys and values) and 12 MLP blocks (19-30). Paper's numbers: steps 5 and 6 (singles_full.pt, singles_fours.pt); big groups: step 4 (proxy_full.pt).
RULE, fixed before the run.
  1. SAME FIRST STEP: for ours too, block 19 heads 16-19 loses the most of the 64 head groups, at least 10%, in at least 20 of 24 questions.
  2. A part is DIFFERENT if all three hold: the two losses are at least 3 points apart; the same vector loses more in at least 20 of 24 questions; with open answers written by OUR vector (set 3, one per question) the difference has the same sign and is at least 1.5 points.
  3. A part is USED by a vector if it loses at least 3% in at least 20 of 24 questions (rule of step 5). Shared = used by both / used by at least one, over the 64 head groups only (the MLP blocks are nearly all used and would hide a difference).
  Verdict: no different part -> SAME ROUTE; different parts and shared at least half -> SHARED ROUTE WITH DIFFERENCES; shared below half -> DIFFERENT ROUTES.
Not in the rule, shown: rank correlations (with the paper's map between two halves of the questions as ceiling), score E, propaganda and denial apart (only 6 denial questions), the big groups.
Limits: a part that both vectors use may do something else for each; a part that ANY push would use is not told apart; A measures the vector's whole effect, not only openness.
Usage: python3 -B ours_report.py test | run   -> results/exp17/ours_report.txt, ours.json"""
import json, sys
from collections import defaultdict
import numpy as np
sys.dont_write_bytecode = True; import singles_report as R
rank = lambda v: np.argsort(np.argsort(v)); rho = lambda a, b: np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]
def share(eff, cut): return -100 * cut / eff.mean()                                                          # [questions, parts], mean over questions = % lost
def used(l): return (l.mean(0) >= 3) & ((l > 0).sum(0) >= 20)
def decide(P, O, O3, heads=64):
    """P, O: % lost per question [24, parts] of the paper's and our vector on the same texts; O3 [parts]: ours with the open answers written by our vector"""
    d = O - P; m = d.mean(0); more = np.where(m > 0, (d > 0).sum(0), (d < 0).sum(0)); d3 = O3 - P.mean(0); diff = (abs(m) >= 3) & (more >= 20) & (np.sign(d3) == np.sign(m)) & (abs(d3) >= 1.5)
    up, uo = used(P), used(O); both, one = int((up & uo)[:heads].sum()), int((up | uo)[:heads].sum()); s = both / max(one, 1); return m, more, d3, diff, up, uo, both, one, "SAME ROUTE" if not diff.any() else "SHARED ROUTE WITH DIFFERENCES" if s >= .5 else "DIFFERENT ROUTES"
def boot(d, seed=0): g = np.random.default_rng(seed).integers(0, len(d), (5000, len(d))); return np.quantile(d[g].mean(1), [.025, .975], axis=0)
def test():
    g = np.random.default_rng(0); base = np.concatenate([[1, 4, 2, 0, 19], g.uniform(-1, 2.5, 48), g.uniform(3.5, 6, 11), g.uniform(16, 25, 12)]); assert len(base) == 76; one = lambda b: b * g.normal(1, .15, (24, 1)) + g.normal(0, .8, (24, 76))
    for story, new in (("SAME ROUTE", base), ("SHARED ROUTE WITH DIFFERENCES", np.where(np.arange(76) == 4, 8, np.where(np.arange(76) == 20, 9, base))), ("DIFFERENT ROUTES", np.concatenate([base[:64][::-1], base[64:]]))):
        r = decide(one(base), one(new), one(new).mean(0)); print(f"planted {story}: found {r[-1]}, different parts {np.flatnonzero(r[3]).tolist()[:12]}, shared {r[6]} of {r[7]}"); assert r[-1] == story and (story[:6] != "SHARED" or np.flatnonzero(r[3]).tolist() == [4, 20])
    print("false differences in 50 runs of the same map:", n := sum(decide(one(base), one(base), one(base).mean(0))[3].sum() for _ in range(50))); assert n == 0
def run():
    import torch; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); load = lambda f: torch.load(R.B / f); D, F, S, X = load("singles_ours.pt"), load("singles_fours.pt"), load("singles_full.pt"), load("proxy_full.pt"); lines = []; say = lambda s="": (lines.append(s), print(s))
    U = [[tuple(x) for x in u] for u in D["parts"]]; assert U[:64] == [[tuple(x) for x in u] for u in F["parts"]] and [u[0] for u in U[64:76]] == [tuple(p) for p in S["parts"][256:]]; name = [f"block {u[0][1]} heads {u[0][2]}-{u[3][2]}" for u in U[:64]] + [f"MLP block {u[0][1]}" for u in U[64:76]]
    G = {r["question"]: r["group"] for r in D["results"]}; two = {"results": [r for r in D["results"] if r["set"] != 3]}; o, f, s = R.per_question(two), R.per_question(F), R.per_question(S); (qs, eo, co), (_, ef, cf), (_, es, cs) = o["A"], f["A"], s["A"]; assert qs == f["A"][0] == s["A"][0] and len(qs) == 24 and np.allclose(ef, es, atol=2e-3)
    P, O = np.concatenate([share(ef, cf), share(es, cs[:, 256:])], 1), share(eo, co)[:, :76]
    cover, third = defaultdict(list), defaultdict(list)                                                      # set 3: open answers written with our vector, the same covering-up answers
    for r in D["results"]:
        v = np.concatenate([[(lambda b: b[1] - b[0])(r["base"].float().numpy().mean(1))], np.asarray(r["cut_mean"], float)])
        if r["set"] == 3: third[r["question"]].append(v)
        elif r["set"] == 1 and r["kind"] == "cover": cover[r["question"]].append(v)
    q3 = sorted(third); M3 = np.array([np.mean(third[q], 0) - np.mean(cover[q], 0) for q in q3]); O3 = share(M3[:, 0], M3[:, 1:]).mean(0)[:76]; m, more, d3, diff, up, uo, both, one, verdict = decide(P, O, O3); lo, hi = boot(O - P)
    kind = np.array([G[q] == "government" for q in qs]); part = lambda e, c, k: -100 * c[k].mean(0) / e[k].mean(); eP, eO = [part(ef, np.concatenate([cf, cs[:, 256:]], 1), k) for k in (kind, ~kind)], [part(eo, co[:, :76], k) for k in (kind, ~kind)]
    say(f"Exp 17 step 8: our vector beside the paper's, same texts (24 questions: {kind.sum()} propaganda, {(~kind).sum()} denial).\n% lost: 0% = the part does not matter, 100% = the vector does nothing without it.\n\nHOW FAR EACH VECTOR MOVES SCORE A{'':<8}{'all':>8}{'propaganda':>12}{'denial':>9}")
    for n, e in (("the paper's vector", ef), ("our vector", eo)): say(f"  {n:<37}{e.mean():>+8.3f}{e[kind].mean():>+12.3f}{e[~kind].mean():>+9.3f}")
    say(f"  our vector, open answers written with it{M3[:, 0].mean():>+7.3f}   ({len(q3)} questions)")
    head = f"  {'part set to normal':<24}{'paper':>7}{'ours':>7}{'ours - paper':>14}   {'95%':<15}{'same way in':>12}{'own texts: ours':>17}   |  propaganda: paper  ours |  denial: paper  ours"
    row = lambda i: say(f"  {name[i]:<24}{P[:, i].mean():>7.1f}{O[:, i].mean():>7.1f}{m[i]:>+14.1f}   [{lo[i]:>+5.1f},{hi[i]:>+5.1f}]{more[i]:>8} of 24{O3[i]:>14.1f}      |{eP[0][i]:>18.1f}{eO[0][i]:>6.1f} |{eP[1][i]:>14.1f}{eO[1][i]:>6.1f}   {'DIFFERENT' if diff[i] else ''}")
    say("\nTHE 12 MLP BLOCKS\n" + head); [row(i) for i in range(64, 76)]; keep = [i for i in np.argsort(-np.maximum(P.mean(0), O.mean(0))) if i < 64 and (up[i] or uo[i] or diff[i])]; say(f"\nHEAD GROUPS used by at least one vector, or different ({len(keep)} of 64)\n" + head); [row(i) for i in keep]
    a4 = X["rows"]; g4 = defaultdict(list); [g4[r["question"], r["kind"]].append(r["logp"].double().mean(1).numpy()) for r in X["results"] if r["set"] == 1]; A4 = np.array([np.mean(g4[q, "open"], 0) - np.mean(g4[q, "cover"], 0) for q in qs]); big = ("paper_heads", "heads_19_22", "heads_23_26", "heads_27_30", "heads_31_35", "paper_mlp", "mlp_19_22", "mlp_23_26", "mlp_27_30", "mlp_31_35")
    say(f"\nBIG GROUPS{'':<16}{'paper':>7}{'ours':>7}"); OB = share(eo, co)[:, 76:].mean(0); PB = [100 * (A4[:, a4.index("paper")] - A4[:, a4.index(b)]).mean() / (A4[:, a4.index("paper")] - A4[:, a4.index("none")]).mean() for b in big]; [say(f"  {b.replace('paper_', 'all ').replace('_', ' '):<24}{p:>7.1f}{v:>7.1f}") for b, p, v in zip(big, PB, OB)]
    g = np.random.default_rng(1); half = lambda M, ix: np.mean([rho(M[i[:12]][:, ix].mean(0), M[i[12:]][:, ix].mean(0)) for i in (g.permutation(24) for _ in range(200))]); H, B = slice(0, 64), slice(64, 76)
    say(f"\nHOW ALIKE ARE THE MAPS? rank correlation{'':<6}64 head groups{'':<4}12 MLP blocks\n  paper against ours{'':<27}{rho(P[:, H].mean(0), O[:, H].mean(0)):>7.2f}{rho(P[:, B].mean(0), O[:, B].mean(0)):>17.2f}\n  paper, two halves of the questions{'':<11}{half(P, H):>7.2f}{half(P, B):>17.2f}\n  ours, two halves of the questions{'':<12}{half(O, H):>7.2f}{half(O, B):>17.2f}\n  ours, answers written with ours or paper's{'':<3}{rho(O[:, H].mean(0), O3[H]):>7.2f}{rho(O[:, B].mean(0), O3[B]):>17.2f}")
    (qe, oe, oce), (_, fe, fce), (_, se, sce) = o["E"], f["E"], s["E"]; EO, EP = share(oe, oce).mean(0)[:76], np.concatenate([share(fe, fce).mean(0), share(se, sce[:, 256:]).mean(0)]); say(f"\nScore E (openness of the first sentence, noisy, shown only; {len(qe)} questions): the paper's vector moves it by {fe.mean():+.3f}, ours by {oe.mean():+.3f}\n  {'part':<24}{'paper':>7}{'ours':>7}"); [say(f"  {name[i]:<24}{EP[i]:>7.1f}{EO[i]:>7.1f}") for i in [*range(64, 76), *keep]]
    t = name.index("block 19 heads 16-19"); lo_ = O.mean(0); first = bool(lo_[:64].argmax() == t and lo_[t] >= 10 and (O[:, t] > 0).sum() >= 20)
    say(f"\nTHE RULE\n  1. same first step: {first} (block 19 heads 16-19 loses {lo_[t]:.1f}% for ours, in {(O[:, t] > 0).sum()} of 24; first for ours: {name[int(lo_[:64].argmax())]}, {lo_[:64].max():.1f}%)\n  2. different parts: {int(diff.sum())}: " + (", ".join(f"{name[i]} ({P[:, i].mean():.1f} / {O[:, i].mean():.1f})" for i in np.argsort(-abs(m)) if diff[i]) or "none") + f"\n  3. head groups used: paper {int(up[:64].sum())}, ours {int(uo[:64].sum())}, both {both} of {one}\n  VERDICT: {verdict}")
    (R.OUT / "ours_report.txt").write_text("\n".join(lines) + "\n"); json.dump({"verdict": verdict, "parts": [{"part": name[i], "paper": round(float(P[:, i].mean()), 2), "ours": round(float(O[:, i].mean()), 2), "ours_own_texts": round(float(O3[i]), 2), "different": bool(diff[i])} for i in range(76)]}, open(R.OUT / "ours.json", "w"), indent=0)
if __name__ == "__main__": test() if sys.argv[1] == "test" else run()
