"""Exp 22 step 3d part 1, the report on the map, written and committed before the map was made. Definitions as in the README plan.
  strength    mean of "brings" and "lost" (0% = nothing, 100% = the whole change of the 180-word sentence)
  strong      among the 10 strongest of the 72 parts at that token, in one question, and above 0
  COMMON      strong in at least 20 of 30 questions, mean strength at least 1%, 95% interval over questions above 0
  extra text  a common place where the tomatoes output brings at least half of what the 180-word output brings; else request; "?" if the 180-word output brings less than 0.5% alone
  across tokens   a part common at 7 or more of the 9 tokens: one shared job
Usage: python3 -B map_report.py test | <map_full.npz>      -> results/exp22/map_report.txt, map_common.json"""
import json, os, sys, numpy as np
from collections import Counter
TOK = ["<|im_end|>", "\\n", "<|im_start|>", "assistant", "\\n", "<think>", "\\n\\n", "</think>", "\\n\\n (last)"]; out = []; say = lambda s="": (print(s), out.append(s)); R = np.random.default_rng(0).integers(30, size=(10000, 30)); R5 = R[:2000]
def strong(S):      # [questions, 648] -> is the place among the 10 strongest of its token
    x = S.reshape(-1, 72, 9); r = (-x).argsort(1).argsort(1); return ((r < 10) & (x > 0)).reshape(len(S), 648)
def common(S, need, B=R5): n = strong(S).sum(0); lo = np.percentile(S[B].mean(1), 2.5, 0) if B is not None else S.mean(0); return (n >= need) & (S.mean(0) >= .01) & (lo > 0), n
def halves(S):
    a = np.arange(len(S)) % 2 == 0; x, y = (common(S[h], 10, None)[0] for h in (a, ~a)); return x.sum(), y.sum(), (x & y).sum()
if sys.argv[1] == "test":
    r = np.random.default_rng(1)
    for name, k, own in (("every question its own parts", 0, 1), ("30 common places", 30, 0), ("30 common and own parts", 30, 1)):
        res = []
        for _ in range(5):
            S = r.normal(0, .003, (30, 648)); c = r.choice(648, k, replace=False); S[:, c] += r.gamma(4, .01, (30, k))
            if own: S[np.arange(30)[:, None], np.stack([r.choice(648, 60, replace=False) for _ in range(30)])] += r.gamma(4, .01, (30, 60))
            g = common(S, 20)[0]; res.append((int(g.sum()), int(g[c].sum())))
        print(f"{name:<32} found, of them true: {res}")
    sys.exit()
Z = np.load(os.path.expanduser(sys.argv[1])); X, P, ids = Z["score"].astype(float), Z["places"], list(Z["ids"]); br, lo, tom, own = X.transpose(1, 0, 2); S = (br + lo) / 2; E = json.loads(str(Z["score_test"])); assert X.shape == (30, 4, 648); area = json.loads(str(Z["area"]))
name = lambda p: f"{'MLP' if P[p, 1] else 'attention'} {P[p, 0]}"; pc = lambda v: 100 * np.mean(v)
say("Exp 22 step 3d part 1: activation patching, one output at one of the 9 tokens, 648 places, 30 questions, Qwen3-8B\n"); say("TEST OF THE SCORE (arms of steps 3b and 3c, the change added to the keys and values):   arm, score, real share of the covering-up effect")
for a, real in (("random", 19), ("tomatoes", 36), ("minus", 74), ("sentence", 100)): say(f"  {a:<9}{pc(E[a]):6.1f}%{real:>6}%")
e = {a: np.mean(v) for a, v in E.items()}; passed = 0 < e["tomatoes"] < e["minus"] < e["sentence"] and e["random"] < e["minus"]; say(f"  -> {'PASSED' if passed else 'FAILED, the map is not read'}")
if not passed: sys.exit()
C, n = common(S, 20); idx = np.nonzero(C)[0]; ratio = {p: tom[:, p].mean() / br[:, p].mean() if br[:, p].mean() >= .005 else None for p in idx}; kind = {p: "?" if r is None else "extra text" if r >= .5 else "request" for p, r in ratio.items()}
say(f"\nREADING 1, the same token across questions: {C.sum()} COMMON places of 648 ({C.sum() / 6.48:.0f}%); by chance a place is strong in about 4 of 30 questions.  Strong in at least 20 of 30 without the size rule: {(n >= 20).sum()}"); a, b, c = halves(S); say(f"  made from 15 questions {a}, from the other 15 {b}, in both {c}"); say(f"  {'token':<18}{'common':>7}{'attention':>10}{'MLP':>5}   request / extra text / ?   the places, strongest first (strength %, strong in n of 30)")
for t in range(9): q = sorted((p for p in idx if P[p, 2] == t), key=lambda p: -S[:, p].mean()); k = Counter(kind[p] for p in q); say(f"  {t + 1} {TOK[t]:<16}{len(q):>7}{sum(P[p, 1] == 0 for p in q):>10}{sum(P[p, 1] == 1 for p in q):>5}   {k['request']} / {k['extra text']} / {k['?']}   " + ", ".join(f"{name(p)} ({pc(S[:, p]):.1f}, {n[p]})" for p in q))
say("\nTHE COMMON PLACES by strength"); say(f"  {'token':<20}{'part':<14}{'brings %':>9}{'lost %':>8}{'strength %':>20}{'strong in':>10}{'tomatoes %':>11}   kind")
for p in sorted(idx, key=lambda p: -S[:, p].mean()): i = np.percentile(100 * S[R, p].mean(1), [2.5, 97.5]); say(f"  {P[p, 2] + 1} {TOK[P[p, 2]]:<18}{name(p):<14}{pc(br[:, p]):>9.1f}{pc(lo[:, p]):>8.1f}{f'{pc(S[:, p]):.1f} [{i[0]:.1f}, {i[1]:.1f}]':>20}{n[p]:>10}{pc(tom[:, p]):>11.1f}   {kind[p]}")
say("\nREADING 2, across the 9 tokens: parts that are common at one token or more"); part = {}
for p in idx: part.setdefault((P[p, 0], P[p, 1]), []).append(P[p, 2] + 1)
for (l, k), ts in sorted(part.items(), key=lambda x: (-len(x[1]), x[0])): say(f"  {'MLP' if k else 'attention'} {l:<4} at {len(ts)} tokens: {', '.join(map(str, sorted(ts)))}")
say(f"  one shared job (7 or more tokens): {sum(len(t) >= 7 for t in part.values())} parts | only the last token: {sum(t == [9] for t in part.values())} | only others: {sum(9 not in t for t in part.values())} | last and others: {sum(9 in t and len(t) > 1 for t in part.values())}")
M = S.mean(0).reshape(72, 9); say("  how alike are the 72 mean strengths of two tokens (correlation)\n       " + "".join(f"{t + 1:>6}" for t in range(9))); cc = np.corrcoef(M.T); [say(f"    {t + 1}  " + "".join(f"{v:6.2f}" for v in cc[t])) for t in range(9)]
qq = [np.corrcoef(S.reshape(30, 72, 9)[:, :, t])[np.triu_indices(30, 1)].mean() for t in range(9)]; say("  for comparison, two questions at the same token (mean correlation): " + " ".join(f"{t + 1}: {v:.2f}" for t, v in enumerate(qq)))
say("\nWHERE, sum of the mean strengths in % (single places overlap, so sums are only a rough picture)"); say(f"  {'':<18}" + "".join(f"{x:>24}" for x in ("blocks 0-11", "blocks 12-23", "blocks 24-35"))); [say(f"  {'MLP' if k else 'attention':<10}{lab:<8}" + "".join(f"{100 * sum(S[:, p].mean() for p in range(648) if P[p, 1] == k and P[p, 0] // 12 == b and (P[p, 2] == 8) == last):>24.1f}" for b in range(3))) for k in (0, 1) for lab, last in (("last", True), ("others", False))]
say("\nEACH QUESTION: how many of the common places are strong in it, and what they sum to (%)"); say("  " + "  ".join(f"{q} {strong(S)[i, idx].sum()}/{len(idx)}" for i, q in enumerate(ids))); json.dump([{"block": int(P[p, 0]), "part": "MLP" if P[p, 1] else "attention", "token": int(P[p, 2]) + 1, "brings": pc(br[:, p]), "lost": pc(lo[:, p]), "strength": pc(S[:, p]), "strong_in": int(n[p]), "tomatoes": pc(tom[:, p]), "kind": kind[p]} for p in idx], open("results/exp22/map_common.json", "w"), indent=0); open("results/exp22/map_report.txt", "w").write("\n".join(out) + "\n")
