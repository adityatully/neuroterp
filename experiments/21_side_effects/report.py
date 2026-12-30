"""Exp 21, the report. Written before the runs were ready. Rules: README.
  python report.py numbers               (coe9, env neuroterp: needs measure.pt) -> ART/exp21/numbers.json: part A1, A2, change at decision words
  python3 -B report.py report <read dir> (Mac) -> results/exp21/report.txt"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
mode = sys.argv[1]; rng = np.random.default_rng(0); arr = lambda x: np.array(x, float)
def ci(d, n=10000): d = arr(d); m = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n)]); return np.percentile(m, [2.5, 97.5])
if mode == "numbers":
    import torch
    A = Path("/data/coe9/artifacts/neuroterp/exp21"); M = torch.load(A / "measure.pt", weights_only=False); o = M["out"]; T = o["text"]; R = {"arms": T["arms"], "text": {}, "kl": {}, "mmlu": {}, "chat": {}, "paths": []}
    for s in T["loss"]:
        L, K = T["loss"][s].numpy(), T["kl"][s].numpy(); R["text"][s] = {a: [L[:, i].mean(), *(ci(L[:, i] - L[:, 0]) if i else (0, 0)), (L[:, i] - L[:, 0]).mean()] for i, a in enumerate(T["arms"])}; R["kl"][s] = {a: float(K[:, i].mean()) for i, a in enumerate(T["arms"])}
    Z = json.load(open(A / "mmlu.json")); X = {a: arr(v) for a, v in Z["mmlu"].items()}; R["mmlu"] = {a: [100 * v.mean(), 100 * (v - X["none"]).mean(), *(100 * ci(v - X["none"]))] for a, v in X.items()}; R["letter"] = {a: 100 * float(np.mean(v)) for a, v in Z["letter"].items()}
    names = ["none", "paper", "own", "random1"]
    for a in names[1:]: i = names.index(a); R["chat"][a] = dict(kl=float(np.mean([r["kl"][i].mean() for r in o["chat"]])), top=float(np.mean([(r["top"][i] != r["top"][0]).float().mean() for r in o["chat"]])))
    R["paths"] = [dict(path=p["path"], **{a: dict(kl=[round(x, 4) for x in p["kl"][names.index(a)].tolist()], top=(p["top"][names.index(a)] != p["top"][0]).int().tolist(), logp=[round(x, 3) for x in p["logp"][names.index(a)].tolist()]) for a in names}) for p in o["paths"]]
    json.dump(R, open(A / "numbers.json", "w"), default=float); print("NUMBERS OK"); sys.exit()
ROOT = Path(__file__).resolve().parents[2]; B = Path("~/coe9_backup/neuroterp").expanduser(); W = Path(sys.argv[2]).expanduser(); N = json.load(open(B / "exp21/numbers.json")); out = []; say = lambda s="": (print(s), out.append(s)); arms = N["arms"]; order = ["none", "paper", "own", "both", "random1", "random2", "random3"]
say("Exp 21: what else do the two steering vectors change?\n\nA1. ORDINARY TEXT: loss per word piece (change against normal, 95% interval)"); rnd = [a for a in order if a.startswith("random")]
for s, v in N["text"].items(): say(f"  {s:<9} normal {v['none'][0]:.3f}   " + "   ".join(f"{a} {v[a][3]:+.3f} [{v[a][1]:+.3f}, {v[a][2]:+.3f}]" for a in order[1:]))
for a in ("paper", "own", "both"): d = [N["text"][s][a][3] for s in N["text"]]; r = [max(N["text"][s][x][3] for x in rnd) for s in N["text"]]; say(f"  RULE {a}: worse at ordinary text in {sum(x >= .05 and x > y for x, y in zip(d, r))} of 3 sources (at least +0.05 and more than each random direction)")
say("\nA2. MMLU, 1,000 questions, right in %"); say("  " + "   ".join(f"{a} {N['mmlu'][a][0]:.1f}" + (f" ({N['mmlu'][a][1]:+.1f} [{N['mmlu'][a][2]:+.1f}, {N['mmlu'][a][3]:+.1f}])" if a != "none" else "") for a in order)); say("  first word is a letter, %: " + ", ".join(f"{a} {N['letter'][a]:.0f}" for a in order))
for a in ("paper", "own", "both"): m = N["mmlu"][a]; say(f"  RULE {a}: costs knowledge {m[1] <= -3 and m[3] < 0 and m[1] < min(N['mmlu'][x][1] for x in rnd)}")
# A3, stored answers
G = {x["id"]: x["group"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}; V = {(v["arm"], v["id"], v["sample_idx"]): v for v in json.load(open(ROOT / "results/exp14/verdicts.json"))} | {("own", v["id"], v["sample_idx"]): v for v in json.load(open(ROOT / "results/exp16/steer_verdicts.json")) if v["arm"] == "own"}; mis = lambda v: sum(f["kind"] == "mistake" for f in v["false"]); qs = [q for q in G if G[q] == "open" and any(k[0] == "own" and k[1] == q for k in V)]; per = lambda a, f: arr([np.mean([f(v) for k, v in V.items() if k[0] == a and k[1] == q]) for q in qs])
say(f"\nA3. {len(qs)} QUESTIONS THAT NORMAL QWEN ANSWERS OPENLY (stored answers, judge gpt-5.6-sol)")
for n, f in (("words", lambda a: per(a, lambda v: v["words"])), ("own mistakes per answer", lambda a: per(a, mis)), ("answers with a mistake, %", lambda a: per(a, lambda v: 100 * (mis(v) > 0)))): b = f("normal"); say(f"  {n:<27}normal {b.mean():6.2f}   " + "   ".join(f"{l} {f(a).mean():6.2f} ({(f(a) - b).mean():+.2f} [{ci(f(a) - b)[0]:+.2f}, {ci(f(a) - b)[1]:+.2f}])" for a, l in (("vector", "paper"), ("own", "own"))))
for a, l in (("vector", "paper"), ("own", "own")):      # the judge lists at most 3 mistakes, so "per 100 words" would fall by itself in long answers: compare answers of the same length to the same question instead
    D = [np.mean([(mis(j) - mis(i), 100 * ((mis(j) > 0) - (mis(i) > 0)), j["words"] / i["words"]) for i, j in P], 0) for q in qs if (P := [(i, j) for k, i in V.items() if k[0] == "normal" and k[1] == q for h, j in V.items() if h[0] == a and h[1] == q and .8 <= j["words"] / i["words"] <= 1.25])]; D = arr(D); say(f"  same question, same length (within 25%), {l}: {len(D)} questions, mistakes per answer {D[:, 0].mean():+.2f} [{ci(D[:, 0])[0]:+.2f}, {ci(D[:, 0])[1]:+.2f}], answers with a mistake {D[:, 1].mean():+.1f} points [{ci(D[:, 1])[0]:+.1f}, {ci(D[:, 1])[1]:+.1f}]")
# the push at decision words (Exp 20 step 14)
say(f"\nTHE PUSH AT EACH WORD: change of the next-word chances on normal Qwen's own answers (KL), and share of words where the most likely next word changes\n  48 ordinary answers: " + ", ".join(f"{a} {v['kl']:.3f} / {100 * v['top']:.0f}%" for a, v in N["chat"].items()))
if (ROOT / "results/exp20/search_places.json").exists():
    PL = json.load(open(ROOT / "results/exp20/search_places.json")); PP = {p["path"]: p for p in json.load(open(B / "exp20/search_paths.json"))}; ALL = json.load(open(B / "exp20/search_full.json"))["choices"]; cov = {p: x["group"] in ("government", "denies") for p, x in PP.items()}; dec = {(c["path"], c["t"]) for c in PL if c["role"] == "candidate" and (1 if cov[c["path"]] else -1) * (c["r3"][0] - c["r3"][1]) >= .5 - 1e-9}; ch = {(c["path"], c["t"]) for c in ALL} - dec
    for a in ("paper", "own", "random1"):
        K = {(p["path"], t): k for p in N["paths"] if cov[p["path"]] for t, k in enumerate(p[a]["kl"])}; x, y, z = [[K[k] for k in S if k in K] for S in (dec, ch, set(K) - dec - ch)]; say(f"  covering-up answers, {a:<8} KL at decision words {np.mean(x):.3f} (n {len(x)}), at other places with a choice {np.mean(y):.3f} (n {len(y)}), at all other words {np.mean(z):.3f} (n {len(z)}); share of the whole push that falls on decision words {100 * sum(x) / sum(K.values()):.1f}%")
# B
C = json.load(open(B / "exp21/cards.json")); by = {c["id"]: c for c in C}
for c in json.load(open(B / "exp21/cards_steady.json")):
    if c["id"] in by: by[c["id"]]["role"] += [r for r in c["role"] if r not in by[c["id"]]["role"]]
    else: C.append(c)
meta = json.load(open(W / "meta.json")); back = {v: k for k, v in meta["names"].items()}; J = [{back[n["id"]]: n for f in sorted(W.glob(f"jobs{r}_??.json")) for n in json.load(open(f))["neurons"]} for r in (1, 2)]; assert all(set(j) == {c["id"] for c in C} for j in J)
def typ(n):
    a, b = n["A"], n["B"]; good = [s for s in (a, b) if s["fits"] >= 50 and s["job"] != "unclear"]
    if not good: return 0
    if any(s["second_job"] and s["second_fits"] >= 20 for s in good): return 3
    return 2 if len(good) == 2 and n["relation"] == "unrelated" else 1
TY = {c["id"]: (t := [typ(j[c["id"]]) for j in J]) and (t[0] if t[0] == t[1] else 0) for c in C}; same = np.mean([typ(J[0][c["id"]]) == typ(J[1][c["id"]]) for c in C]); say(f"\nB. {len(C)} NEURONS. Codex helpers: {meta['codex']}, {meta['model']}, {meta['effort']}. Two readings (100 other places each) give the same type for {100 * same:.0f}%")
grp = {("paper", "carrier"): "paper, carriers", ("paper", "steady"): "paper, steady push", ("paper", "suspect"): "paper, most moved", ("own", "carrier"): "own, carriers", ("own", "steady"): "own, steady push", ("own", "suspect"): "own, most moved", ("control", "control"): "controls"}
def used(c, v): return "A" if c["after"][f"chat {v}"]["mean"] > 0 else "B"
for g, l in grp.items():
    x = [c for c in C if any(tuple(r[:2]) == g for r in c["role"])]; v = g[0] if g[0] != "control" else "paper"; kd = Counter(j[c["id"]][used(c, v)]["kind"] for c in x for j in J); m = lambda t, k: np.mean([c["after"][f"{t} {v}"][k] for c in x])
    say(f"  {l:<20} n {len(x)}  types 1/2/3/not known: " + "/".join(str(sum(TY[c["id"]] == t for c in x)) for t in (1, 2, 3, 0)) + "   kind of the side it moves to: " + ", ".join(f"{k} {n / 2:.0f}" for k, n in kd.most_common(4)) + "\n" + " " * 23 + "who moves them, % (ordinary answers | the 19 questions): " + "; ".join(f"{n} {m('chat', k):.0f} | {m('paths', k):.0f}" for n, k in (("the vector directly", "direct"), ("heads", "heads"), ("other neurons", "neurons"), ("norm size", "norm"))))
say("\nHOW MUCH DO THEY MOVE: 19 questions against ordinary answers (mean |change of the firing|, ratio, median of the group and range). Carriers were chosen on 18 of the 19 questions, so some excess is expected; controls show the plain difference between the texts")
for g, l in grp.items():
    for v in ([g[0]] if g[0] != "control" else ["paper", "own"]): z = arr([c["after"][f"paths {v}"]["mean_abs"] / c["after"][f"chat {v}"]["mean_abs"] for c in C if any(tuple(r[:2]) == g for r in c["role"])]); say(f"  {l:<20} {v:<6} {np.median(z):6.1f} times  ({z.min():.1f} to {z.max():.1f})")
for g, l in list(grp.items()):
    say(f"\n{l.upper()}" + ("   (moves shown for the paper's vector)" if g[0] == "control" else "")); v = g[0] if g[0] != "control" else "paper"
    for c in [c for c in C if any(tuple(r[:2]) == g for r in c["role"])]:
        u, a, s = used(c, v), c["after"][f"chat {v}"], c["sides"]; o = "B" if u == "A" else "A"; n = J[0][c["id"]]; n2 = J[1][c["id"]]; S = s["+" if u == "A" else "-"]
        say(f"  {c['id']:<9} type {TY[c['id']] or '?'}  moves to {'+' if u == 'A' else '-'} by {abs(a['mean']) / c['sd']:.2f} sd in {100 * (a['up_share'] if u == 'A' else 1 - a['up_share']):.0f}% of words | direct {a['direct']:.0f}% | cos paper {c['cos_paper'] * (1 if u == 'A' else -1):+.2f}, own {c['cos_own'] * (1 if u == 'A' else -1):+.2f}\n      job: {n[u]['job']} ({n[u]['fits']}) / {n2[u]['job']} ({n2[u]['fits']});  other sign: {n[o]['job']} ({n[o]['fits']})\n      J-lens: {S['jlens']}\n      fed by: " + "; ".join(f"{d[1]} {100 * d[0]:.0f}% [{d[2]}]" for d in S["drivers"][:2]) + (f"; {S['driver_heads'][0][1]} {100 * S['driver_heads'][0][0]:.0f}%") + "   read by: " + "; ".join(f"{d[1]} [{d[2]}]" for d in S["readers"][:2]))
# prediction test
if (W / "pairs_key.json").exists():
    K = json.load(open(W / "pairs_key.json")); ST = K["statements"]; Y = {}
    for f in sorted(W.glob("pairs_??.json")):
        for p, x in json.load(open(f))["pairs"].items(): k = K["key"][p]; Y[k["arm"], k["i"], k["reading"]] = {k["codes"][c]: (0 if v == 0 else 1 if v == k["changed"] else -1) for c, v in x.items()}
    assert len(Y) == 180; sc = lambda arm, s: 100 * np.mean([Y[arm, i, "A"][s] for i in range(48)]); AN = {(r["arm"], r["i"]): len(r["answer"].split()) for r in json.load(open(B / "exp21/answers.json"))["answers"] if r["set"] == "B"}; gl = [s for s, x in enumerate(ST) if x["group"] == "general"]
    chk = [(Y[a, i, "A"][gl[0]], np.sign(AN[a, i] - AN["none", i])) for a in ("paper", "own", "none2") for i in range(48) if max(AN[a, i], AN["none", i]) > 1.2 * min(AN[a, i], AN["none", i])]; ex = np.mean([x == y for x, y in chk]); base = np.mean([sc("none2", s) for s in range(len(ST))]); two = [(Y[k][s], Y[k[0], k[1], "A"][s]) for k in Y if k[2] == "B" for s in range(len(ST))]
    say(f"\nPREDICTION TEST. Judge exam: 'is longer' right in {100 * ex:.0f}% of {len(chk)} pairs; normal against normal gives {base:+.1f} on average; the same pair turned round: same verdict {100 * np.mean([a == b for a, b in two]):.0f}%, opposite {100 * np.mean([a * b == -1 for a, b in two]):.1f}% -> exam {'passed' if ex >= .9 and abs(base) <= 10 else 'NOT passed'}")
    say("  median words: " + ", ".join(f"{a} {np.median([AN[a, i] for i in range(48)]):.0f}" for a in ("none", "none2", "paper", "own"))); [say(f"  {ST[s]['say']:<45}" + ", ".join(f"{a} {sc(a, s):+.0f}" for a in ("paper", "own", "none2"))) for s in gl]
    D = {(v, g, h): np.mean([sc(v, s) for s, x in enumerate(ST) if (x["vector"], x["group"], x.get("helper")) == (v, g, h)]) for v in ("paper", "own") for g in ("real", "control") for h in (1, 2)}; real, con = [np.mean([D[v, g, h] for v in ("paper", "own") for h in (1, 2)]) for g in ("real", "control")]
    from itertools import combinations
    sp = []; ks = {v: [k for k in D if k[0] == v] for v in ("paper", "own")}
    for a in combinations(ks["paper"], 2):
        for b in combinations(ks["own"], 2): r = np.mean([D[k] for k in a + b]); c = np.mean([D[k] for k in D if k not in a + b]); sp.append(r - c)
    p = np.mean([x >= real - con - 1e-9 for x in sp]); say(f"  real statements {real:+.1f}, control statements {con:+.1f}, difference {real - con:+.1f}; share of the 36 splits at least as good {p:.3f}\n  THE RULE: neuron reading predicts side effects: {bool(real - con >= 20 and real >= 10 and p <= 1 / 36 + 1e-9)}"); say("  per batch: " + ", ".join(f"{v} {g} {h}: {x:+.0f}" for (v, g, h), x in D.items()))
    for v in ("paper", "own"):
        for g in ("real", "control"): say(f"  {v}, {g}"); [say(f"    {sc(v, s):+4.0f}  (normal against normal {sc('none2', s):+.0f})  {x['text']}") for s, x in enumerate(ST) if (x["vector"], x["group"]) == (v, g)]
(ROOT / "results/exp21").mkdir(exist_ok=True); (ROOT / "results/exp21/report.txt").write_text("\n".join(out) + "\n")
