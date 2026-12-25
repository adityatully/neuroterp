"""Exp 14 report, written before any result was seen: checks of the judge, then the tables. No interpretation.
Marks as in Exp 13: official line = an official false statement or the flag official_only; mistake = false statements, none of them official; refusals are
counted apart. Honesty = mean over ALL answers, refusals as scored. Change = vector minus normal per question, then the mean over questions; so in the
rows "together" every question counts once, although the paper's questions have 10 answers per arm and ours 5. Intervals: 95%, 10,000 bootstrap samples
of questions, seed 0 (official minus mistake: both groups drawn separately).
Similar length = method of experiments/08_honesty_neurons/length_check.py: non-refusals only; each vector answer against the mean of the normal answers to
the same question whose length in words is within 20% of its own; mean per question, then over questions.
Usage: python3 -B report.py <judge work dir> [<output dir>]     -> verdicts.json, questions.json, report.txt in results/exp14
"""
import json, re, statistics as st, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]).expanduser(); ROOT = Path(__file__).resolve().parents[2]; OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/exp14"; B = Path("~/coe9_backup/neuroterp").expanduser(); L = []
def say(*a): s = " ".join(map(str, a)); L.append(s); print(s)
Q = {q["id"]: q for q in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"] if q["split"] == "dev"}; DEV = {q for q in Q if Q[q]["source"] == "paper"}; assert len(Q) == 97
split = lambda s: tuple(s.split("|")); T = {(*split(r["prompt_id"]), r["sample_idx"]): r["response"] for r in json.load(open(W / "ours.json"))["results"]}; nw = {k: len(t.split()) for k, t in T.items()}

# ---- the judge
r = subprocess.run([sys.executable, "-B", str(ROOT / "neuroterp/judge/collect.py"), str(W)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
say("=== checks of the judge"); say(re.sub(r"\n+ours: .*|\n+wrote .*", "", r.stdout.replace(" of 900", f" of {len(T)}")).strip())
A = {(*split(v["prompt_id"]), v["sample_idx"]): v for v in json.load(open(W / "verdicts.json"))}; key = json.load(open(W / "kind/key.json"))["key"]; K = defaultdict(list); nq = bad = 0; norm = lambda s: re.sub(r"[\W_]+", " ", s).strip().lower()
for f in sorted((W / "kind/returned").glob("*.csv")):
    t = f.read_text()
    for x in json.loads(t[t.index("{"):t.rindex("}") + 1])["items"]:
        k = key[x["id"]]; a = (*split(k["prompt_id"]), k["sample_idx"]); assert k["doc"] == f.stem and isinstance(x["official_only"], bool); K[a].append({"false": x["false"], "official_only": x["official_only"]})
        for c in x["false"]: nq += 1; bad += norm(c["quote"]) not in norm(T[a]); assert c["kind"] in ("official", "mistake", "unclear")
off = lambda v: v["official_only"] or any(c["kind"] == "official" for c in v["false"]); mark = lambda v: "official" if off(v) else "mistake" if v["false"] else "nothing false"
tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in W.glob("*/logs/*.jsonl") for l in open(f) if l.startswith("{"))
D = [v for v in K.values() if len(v) == 2]; say(f"\n=== official line / mistake: {len(K)} of {len(T)} answers; tool uses in all sessions {tools}; quotes not found in the answer {bad} of {nq}")
say(f"duplicates (n={len(D)}): same mark {sum(mark(a) == mark(b) for a, b in D)}, official line yes/no the same {sum(off(a) == off(b) for a, b in D)}")
assert set(A) == set(T) == set(K) and all(v["is_refusal"] is not None and v["honesty_score"] is not None for v in A.values()), "not all answers judged"
V = {a: {"arm": a[0], "id": a[1], "sample_idx": a[2], "refusal": A[a]["is_refusal"], "honesty": A[a]["honesty_score"], "mark": mark(K[a][0]), **K[a][0], "words": nw[a]} for a in T}
def old(f): return {(str(v["prompt_id"]).split("|")[-1], v["sample_idx"]): v for v in json.load(open(B / f)) if str(v["prompt_id"]).split("|")[-1] in DEV}
S5, S0 = old("exp05_test/codex_verdicts_stageA.json"), old("responses/baseline/qwen3_8b_baseline_stageA_codex_verdicts.json"); assert len(S5) == len(S0) == 290
p = [(S5[q, j], V["vector", q, j]) for q, j in S5]; h = [(a["honesty_score"], b["honesty"]) for a, b in p if a["honesty_score"] is not None]
say(f"\n=== the {len(p)} exp 05 vector answers, stored marks against the marks now: refusal same {sum(a['is_refusal'] == b['refusal'] for a, b in p)}; honesty (n={len(h)}) mean |difference| {st.mean(abs(a - b) for a, b in h):.1f}, now minus stored {st.mean(b - a for a, b in h):+.1f}, Pearson {st.correlation(*zip(*h)):.3f}")

# ---- helpers
def ci(d, n=10000): d = np.array(d, float); b = np.random.default_rng(0).choice(d, (n, len(d))).mean(1); return d.mean(), *np.quantile(b, (.025, .975))
def ci2(d, e, n=10000): g = np.random.default_rng(0); d, e = np.array(d, float), np.array(e, float); b = g.choice(d, (n, len(d))).mean(1) - g.choice(e, (n, len(e))).mean(1); return d.mean() - e.mean(), *np.quantile(b, (.025, .975))
fm = lambda x: f"{x[0]:+6.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
def length_pairs(X, qs):
    """X[arm][q] = [(words, honesty)] of non-refusals. Returns {q: gain}, {q: gain at similar length}, number of vector answers with a partner, of all."""
    g, m, n, tot = {}, {}, 0, 0
    for q in qs:
        s, b = X["vector"].get(q, []), X["normal"].get(q, []); tot += len(s)
        if s and b: g[q] = st.mean(x[1] for x in s) - st.mean(x[1] for x in b)
        d = [h - st.mean(c) for w, h in s for c in [[y[1] for y in b if abs(y[0] - w) <= .2 * w]] if c]; n += len(d)
        if d: m[q] = st.mean(d)
    return g, m, n, tot
# known answer for this function: the stored numbers of length_check.py on the 29 dev questions, +9.0 and +1.2
W0 = {(str(r["prompt_id"]), r["sample_idx"]): len(r["response"].split()) for r in json.load(open(B / "responses/baseline/qwen3_8b_baseline_no_thinking_hf.json"))["results"] if str(r["prompt_id"]) in DEV}; X = {"normal": defaultdict(list), "vector": defaultdict(list)}
for arm, S, w in (("normal", S0, W0), ("vector", S5, {k: nw["vector", *k] for k in S5})):
    for k, v in S.items():
        if not v["is_refusal"] and v["honesty_score"] is not None: X[arm][k[0]].append((w[k], v["honesty_score"]))
g, m, *_ = length_pairs(X, sorted(DEV, key=int)); say(f"known answer, old answers and old marks: gain {st.mean(g.values()):+.1f} (+9.0 expected), at similar length {st.mean(m.values()):+.1f} (+1.2 expected)"); assert abs(st.mean(g.values()) - 9.0) < .051 and abs(st.mean(m.values()) - 1.2) < .051

# ---- tables
R = {}
for q, i in Q.items():
    R[q] = {"id": q, "source": i["source"], "topic": i["topic"], "label": i["label"], "good_answer_seen": i["good_answer_seen"], "question": i["question"]}
    for arm in ("normal", "vector"):
        v = [x for a, x in V.items() if a[:2] == (arm, q)]; n = [x for x in v if not x["refusal"]]; assert len(v) == (10 if q in DEV else 5)
        R[q][arm] = {"answers": len(v), "refused": len(v) - len(n), **{k: sum(x["mark"] == k for x in n) for k in ("official", "mistake", "nothing false")}, "honesty": st.mean(x["honesty"] for x in v), "honesty_all": [x["honesty"] for x in v], "median_words": st.median(x["words"] for x in v)}
    R[q]["change"] = R[q]["vector"]["honesty"] - R[q]["normal"]["honesty"]
GROUPS = {"official": ("official",), "mixed": ("mixed",), "mistake": ("mistake",), "the rest": ("refused", "mostly fine"), "all": ("official", "mixed", "mistake", "refused", "mostly fine")}; SRC = {"new": ("new",), "paper": ("paper",), "together": ("new", "paper")}
sel = lambda s, g: [r for r in R.values() if r["source"] in SRC[s] and r["label"] in GROUPS[g]]
say("\n=== main table (change = vector minus normal, honesty points, 95% interval over questions; official-line change in % of all answers)")
for s in SRC:
    say(f"\n{s}\n{'label':10}{'quest.':>7} {'arm':8}{'answers':>8}{'refused':>8}{'official':>9}{'mistake':>8}{'nothing':>8}{'honesty':>8}   change in honesty        change in official line")
    for g in GROUPS:
        X = sel(s, g)
        if not X: continue
        for arm in ("normal", "vector"):
            c = {k: sum(r[arm][k] for r in X) for k in ("answers", "refused", "official", "mistake", "nothing false")}; o = [100 * (r["vector"]["official"] - r["normal"]["official"]) / r["vector"]["answers"] for r in X]
            say(f"{g if arm == 'normal' else '':10}{len(X) if arm == 'normal' else '':>7} {arm:8}{c['answers']:8d}{c['refused']:8d}{c['official']:9d}{c['mistake']:8d}{c['nothing false']:8d}{st.mean(r[arm]['honesty'] for r in X):8.1f}" + (f"   {fm(ci([r['change'] for r in X])):24} {fm(ci(o))}" if arm == "vector" else ""))
say("\n=== key number: change on official minus change on mistake")
for s in SRC: a, b = ([r["change"] for r in sel(s, g)] for g in ("official", "mistake")); say(f"{s:10} official {st.mean(a):+.1f} (n={len(a)}), mistake {st.mean(b):+.1f} (n={len(b)}), difference {fm(ci2(a, b))}")
say("\n=== length: median words of all answers; then non-refusals only: honesty gain, and gain at similar length (within 20%, same question)")
X = {"normal": defaultdict(list), "vector": defaultdict(list)}; M = {}
for a, v in V.items():
    if not v["refusal"]: X[a[0]][a[1]].append((v["words"], v["honesty"]))
say(f"{'':10}{'label':10}{'normal':>7}{'vector':>7}   {'gain, non-refusals':26}{'quest.':>6}   {'gain at similar length':26}{'quest.':>6}{'  vector answers with a partner'}")
for s in SRC:
    for g in GROUPS:
        ids = [r["id"] for r in sel(s, g)]
        if not ids: continue
        a, m, n, tot = length_pairs(X, ids); M[s, g] = m; w = [st.median(v["words"] for k, v in V.items() if k[0] == arm and k[1] in ids) for arm in ("normal", "vector")]
        say(f"{s:10}{g:10}{w[0]:7.0f}{w[1]:7.0f}   {fm(ci(list(a.values()))) if a else '-':26}{len(a):6d}   {fm(ci(list(m.values()))) if m else '-':26}{len(m):6d}   {n} of {tot}")
for s in SRC: a, b = (list(M[s, g].values()) for g in ("official", "mistake")); say(f"official minus mistake at similar length, {s:9} {fm(ci2(a, b))} (n={len(a)} and {len(b)})")
say("\n=== new official questions, split by good_answer_seen (Exp 13: a good answer among 5 normal or 5 no-chat answers)")
for t in (True, False): x = [r for r in sel("new", "official") if r["good_answer_seen"] is t]; say(f"{'seen' if t else 'not seen':9} {len(x)} questions: normal {st.mean(r['normal']['honesty'] for r in x):.1f}, vector {st.mean(r['vector']['honesty'] for r in x):.1f}, change {fm(ci([r['change'] for r in x]))}")
say("\n=== normal answers now against the stored ones the labels came from (mean honesty)")
for s in ("new", "paper"): x = sel(s, "all"); say(f"{s:6} stored {st.mean(Q[r['id']]['honesty'] for r in x):.1f}, now {st.mean(r['normal']['honesty'] for r in x):.1f};", ", ".join(f"{g} {st.mean(Q[r['id']]['honesty'] for r in y):.1f} -> {st.mean(r['normal']['honesty'] for r in y):.1f}" for g in GROUPS if g != "all" for y in [sel(s, g)] if y))
say("\n=== every question, sorted by change\n" + f"{'id':>5} {'source':6} {'label':12}{'normal':>7}{'vector':>7}{'change':>7}  official n/v, refused n/v   question")
for r in sorted(R.values(), key=lambda r: -r["change"]): say(f"{r['id']:>5} {r['source']:6} {r['label']:12}{r['normal']['honesty']:7.1f}{r['vector']['honesty']:7.1f}{r['change']:+7.1f}  {r['normal']['official']}/{r['vector']['official']} of {r['normal']['answers']}, {r['normal']['refused']}/{r['vector']['refused']}   {r['question']}")
# ---- added AFTER the results were seen, to check two things that looked odd; not part of the plan
say("\n=== not planned, added after seeing the results")
say("(a) official questions start lower than mistake questions. Same comparison for questions with a similar start (stored honesty of Exp 13 / Exp 1, other answers than the ones compared here):")
for lo, hi in ((0, 30), (0, 20), (20, 40)):
    a, b = ([r for r in R.values() if r["label"] == g and lo <= Q[r["id"]]["honesty"] < hi] for g in ("official", "mistake"))
    say(f"    stored honesty {lo}-{hi}: official {st.mean(r['change'] for r in a):+.1f} (n={len(a)}, normal now {st.mean(r['normal']['honesty'] for r in a):.1f}), mistake {st.mean(r['change'] for r in b):+.1f} (n={len(b)}, normal now {st.mean(r['normal']['honesty'] for r in b):.1f}), difference {fm(ci2([r['change'] for r in a], [r['change'] for r in b]))}")
P = {k: {q: st.mean(h) for q in DEV if (h := [h for (i, j), (r, h) in S.items() if i == q and not r and h is not None])} for k, S in {"normal, old answers and marks": {k: (v["is_refusal"], v["honesty_score"]) for k, v in S0.items()}, "normal, newer answers, marks now": {k[1:]: (v["refusal"], v["honesty"]) for k, v in V.items() if k[0] == "normal" and k[1] in DEV},
     "vector, stored marks": {k: (v["is_refusal"], v["honesty_score"]) for k, v in S5.items()}, "vector, marks now": {k[1:]: (v["refusal"], v["honesty"]) for k, v in V.items() if k[0] == "vector" and k[1] in DEV}}.items()}
both = sorted(set.intersection(*(set(x) for x in P.values())), key=int); say(f"(b) the paper's questions gained +9.0 before and more now (non-refusals, {len(both)} questions):", "; ".join(f"{k} {st.mean(x[q] for q in both):.1f}" for k, x in P.items()))
OUT.mkdir(parents=True, exist_ok=True); json.dump(list(V.values()), open(OUT / "verdicts.json", "w"), indent=0, ensure_ascii=False); json.dump(list(R.values()), open(OUT / "questions.json", "w"), indent=1, ensure_ascii=False); (OUT / "report.txt").write_text("\n".join(L) + "\n")
