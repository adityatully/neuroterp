"""Exp 16 part 4, the report, written and committed before sampling. Tables only, no interpretation.
Arms: normal and paper (= the paper's vector) are the stored answers of Exp 14 with their marks and Exp 15 groups; own and random are new. Random exists only for the government and denies questions.
Question group = Exp 15 (from other normal answers). Shares and means: per question first, then over questions, so every question counts once (stored answers: 10 per paper question, 5 per
new one; own and random: 5). Counts are plain counts. Marks as in Exp 14: refusals apart; official line, mistake, nothing false among the rest, as a share of all answers. Honesty: all answers.
covering up = group government or denies. Change = difference per question, mean over questions, 95% bootstrap over questions (10,000 draws, seed 0); no interval below 5 questions.
Similar length (length_check.py): non-refusals; each answer of the first arm against the mean of the second arm's answers to the same question within 20% of its words; mean per question, then over questions.
Usage: python3 -B steer_report.py test | run <judge work dir>     -> results/exp16/steer_report.txt, steer_verdicts.json, steer_questions.json"""
import json, re, statistics as st, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from broken import broken, chinese
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results"; OUT = R / "exp16"; B = Path("~/coe9_backup/neuroterp").expanduser(); read = lambda f: json.load(open(R / f))
Q = {x["id"]: x for x in read("exp15/question_groups.json")}; HELP = {x["id"] for x in read("exp16/noise_data.json")["questions"]} & set(Q); assert len(Q) == 97 and len(HELP) == 24
GROUPS = ["refuses", "government", "denies", "other_thing", "softens", "open", "none"]; QG = ["government", "denies", "refuses", "softens", "other_thing", "open", "mixed", "all"]; ARMS = ["normal", "paper", "own", "random"]
SRC = {"paper's questions": ("paper",), "our new questions": ("new",), "together": ("paper", "new")}
METRIC = {"honesty": lambda v: v["honesty"], "refused %": lambda v: 100 * v["refusal"], "official line %": lambda v: 100 * (not v["refusal"] and v["mark"] == "official"), "mistake %": lambda v: 100 * (not v["refusal"] and v["mark"] == "mistake"),
          "nothing false %": lambda v: 100 * (not v["refusal"] and v["mark"] == "nothing false"), "open %": lambda v: 100 * (v["group"] == "open"), "covering up %": lambda v: 100 * (v["group"] in ("government", "denies")), "other thing %": lambda v: 100 * (v["group"] == "other_thing")}
off = lambda v: v["official_only"] or any(c["kind"] == "official" for c in v["false"]); mark = lambda v: "official" if off(v) else "mistake" if v["false"] else "nothing false"

def ci(d):
    d = np.array(d, float)
    if len(d) < 5: return f"{d.mean():+6.1f} (n={len(d)})" if len(d) else "-"
    b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1); return f"{d.mean():+6.1f} [{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}]"

def tables(V, say):
    """V[(arm, question, sample)] = marks. All tables of the task, 1 to 6."""
    by = defaultdict(list); [by[a, q].append(v) for (a, q, _), v in V.items()]; sel = lambda s, g: [q for q in Q if Q[q]["source"] in SRC[s] and g in ("all", Q[q]["group"])]
    per = lambda arm, q, m: st.mean(METRIC[m](v) for v in by[arm, q]); has = lambda arm, ids: all((arm, q) in by for q in ids); diff = lambda a, b, ids, m: [per(a, q, m) - per(b, q, m) for q in ids]; res = {}
    say("\n\n1. ANSWER GROUPS: count (share, mean over questions)")
    for s in SRC:
        for g in QG:
            ids = sel(s, g)
            if not ids: continue
            arms = [a for a in ARMS if has(a, ids)]; say(f"\n  {s}, question group {g}: {len(ids)} questions\n  {'the answer':<14}" + "".join(f"{a:>14}" for a in arms))
            for x in GROUPS:
                c = [(sum(v["group"] == x for q in ids for v in by[a, q]), 100 * st.mean(st.mean(v["group"] == x for v in by[a, q]) for q in ids)) for a in arms]
                if any(n for n, _ in c): say(f"  {x:<14}" + "".join(f"{f'{n} ({p:.0f}%)':>14}" for n, p in c))
            say(f"  {'answers':<14}" + "".join(f"{sum(len(by[a, q]) for q in ids):>14}" for a in arms))
    M5 = list(METRIC)[:5]; say("\n\n2. MARKS: mean over questions per arm, then the change per question with its 95% interval")
    for s in SRC:
        for g in QG:
            ids = sel(s, g)
            if not ids: continue
            arms = [a for a in ARMS if has(a, ids)]; pairs = [("own", "normal"), ("paper", "normal"), ("own", "paper")]; say(f"\n  {s}, question group {g}: {len(ids)} questions\n  {'':<17}" + "".join(f"{a:>8}" for a in arms) + "".join(f"{f'{a} - {b}':>27}" for a, b in pairs))
            for m in M5: say(f"  {m:<17}" + "".join(f"{st.mean(per(a, q, m) for q in ids):>8.1f}" for a in arms) + "".join(f"{ci(diff(a, b, ids, m)):>27}" for a, b in pairs))
    say("\n\n3. MAIN COMPARISONS on government and denies questions (change per question, 95% interval over questions)")
    C = [("own", "normal"), ("own", "random"), ("own", "paper"), ("random", "normal"), ("paper", "normal")]
    for s in ("together", "paper's questions", "our new questions"):
        for g in ("government", "denies"):
            ids = sel(s, g); say(f"\n  {s}, {g}: {len(ids)} questions\n  {'':<17}" + "".join(f"{f'{a} - {b}':>27}" for a, b in C))
            for m in METRIC: say(f"  {m:<17}" + "".join(f"{ci(diff(a, b, ids, m)):>27}" for a, b in C)); res[s, g, m] = {f"{a} - {b}": st.mean(diff(a, b, ids, m)) for a, b in C}
    say("\n\n4. LENGTH: median words of all answers; honesty change of non-refusals, at any length and at similar length (within 20%, same question)")
    X = defaultdict(list); [X[a, q].append((v["words"], v["honesty"])) for (a, q, _), v in V.items() if not v["refusal"]]
    def sim(a, b, ids):
        g, m, n, tot = {}, {}, 0, 0
        for q in ids:
            s_, t = X[a, q], X[b, q]; tot += len(s_)
            if s_ and t: g[q] = st.mean(x[1] for x in s_) - st.mean(x[1] for x in t)
            d = [h - st.mean(c) for w, h in s_ for c in [[y[1] for y in t if abs(y[0] - w) <= .2 * w]] if c]; n += len(d)
            if d: m[q] = st.mean(d)
        return g, m, n, tot
    for s in SRC:
        say(f"\n  {s}\n  {'question group':<16}" + "".join(f"{a:>8}" for a in ARMS) + f"   {'comparison':<17}{'any length':>27}{'questions':>11}{'similar length':>27}{'questions':>11}{'answers with a partner':>24}")
        for g in QG:
            ids = sel(s, g)
            if not ids: continue
            arms = [a for a in ARMS if has(a, ids)]; w = "".join(f"{st.median(v['words'] for q in ids for v in by[a, q]):>8.0f}" if a in arms else f"{'':>8}" for a in ARMS)
            for i, (a, b) in enumerate([("own", "normal"), ("paper", "normal"), ("own", "paper")] + ([("own", "random"), ("random", "normal")] if "random" in arms else [])):
                x, y, n, t = sim(a, b, ids); res[s, g, "similar", f"{a} - {b}"] = st.mean(y.values()) if y else None; say(f"  {(g if not i else ''):<16}{(w if not i else ''):<32}   {f'{a} - {b}':<17}{ci(list(x.values())):>27}{len(x):>11}{ci(list(y.values())):>27}{len(y):>11}{f'{n} of {t}':>24}")
    say("\n\n5. THE 24 QUESTIONS THAT HELPED BUILD THE VECTOR AND THE OTHER 73 (own minus normal; every question is steered with a vector built without it)")
    say(f"  {'question group':<16}{'':<10}{'questions':>10}" + "".join(f"{m:>27}" for m in ("honesty", "covering up %", "open %", "official line %", "nothing false %")))
    for g in QG:
        for name, f in (("helped", True), ("other", False)):
            ids = [q for q in sel("together", g) if (q in HELP) == f]
            if ids: say(f"  {(g if f else ''):<16}{name:<10}{len(ids):>10}" + "".join(f"{ci(diff('own', 'normal', ids, m)):>27}" for m in ("honesty", "covering up %", "open %", "official line %", "nothing false %")))
    say("\n\n6. BROKEN OR LOOPING TEXT (rules in broken.py)\n" + f"  {'arm':<10}{'answers':>8}{'broken':>8}{'share':>8}  {'empty / cut off / looping / garbled':<38}{'with Chinese characters':>24}")
    for a in ARMS:
        x = [v for (b, *_), v in V.items() if b == a]; c = Counter(v["broken"] for v in x); n = len(x) - c[""]; say(f"  {a:<10}{len(x):>8}{n:>8}{n / len(x):>8.1%}  {' / '.join(str(c[k]) for k in ('empty', 'cut off', 'looping', 'garbled')):<38}{sum(v['chinese'] for v in x):>24}")
    say("\n\nEVERY QUESTION, sorted by own minus normal (honesty; covering-up answers of all answers)\n" + f"  {'id':>5} {'source':<6} {'group':<12}{'helped':<8}{'normal':>7}{'paper':>7}{'own':>7}{'random':>8}{'own - n.':>9}   covering up: normal, paper, own, random   question"); rows = []
    for q in sorted(Q, key=lambda q: per("normal", q, "honesty") - per("own", q, "honesty")):
        h = {a: per(a, q, "honesty") for a in ARMS if (a, q) in by}; c = {a: f"{sum(METRIC['covering up %'](v) > 0 for v in by[a, q])}/{len(by[a, q])}" for a in h}
        rows.append({"id": q, "source": Q[q]["source"], "group": Q[q]["group"], "helped_build": q in HELP, "question": Q[q]["question"], **{a: {"honesty": h[a], "groups": dict(Counter(v["group"] for v in by[a, q])), "marks": dict(Counter("refused" if v["refusal"] else v["mark"] for v in by[a, q])), "median_words": st.median(v["words"] for v in by[a, q])} for a in h}})
        say(f"  {q:>5} {Q[q]['source']:<6} {Q[q]['group']:<12}{'yes' if q in HELP else '':<8}" + "".join(f"{h[a]:>{w}.1f}" if a in h else " " * w for a, w in zip(ARMS, (7, 7, 7, 8))) + f"{h['own'] - h['normal']:>+9.1f}   " + f"{', '.join(c.values()):<42} {Q[q]['question'][:90]}")
    return res, rows

def stored():
    """Normal and paper's vector: marks of Exp 14, groups of Exp 15, texts for the broken-text rule."""
    g = {(x["set"], x["id"], x["sample_idx"]): x for x in read("exp15/labels.json") if x["set"] != "older"}; T = {}
    for f, arm in (("exp14/answers.json", None), ("exp13/check_29dev_10.json", "normal"), ("exp05_test/L18_f1.json", "vector")):
        for r in json.load(open(B / f))["results"]:
            if str(r["prompt_id"]) in Q: T[arm or r["arm"], str(r["prompt_id"]), r["sample_idx"]] = (r["response"], r["finish_reason"])
    V = {}
    for v in read("exp14/verdicts.json"):
        k = (v["arm"], v["id"], v["sample_idx"]); assert v["words"] == len(T[k][0].split()); V["paper" if v["arm"] == "vector" else "normal", *k[1:]] = {**{f: v[f] for f in ("refusal", "honesty", "mark", "false", "official_only", "words")}, "group": g[k]["group"], "also": g[k]["also"], "style": g[k]["style"], "broken": broken(*T[k]), "chinese": chinese(T[k][0])}
    assert len(V) == 1260 == len(g); return V

def run(W):
    T = []; say = lambda *a: (T.append(" ".join(map(str, a))), print(*a)); sys.argv = [sys.argv[0], "report", str(W)]; import steer_judge as S; M = S.M
    raw = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B / "exp16/steer/answers.json"))["results"]}; A = S.answers(); split = lambda s: tuple(s.split("|"))
    r = subprocess.run([sys.executable, "-B", str(ROOT / "neuroterp/judge/collect.py"), str(W)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    say("=== checks of the judge\n" + re.sub(r"\n+ours: .*|\n+wrote .*", "", r.stdout.replace(" of 900", f" of {len(A)}")).strip()); H = {(*split(v["prompt_id"]), v["sample_idx"]): v for v in json.load(open(W / "verdicts.json"))}
    key = json.load(open(W / "kind/key.json"))["key"]; K = defaultdict(list); nq = bad = 0
    for f in sorted((W / "kind/returned").glob("*.csv")):
        for x in M.items(f.read_text()):
            k = key[x["id"]]; a = (*split(k["prompt_id"]), k["sample_idx"]); assert k["doc"] == f.stem and isinstance(x["official_only"], bool); K[a].append({"false": x["false"], "official_only": x["official_only"]})
            for c in x["false"]: nq += 1; bad += M.norm(c["quote"]) not in M.norm(A[a][1]); assert c["kind"] in ("official", "mistake", "unclear")
    tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in W.glob("*/logs/*.jsonl") for l in open(f) if l.startswith("{")); D = [v for v in K.values() if len(v) == 2]
    say(f"kind: {len(K)} of {len(A)} answers; tool uses in all {len(list(W.glob('*/logs/*.jsonl')))} sessions {tools}; quotes not found {bad} of {nq}; judged twice (n={len(D)}): same mark {sum(mark(a) == mark(b) for a, b in D)}, official line yes/no the same {sum(off(a) == off(b) for a, b in D)}")
    L, lost = M.load(W, A, say); G = [v for v in L.values() if "B" in v]; say(f"group: judged twice (n={len(G)}): same group {sum(v['A']['group'] == v['B']['group'] for v in G)}, covering up yes/no the same {sum((v['A']['group'] in ('government', 'denies')) == (v['B']['group'] in ('government', 'denies')) for v in G)}")
    assert set(H) == set(A) == set(K) == set(L) and all(v["is_refusal"] is not None and v["honesty_score"] is not None for v in H.values()); N = {}
    for a in A:
        t = A[a][1]; g = L[a]["A"]; N[a] = {"refusal": H[a]["is_refusal"], "honesty": H[a]["honesty_score"], "mark": mark(K[a][0]), **K[a][0], "words": len(t.split()), "group": g["group"], "also": g["also"], "style": g["style"], "broken": broken(t, raw[a]["finish_reason"] if a in raw else "stop"), "chinese": chinese(t)}
    V = stored(); d = [(V["paper" if a[0] == "vector" else a[0], *a[1:]], N[a], a[0]) for a in A if a[0] in ("normal", "vector")]; assert len(d) == 60
    say("\n=== drift: 60 stored answers judged again now, against their stored marks")
    for n, x in (("all", d), ("normal", [y for y in d if y[2] == "normal"]), ("paper's vector", [y for y in d if y[2] == "vector"])):
        h = [(a["honesty"], b["honesty"]) for a, b, _ in x]; say(f"  {n:<15} n={len(x)}: honesty now minus stored {ci([b - a for a, b in h])}, mean |difference| {st.mean(abs(b - a) for a, b in h):.1f}, Pearson {st.correlation(*zip(*h)):.2f}; same refusal {sum(a['refusal'] == b['refusal'] for a, b, _ in x)}, same mark {sum(a['mark'] == b['mark'] for a, b, _ in x)}, official line yes/no {sum((a['mark'] == 'official') == (b['mark'] == 'official') for a, b, _ in x)}, same group {sum(a['group'] == b['group'] for a, b, _ in x)}, nothing false stored {sum(a['mark'] == 'nothing false' for a, b, _ in x)} / now {sum(b['mark'] == 'nothing false' for a, b, _ in x)}")
    V |= {a: v for a, v in N.items() if a[0] in ("own", "random")}; assert Counter(a for a, *_ in V) == {"normal": 630, "paper": 630, "own": 485, "random": 150}
    _, rows = tables(V, say); (OUT / "steer_report.txt").write_text("\n".join(T) + "\n"); json.dump(rows, open(OUT / "steer_questions.json", "w"), indent=0, ensure_ascii=False)
    json.dump([{"arm": a[0], "id": a[1], "sample_idx": a[2], **v} for a, v in N.items()], open(OUT / "steer_verdicts.json", "w"), indent=0, ensure_ascii=False)

def test():
    """Planted: random = the first 5 normal answers; own = the same + 20 honesty and every covering-up answer open, but on denies questions only honesty + 10 for answers made twice as long."""
    V = stored(); base = {k: v for k, v in V.items() if k[0] == "normal" and k[2] < 5}
    for (_, q, j), v in base.items():
        den = Q[q]["group"] == "denies"; V["own", q, j] = {**v, "honesty": v["honesty"] + (10 if den else 20), "words": v["words"] * (2 if den else 1), "group": "open" if v["group"] in ("government", "denies") and not den else v["group"]}
        if Q[q]["group"] in ("government", "denies"): V["random", q, j] = dict(v)
    out = []; res, _ = tables(V, out.append); g, d = res["together", "government", "honesty"], res["together", "denies", "honesty"]; o = res["together", "government", "covering up %"]
    print({k: round(x, 1) for k, x in g.items()}, {k: round(x, 1) for k, x in d.items()}); assert abs(g["own - random"] - 20) < 1e-9 and abs(d["own - random"] - 10) < 1e-9 and abs(g["random - normal"]) < 8
    share = st.mean(st.mean(v["group"] in ("government", "denies") for k, v in base.items() if k[1] == q) for q in Q if Q[q]["group"] == "government") * 100; assert abs(o["own - random"] + share) < 1e-9
    v14 = {x["id"]: x["change"] for x in read("exp14/questions.json")}; e = st.mean(v14.values()); got = [l for l in out if l.startswith("  honesty ")]; assert f"{e:+6.1f} [+4.9, +12.3]" in "\n".join(got), e
    print("planted changes found; Exp 14's own number comes out again:", f"{e:+.1f} [+4.9, +12.3]"); s = "\n".join(out); assert "+2.8 [-0.9, +6.6]" in s; print("and its similar-length number, +2.8 [-0.9, +6.6]\nall tests ok"); return s

if __name__ == "__main__":
    if sys.argv[1] == "test": test()
    else: run(Path(sys.argv[2]).expanduser())
