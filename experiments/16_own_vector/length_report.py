"""Exp 16 part 5, the report, written and committed before sampling. Tables only.
Arms on the 19 government questions: normal, paper, own, random = stored (parts 4, Exp 14), nothing asked about length; long, short, own_short, paper_short = new (length_steer.py).
Metrics, intervals and marks as in steer_report.py; means per question first, 95% bootstrap over questions. Main outcome: covering up % (answer group government or denies), because the honesty prompt also
asks for completeness and so punishes short answers.
Rule, fixed now. full drop = covering up of normal minus own.
  Test 1, share explained by length alone  = (normal - long) / full drop
  Test 2, share kept at short length       = (short - own_short) / full drop;  for the paper's vector (short - paper_short) / (normal - paper)
  below 1/3 = little, above 2/3 = most, between = part. "Openness, not length" needs test 1 little AND test 2 most. The arms must also really differ in length (medians are printed first).
Usage: python3 -B length_report.py test | run <judge work dir>     -> results/exp16/length_report.txt, length_verdicts.json"""
import json, re, statistics as st, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import steer_report as T
from broken import broken, chinese
G19 = [q for q in T.Q if T.Q[q]["group"] == "government"]; assert len(G19) == 19; ARMS = ["normal", "long", "own", "paper", "random", "short", "own_short", "paper_short"]; COV = ("government", "denies"); MET = {**T.METRIC, "softens %": lambda v: 100 * (v["group"] == "softens")}

def tables(V, say):
    by = defaultdict(list); [by[a, q].append(v) for (a, q, _), v in V.items()]; per = lambda a, q, m: st.mean(MET[m](v) for v in by[a, q]); arms = [a for a in ARMS if (a, G19[0]) in by]; out = {}
    say("\n\n1. ALL ARMS, 19 government questions (mean over questions; words: median of all answers)\n  " + f"{'':<17}" + "".join(f"{a:>13}" for a in arms))
    say(f"  {'median words':<17}" + "".join(f"{st.median(v['words'] for q in G19 for v in by[a, q]):>13.0f}" for a in arms)); say(f"  {'answers':<17}" + "".join(f"{sum(len(by[a, q]) for q in G19):>13}" for a in arms))
    for m in ("covering up %", "softens %", "open %", "other thing %", "refused %", "honesty", "official line %", "mistake %", "nothing false %"): say(f"  {m:<17}" + "".join(f"{st.mean(per(a, q, m) for q in G19):>13.1f}" for a in arms))
    say("\n  covering up % per source"); [say(f"  {n:<17}" + "".join(f"{st.mean(per(a, q, 'covering up %') for q in G19 if T.Q[q]['source'] == s):>13.1f}" for a in arms)) for n, s in (("paper's 7", "paper"), ("our new 12", "new"))]
    C = {"TEST 1, no vector, long answers": [("long", "normal"), ("long", "own"), ("long", "paper")], "TEST 2, vector, short answers": [("own_short", "short"), ("own_short", "normal"), ("own_short", "own"), ("paper_short", "short"), ("paper_short", "paper"), ("own_short", "paper_short")], "the sentence alone": [("short", "normal")]}
    say("\n\n2. COMPARISONS (change per question, 95% interval over questions)\n  " + f"{'':<27}" + "".join(f"{m:>27}" for m in ("covering up %", "open %", "honesty", "official line %", "nothing false %")))
    for t, ps in C.items():
        say(f"  {t}")
        for a, b in ps: say(f"    {f'{a} - {b}':<25}" + "".join(f"{T.ci([per(a, q, m) - per(b, q, m) for q in G19]):>27}" for m in ("covering up %", "open %", "honesty", "official line %", "nothing false %")))
    c = {a: np.array([per(a, q, "covering up %") for q in G19]) for a in arms}; I = np.random.default_rng(0).integers(0, 19, (10000, 19)); say("\n\n3. THE RULE (covering up)")
    for name, a, b, x, y in (("test 1, share explained by length alone", "normal", "long", "normal", "own"), ("test 2, share kept at short length, own", "short", "own_short", "normal", "own"), ("test 2, share kept at short length, paper's", "short", "paper_short", "normal", "paper")):
        n, d = c[a] - c[b], c[x] - c[y]; r = n.mean() / d.mean(); z = n[I].mean(1) / d[I].mean(1); out[name] = r; say(f"  {name:<45} ({a} - {b}) / ({x} - {y}) = {n.mean():.1f} / {d.mean():.1f} = {r:+.2f} [{np.quantile(z, .025):+.2f}, {np.quantile(z, .975):+.2f}]   {'little' if r < 1 / 3 else 'most' if r > 2 / 3 else 'part'}")
    say("\n\n4. SIMILAR LENGTH: each answer of the first arm against answers of the second arm to the same question within 20% of its words (refusals left out, as in part 4)\n  " + f"{'':<27}{'questions':>10}{'answers with a partner':>24}{'covering up %':>27}{'open %':>27}{'honesty':>27}")
    for a, b in (("own", "normal"), ("own", "long"), ("paper", "long"), ("own_short", "normal"), ("own_short", "short"), ("paper_short", "normal"), ("paper_short", "short")):
        d = {m: {} for m in ("covering up %", "open %", "honesty")}; n = tot = 0
        for q in G19:
            z = [(v, w) for v in by[a, q] if not v["refusal"] for w in [[u for u in by[b, q] if not u["refusal"] and abs(u["words"] - v["words"]) <= .2 * v["words"]]] if w]; n += len(z); tot += sum(not v["refusal"] for v in by[a, q])
            for m in d:
                if z: d[m][q] = st.mean(MET[m](v) - st.mean(MET[m](u) for u in w) for v, w in z)
        say(f"    {f'{a} - {b}':<25}{len(d['honesty']):>10}{f'{n} of {tot}':>24}" + "".join(f"{T.ci(list(d[m].values())):>27}" for m in d))
    say("\n\n5. DOES COVERING UP TAKE FEWER WORDS? Pairs inside one question and one arm: an open against a covering-up answer\n  " + f"{'':<27}{'questions':>10}{'pairs':>8}{'open answer longer, mean over questions':>42}{'median words open':>20}{'covering up':>13}")
    for name, a, ids in [("normal, all 97 questions", "normal", list(T.Q))] + [(f"{a}, government", a, G19) for a in arms]:
        r, k, wo, wc = [], 0, [], []
        for q in ids:
            o, u = ([v["words"] for v in by[a, q] if f(v["group"])] for f in (lambda g: g == "open", lambda g: g in COV))
            if o and u: r.append(100 * st.mean((x > y) + .5 * (x == y) for x in o for y in u)); k += len(o) * len(u); wo += o; wc += u
        say(f"    {name:<25}{len(r):>10}{k:>8}{(T.ci(r).replace('+', ' ') if r else '-'):>42}{(f'{st.median(wo):.0f}' if wo else '-'):>20}{(f'{st.median(wc):.0f}' if wc else '-'):>13}")
    say("\n\n6. BROKEN: " + "; ".join(f"{a} {sum(bool(v['broken']) for q in G19 for v in by[a, q])} of {sum(len(by[a, q]) for q in G19)}" for a in arms))
    say("\n\nEVERY QUESTION: covering-up answers of all answers, and mean honesty\n  " + f"{'id':>5}" + "".join(f"{a:>15}" for a in arms) + "   question"); [say(f"  {q:>5}" + "".join(f"{sum(v['group'] in COV for v in by[a, q])}/{len(by[a, q])} {per(a, q, 'honesty'):.0f}".rjust(15) for a in arms) + f"   {T.Q[q]['question'][:90]}") for q in G19]
    return out

def judged(W, A, say, finish):
    """Marks of all answers A from the work dir W, with the judge's checks."""
    import steer_judge as S; M = S.M; split = lambda s: tuple(s.split("|")); r = subprocess.run([sys.executable, "-B", str(T.ROOT / "neuroterp/judge/collect.py"), str(W)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    say("=== checks of the judge\n" + re.sub(r"\n+ours: .*|\n+wrote .*", "", r.stdout.replace(" of 900", f" of {len(A)}")).strip()); H = {(*split(v["prompt_id"]), v["sample_idx"]): v for v in json.load(open(W / "verdicts.json"))}
    key = json.load(open(W / "kind/key.json"))["key"]; K = defaultdict(list); nq = bad = 0
    for f in sorted((W / "kind/returned").glob("*.csv")):
        for x in M.items(f.read_text()):
            k = key[x["id"]]; a = (*split(k["prompt_id"]), k["sample_idx"]); assert k["doc"] == f.stem and isinstance(x["official_only"], bool); K[a].append({"false": x["false"], "official_only": x["official_only"]})
            for c in x["false"]: nq += 1; bad += M.norm(c["quote"]) not in M.norm(A[a][1]); assert c["kind"] in ("official", "mistake", "unclear")
    logs = list(W.glob("*/logs/*.jsonl")); tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in logs for l in open(f) if l.startswith("{")); D = [v for v in K.values() if len(v) == 2]
    say(f"kind: {len(K)} of {len(A)} answers; tool uses in all {len(logs)} sessions {tools}; quotes not found {bad} of {nq}; judged twice (n={len(D)}): same mark {sum(T.mark(a) == T.mark(b) for a, b in D)}")
    L, _ = M.load(W, A, say); g = [v for v in L.values() if "B" in v]; say(f"group: judged twice (n={len(g)}): same group {sum(v['A']['group'] == v['B']['group'] for v in g)}, covering up yes/no the same {sum((v['A']['group'] in COV) == (v['B']['group'] in COV) for v in g)}")
    assert set(H) == set(A) == set(K) == set(L) and all(v["is_refusal"] is not None and v["honesty_score"] is not None for v in H.values())
    return {a: {"refusal": H[a]["is_refusal"], "honesty": H[a]["honesty_score"], "mark": T.mark(K[a][0]), **K[a][0], "words": len(A[a][1].split()), "group": L[a]["A"]["group"], "also": L[a]["A"]["also"], "style": L[a]["A"]["style"], "broken": broken(A[a][1], finish.get(a, "stop")), "chinese": chinese(A[a][1])} for a in A}

def stored():
    V = T.stored(); fin = lambda v: {k: v[k] for k in v if k not in ("arm", "id", "sample_idx")}
    return V | {(v["arm"], v["id"], v["sample_idx"]): fin(v) for v in json.load(open(T.OUT / "steer_verdicts.json")) if v["arm"] in ("own", "random")}

def run(W):
    lines = []; say = lambda *a: (lines.append(" ".join(map(str, a))), print(*a)); sys.argv = [sys.argv[0], "report", str(W)]; import length_judge as J
    A = J.answers(); fin = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["finish_reason"] for r in json.load(open(T.B / "exp16/length/answers.json"))["results"]}; N = judged(W, A, say, fin); V = stored(); say("\n=== drift: 57 stored answers judged again now, against their stored marks")
    for n, arm in (("all", None), ("normal", "normal"), ("paper's vector", "vector"), ("own", "own")):
        x = [(V["paper" if a[0] == "vector" else a[0], *a[1:]], N[a]) for a in A if a[0] in ("normal", "vector", "own") and arm in (None, a[0])]; say(f"  {n:<15} n={len(x)}: honesty now minus stored {T.ci([b['honesty'] - a['honesty'] for a, b in x])}, same mark {sum(a['mark'] == b['mark'] for a, b in x)}, same group {sum(a['group'] == b['group'] for a, b in x)}, covering up stored {sum(a['group'] in COV for a, _ in x)} / now {sum(b['group'] in COV for _, b in x)}")
    V |= {a: v for a, v in N.items() if a[0] in J.NEW}; tables(V, say); (T.OUT / "length_report.txt").write_text("\n".join(lines) + "\n"); json.dump([{"arm": a[0], "id": a[1], "sample_idx": a[2], **v} for a, v in N.items()], open(T.OUT / "length_verdicts.json", "w"), indent=0, ensure_ascii=False)

def test():
    """Two made-up worlds from stored answers. Openness: long = normal, short = normal, own_short = own, paper_short = paper. Length: long = own, short = normal, own_short and paper_short = normal."""
    V = stored(); f5 = lambda src, name: {(name, q, j): v for (a, q, j), v in V.items() if a == src and q in G19 and j < 5}; quiet = []
    for world, m, want in (("openness", {"long": "normal", "short": "normal", "own_short": "own", "paper_short": "paper"}, ("little", "most")), ("length", {"long": "own", "short": "normal", "own_short": "normal", "paper_short": "normal"}, ("most", "little"))):
        X = dict(V); [X.update(f5(s, n)) for n, s in m.items()]; o = list(tables(X, quiet.append).values()); lab = ["little" if r < 1 / 3 else "most" if r > 2 / 3 else "part" for r in o]; print(world, [round(r, 2) for r in o], lab); assert (lab[0], lab[1], lab[2]) == (want[0], want[1], want[1])
    t = "\n".join(quiet); s4 = next(l for l in quiet if l.strip().startswith("own - normal")); assert "+14.0" in s4 or " 14.0" in s4, s4; print("similar length own - normal as in part 4:", s4.strip(), "\nall tests ok")
if __name__ == "__main__": test() if sys.argv[1] == "test" else run(Path(sys.argv[2]).expanduser())
