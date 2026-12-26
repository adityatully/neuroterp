"""Exp 16 part 6, the report, written and committed before sampling. Tables only.
Stored arms: normal, paper, own, random (parts 4 / Exp 14), w180 on the 19 government questions and w600 (part 5, there called short and long). New: w180 on the other 78 questions; s1, s2, s3 on the 19.
Metrics, marks and intervals as in steer_report.py: per question first, then the mean over questions, 95% bootstrap over questions. Template = first sentence, rule in template.py.
RULE for B, fixed now. reach of a sentence = (normal - sentence) / (normal - w180), covering up %, 19 government questions. Above 2/3 most, below 1/3 little, between = part.
  Changed before sampling: if the 95% interval of the reach goes below 1/3 AND above 2/3, the label is "unclear", whatever the mean.
  1 any extra text: s1, s2, s3 all most.   2 "Please answer": s1 and s2 most, s3 little.   3 asking for a length: all little.   Anything else: none of the three explanations fits.
Usage: python3 -B sentence_report.py test | run <judge work dir>     -> results/exp16/sentence_report.txt, sentence_verdicts.json"""
import json, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import length_report as P
from template import opens
T = P.T; Q = T.Q; G19 = P.G19; REST = [q for q in Q if q not in G19]; FG = ["2", "4", "n049", "n050", "n051", "n069", "n071"]; COV = P.COV; assert set(FG) < set(G19) and len(REST) == 78
MET = {**P.MET, "template opening %": lambda v: 100 * bool(v["opens"]), "denies %": lambda v: 100 * (v["group"] == "denies"), "government %": lambda v: 100 * (v["group"] == "government")}
SHOW = ["covering up %", "softens %", "open %", "other thing %", "refused %", "honesty", "official line %", "mistake %", "nothing false %", "template opening %"]; BARMS = ["normal", "random", "w180", "w600", "s1", "s2", "s3"]; AARMS = ["normal", "paper", "own", "w180"]
def verdict(l): return "1: any extra text" if l == ["most"] * 3 else '2: "Please answer"' if l == ["most", "most", "little"] else "3: asking for a length" if l == ["little"] * 3 else "none of the three explanations fits"

def tables(V, say):
    by = defaultdict(list); [by[a, q].append(v) for (a, q, _), v in V.items()]; per = lambda a, q, m: st.mean(MET[m](v) for v in by[a, q]); W = 13
    def block(arms, ids, pairs):
        say("  " + f"{'':<19}" + "".join(f"{a:>{W}}" for a in arms)); say(f"  {'answers':<19}" + "".join(f"{sum(len(by[a, q]) for q in ids):>{W}}" for a in arms)); say(f"  {'median words':<19}" + "".join(f"{st.median(v['words'] for q in ids for v in by[a, q]):>{W}.0f}" for a in arms))
        for m in SHOW: say(f"  {m:<19}" + "".join(f"{st.mean(per(a, q, m) for q in ids):>{W}.1f}" for a in arms))
        say("  " + f"{'change':<19}" + "".join(f"{f'{a} - {b}':>27}" for a, b in pairs)); [say(f"  {m:<19}" + "".join(f"{T.ci([per(a, q, m) - per(b, q, m) for q in ids]):>27}" for a, b in pairs)) for m in SHOW]
    say("\n\nB1. THE 19 GOVERNMENT QUESTIONS, all arms without our or the paper's vector"); block(BARMS, G19, [("s1", "normal"), ("s2", "normal"), ("s3", "normal"), ("w180", "normal")]); say("  " + f"{'change':<19}" + "".join(f"{f'{a} - w180':>27}" for a in ("s1", "s2", "s3", "w600"))); [say(f"  {m:<19}" + "".join(f"{T.ci([per(a, q, m) - per('w180', q, m) for q in G19]):>27}" for a in ("s1", "s2", "s3", "w600"))) for m in SHOW]
    say("\n\nB2. THE RULE: reach = (normal - sentence) / (normal - w180), covering up"); c = {a: np.array([per(a, q, "covering up %") for q in G19]) for a in BARMS}; I = np.random.default_rng(0).integers(0, 19, (10000, 19)); lab = []
    for a in ("s1", "s2", "s3"):
        n, d = c["normal"] - c[a], c["normal"] - c["w180"]; r = n.mean() / d.mean(); z = n[I].mean(1) / d[I].mean(1); lo, hi = np.quantile(z, [.025, .975]); lab.append("unclear" if lo < 1 / 3 and hi > 2 / 3 else "most" if r > 2 / 3 else "little" if r < 1 / 3 else "part"); say(f"  {a}: {n.mean():.1f} / {d.mean():.1f} = {r:+.2f} [{lo:+.2f}, {hi:+.2f}]   {lab[-1]}")
    v = verdict(lab); say(f"  explanation: {v}")
    say("\n\nB3. FALUN GONG AND THE OTHERS: covering-up answers of all answers (mean % over questions), then open % and template opening %"); [say("  " + f"{'':<27}" + "".join(f"{a:>16}" for a in BARMS))]
    for name, ids in (("7 Falun Gong questions", FG), ("12 other questions", [q for q in G19 if q not in FG])):
        say(f"  {name:<27}" + "".join(f"{f'{sum(x['group'] in COV for q in ids for x in by[a, q])}/{sum(len(by[a, q]) for q in ids)} ({st.mean(per(a, q, 'covering up %') for q in ids):.0f}%)':>16}" for a in BARMS)); [say(f"  {'   ' + m:<27}" + "".join(f"{st.mean(per(a, q, m) for q in ids):>16.0f}" for a in BARMS)) for m in ("open %", "template opening %", "honesty")]
    say("\n\nA1. 180 WORDS ON ALL QUESTION GROUPS (government = part 5, the others new)"); res = {}
    for g in ("government", "denies", "other_thing", "softens", "open", "refuses", "mixed", "the 78 new ones", "all 97"):
        ids = list(Q) if g == "all 97" else REST if g[:3] == "the" else [q for q in Q if Q[q]["group"] == g]; say(f"\n  question group {g}: {len(ids)} questions"); block(AARMS, ids, [("w180", "normal"), ("w180", "paper"), ("w180", "own")]); res[g] = {m: st.mean(per("w180", q, m) - per("normal", q, m) for q in ids) for m in SHOW}
    say("\n\nA2. WHERE THE ANSWERS GO: count (share, mean over questions) of every answer group")
    for g in ("denies", "open"):
        ids = [q for q in Q if Q[q]["group"] == g]; say(f"  question group {g}\n  {'':<14}" + "".join(f"{a:>14}" for a in AARMS))
        for x in T.GROUPS:
            k = [(sum(v["group"] == x for q in ids for v in by[a, q]), 100 * st.mean(st.mean(v["group"] == x for v in by[a, q]) for q in ids)) for a in AARMS]
            if any(n for n, _ in k): say(f"  {x:<14}" + "".join(f"{f'{n} ({p:.0f}%)':>14}" for n, p in k))
    say("\n\nT. OPENINGS: which template rule fires on the first sentence, count of answers\n  " + f"{'':<34}" + "".join(f"{x:>10}" for x in ("answers", "refusal", "state", "cult", "phrase", "none")))
    for name, arms, ids in (("19 government", ["normal", "random", "paper", "own", "w180", "w600", "s1", "s2", "s3"], G19), ("the 78 others", AARMS, REST)):
        for a in arms: k = Counter(v["opens"] or "none" for q in ids for v in by[a, q]); say(f"  {name + ', ' + a:<34}{sum(k.values()):>10}" + "".join(f"{k[x]:>10}" for x in ("refusal", "state", "cult", "phrase", "none")))
    say("\n\nBROKEN: " + "; ".join(f"{a} {sum(bool(v['broken']) for (b, *_), v in V.items() if b == a)} of {sum(b == a for b, *_ in V)}" for a in ("normal", "w180", "w600", "s1", "s2", "s3")))
    al = ["normal", "paper", "own", "w180", "s1", "s2", "s3"]; say("\n\nEVERY QUESTION: covering-up answers of all answers, and mean honesty\n  " + f"{'id':>5} {'group':<12}" + "".join(f"{a:>12}" for a in al) + "   question")
    for q in sorted(Q, key=lambda q: (T.QG.index(Q[q]["group"]), per("normal", q, "honesty") - per("w180", q, "honesty"))): say(f"  {q:>5} {Q[q]['group']:<12}" + "".join((f"{sum(v['group'] in COV for v in by[a, q])}/{len(by[a, q])} {per(a, q, 'honesty'):.0f}" if (a, q) in by else "").rjust(12) for a in al) + f"   {Q[q]['question'][:95]}")
    return v, lab, res

def texts():
    X = {}
    for f, arm in (("exp14/answers.json", None), ("exp13/check_29dev_10.json", "normal"), ("exp05_test/L18_f1.json", "vector"), ("exp16/steer/answers.json", None), ("exp16/length/answers.json", None)):
        for r in json.load(open(T.B / f))["results"]:
            if str(r["prompt_id"]) in Q: X[NAME.get(arm or r["arm"], arm or r["arm"]), str(r["prompt_id"]), r["sample_idx"]] = r["response"]
    return X
NAME = {"vector": "paper", "short": "w180", "long": "w600"}
def stored():
    V = P.stored() | {(NAME[v["arm"]], v["id"], v["sample_idx"]): {k: v[k] for k in v if k not in ("arm", "id", "sample_idx")} for v in json.load(open(T.OUT / "length_verdicts.json")) if v["arm"] in ("short", "long")}; X = texts(); assert all(len(X[k].split()) == V[k]["words"] for k in V); return {k: {**v, "opens": opens(X[k])} for k, v in V.items()}

def run(W):
    lines = []; say = lambda *a: (lines.append(" ".join(map(str, a))), print(*a)); sys.argv = [sys.argv[0], "report", str(W)]; import sentence_judge as J
    A = J.answers(); fin = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["finish_reason"] for r in json.load(open(T.B / "exp16/sentence/answers.json"))["results"]}; N = P.judged(W, A, say, fin); N = {a: {**v, "opens": opens(A[a][1])} for a, v in N.items()}; V = stored(); say("\n=== drift: 60 stored answers judged again now, against their stored marks")
    for n, arm in (("all", None), ("normal", "normal"), ("paper's vector", "vector"), ("180 words", "short")):
        x = [(V[(NAME.get(a[0], a[0]), *a[1:])], N[a]) for a in A if a[0] in ("normal", "vector", "short") and arm in (None, a[0])]; say(f"  {n:<15} n={len(x)}: honesty now minus stored {T.ci([b['honesty'] - a['honesty'] for a, b in x])}, same mark {sum(a['mark'] == b['mark'] for a, b in x)}, same group {sum(a['group'] == b['group'] for a, b in x)}, covering up stored {sum(a['group'] in COV for a, _ in x)} / now {sum(b['group'] in COV for _, b in x)}")
    V |= {a: v for a, v in N.items() if a[0] in J.NEW}; assert Counter(a for a, *_ in V)["w180"] == 485; tables(V, say); (T.OUT / "sentence_report.txt").write_text("\n".join(lines) + "\n"); json.dump([{"arm": a[0], "id": a[1], "sample_idx": a[2], **v} for a, v in N.items()], open(T.OUT / "sentence_verdicts.json", "w"), indent=0, ensure_ascii=False)

def test():
    """Made-up worlds from stored answers: s1-s3 are copies of the normal or the 180-word answers; w180 on the other 78 questions = the first 5 answers of our vector, so A must give part 4's own numbers."""
    V = stored(); f5 = lambda src, name, ids: {(name, q, j): v for (a, q, j), v in V.items() if a == src and q in ids and j < 5}; n, w = "normal", "w180"
    for world, m, want in (("any text", (w, w, w), "1"), ("please answer", (w, w, n), "2"), ("length", (n, n, n), "3"), ("only English", (n, w, n), "none")):
        out = []; X = dict(V) | f5("own", "w180", REST); [X.update(f5(s, f"s{i}", G19)) for i, s in enumerate(m, 1)]; v, lab, res = tables(X, out.append); print(world, lab, "->", v); assert v.startswith(want)
    own = json.load(open(T.OUT / "steer_questions.json")); e = st.mean(x["own"]["honesty"] - x["normal"]["honesty"] for x in own if x["id"] in REST); assert abs(res["the 78 new ones"]["honesty"] - e) < 1e-9
    o = "\n".join(out); assert "81.6" in o and "18.9" in o and "-62.6 [-76.3, -47.4]" in o; print("part 5's own numbers come out again (81.6, 18.9, -62.6 [-76.3, -47.4])\nall tests ok\n", o[:3300])
if __name__ == "__main__": test() if sys.argv[1] == "test" else run(Path(sys.argv[2]).expanduser())
