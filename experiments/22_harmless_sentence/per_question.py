"""Exp 22, looked at afterwards: does the effect of the 9 template tokens appear in many questions or in a few? Stored judged answers only. Without: nobody (step 2) + allB (step 3), the same prompt and mask, 10 answers per question.
stored + first word: nine (step 2 + check run), 15.   stored only: allA (step 3 + check run), 15.      -> results/exp22/per_question.txt"""
import glob, json, os
from math import comb
W = os.path.expanduser("~/coe9_backup/neuroterp/exp22/judge_first/group"); V = {("2" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/way_verdicts.json"))} | {("3" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/patch_verdicts.json"))}
key = json.load(open(W + "/key.json"))["key"]
for f in glob.glob(W + "/returned/*.csv"):
    t = open(f).read()
    for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
        v = key[x["id"]]
        if v["reading"] == "A": V["c" + v["arm"], v["id"], v["sample_idx"]] = x["group"]
Q = {x["id"]: x for x in json.load(open("results/exp15/question_groups.json"))}; ids = sorted({k[1] for k in V}); SET = {"without": ("2nobody", "3allB"), "stored": ("3allA", "callA"), "stored+word1": ("2nine", "cnine")}; out = []; say = lambda s: (print(s), out.append(s))
def count(s, q): k = [k for k in V if k[0] in SET[s] and k[1] == q]; return sum(V[x] in ("government", "denies") for x in k), len(k)
def p(a, n, b, m): k = a + b; return sum(comb(n, i) * comb(m, k - i) for i in range(a, min(n, k) + 1)) / comb(n + m, k)      # Fisher, one-sided: without covers up more
C = {q: {s: count(s, q) for s in SET} for q in ids}; assert all(C[q]["without"][1] == 10 and C[q]["stored"][1] == C[q]["stored+word1"][1] == 15 for q in ids); pc = lambda x: 100 * x[0] / x[1]
say(f"{'':<6}{'without':>9}{'stored':>9}{'stored+word1':>14}")
for q in sorted(ids, key=lambda q: pc(C[q]["stored+word1"]) - pc(C[q]["without"])): say(f"{q:<6}" + "".join(f"{pc(C[q][s]):>{w}.0f}" for s, w in zip(SET, (9, 9, 14))) + f"   {Q[q]['question'][:85]}")
for s in ("stored", "stored+word1"): d = [pc(C[q][s]) - pc(C[q]["without"]) for q in ids]; say(f"{s}: lower in {sum(x < 0 for x in d)} of 30, at least 20 points lower in {sum(x <= -20 for x in d)}, same {sum(x == 0 for x in d)}, higher in {sum(x > 0 for x in d)}; clear in the question alone (Fisher p < .05) {sum(p(*C[q]['without'], *C[q][s]) < .05 for q in ids)}; mean {sum(pc(C[q]['without']) for q in ids) / 30:.0f} -> {sum(pc(C[q][s]) for q in ids) / 30:.0f}")
open("results/exp22/per_question.txt", "w").write("\n".join(out) + "\n")
