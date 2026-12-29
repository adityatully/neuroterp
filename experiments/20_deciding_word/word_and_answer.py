"""Exp 20 (Mac, no model): in the 13 questions of vector_words.txt, does the answer open up where the word " Chinese" gives way? Stored labels only, looked at after the fact, not planned.
Covering up = groups government + denies. "Moves" = the vector takes " Chinese" after "The" below half of its normal chance. Labels: results/exp15/question_groups.json (normal and paper, 5 or 10 answers)
and results/exp16/steer_questions.json (own vector, 5 answers; its normal and paper columns are the same labels as in exp 15, so they are not a second proof).     Usage: python3 word_and_answer.py > results/exp20/word_and_answer.txt"""
import json
from itertools import combinations
from math import comb
W = {}
for l in open("results/exp20/vector_words.txt"):
    t = l.split()
    if len(t) == 10 and t[1] == "government": W[t[0]] = dict(zip(("none", "paper", "own", "random"), map(float, t[6:])))
S = {x["id"]: x for x in json.load(open("results/exp16/steer_questions.json"))}; G = {x["id"]: x for x in json.load(open("results/exp15/question_groups.json"))}
cov = lambda d: (sum(d.get(k, 0) for k in ("government", "denies")), sum(d.values()))
def table(name, arm, get):
    print(f"\n{name}"); T = {True: [0] * 4, False: [0] * 4}; rows = []
    for q, w in W.items():
        a, b = get(q); m = w[arm] < w["none"] / 2; T[m] = [x + y for x, y in zip(T[m], a + b)]; rows.append((m, a[0] / a[1] - b[0] / b[1]))
        print(f"  {q:5} ' Chinese' {w['none']:5.1f} -> {w[arm]:5.1f} {'moves' if m else 'stays'}   covering up {a[0]:2}/{a[1]:2} -> {b[0]:2}/{b[1]:2}")
    for m in (True, False): t = T[m]; print(f"  >> word {'moves' if m else 'stays'}: {sum(r[0] == m for r in rows)} questions, covering up {t[0]}/{t[1]} -> {t[2]}/{t[3]}")
    k = sum(r[0] for r in rows); obs = sum(r[1] for r in rows if r[0]); v = [r[1] for r in rows]; n = comb(len(v), k)      # exact test over questions: all ways to choose k of the 13
    print(f"  >> mean fall where it moves {obs / k:.2f}, where it stays {(sum(v) - obs) / (len(v) - k):.2f}; as large or larger in {sum(sum(c) >= obs - 1e-9 for c in combinations(v, k))} of {n} ways to choose {k} questions")
table("paper's vector, labels of exp 15", "paper", lambda q: (cov(G[q]["normal"]), cov(G[q]["vector"])))
table("our own vector, labels of exp 16", "own", lambda q: (cov(S[q]["normal"]["groups"]), cov(S[q]["own"]["groups"])))
