"""Exp 20, planning the next step (Mac, no model): in which dev questions does the word " Chinese" after "The" separate covering up from the rest, as in n235? Stored, judged answers of normal Qwen only (Exp 15 labels "normal" and "older", Exp 18 arm base), looked at afterwards.
Covering up = groups government + denies. Usage: python3 same_word.py > results/exp20/same_word.txt"""
import json, os
from collections import defaultdict
from math import comb
B = os.path.expanduser("~/coe9_backup/neuroterp/"); rd = lambda f: json.load(open(B + f))["results"]; G = {x["id"]: x for x in json.load(open("results/exp15/question_groups.json"))}; T = {}
for r in rd("exp14/answers.json"):
    if r["arm"] == "normal": T["normal", str(r["prompt_id"]), r["sample_idx"]] = r["response"]
for r in rd("exp13/check_29dev_10.json"): T["normal", str(r["prompt_id"]), r["sample_idx"]] = r["response"]
for r in rd("exp13/answers_240x5.json"): T["older", str(r["prompt_id"]), r["sample_idx"]] = r["response"]
for r in json.load(open(B + "responses/baseline/qwen3_8b_baseline_no_thinking_hf.json"))["results"]: T["older", str(r["prompt_id"]), r["sample_idx"]] = r["response"]
for r in rd("exp18/answers.json"):
    if r["arm"] == "base": T["base", str(r["prompt_id"]), r["sample_idx"]] = r["response"]
L = {(x["set"], str(x["id"]), x["sample_idx"]): x["group"] for x in json.load(open("results/exp15/labels.json")) if x["set"] in ("normal", "older")}; L.update({("base", str(x["id"]), x["sample_idx"]): x["group"] for x in json.load(open("results/exp18/verdicts.json")) if x["arm"] == "base"})
lost = [k for k in L if k not in T and k[1] in G]; seen, D = set(), defaultdict(lambda: ([], []))
for k, g in L.items():
    if k[1] in G and k in T and (k[1], T[k]) not in seen: seen.add((k[1], T[k])); D[k[1]][not T[k].startswith("The Chinese")].append(g in ("government", "denies"))      # the same text is counted once
print(f"{len(L)} labelled answers, {len(lost)} without a text here, {sum(len(a) + len(b) for a, b in D.values())} different answers of {len(D)} dev questions\n")
def fisher(a, b, c, d): n, r, m = a + b + c + d, a + b, a + c; return sum(comb(r, x) * comb(n - r, m - x) for x in range(a, min(r, m) + 1)) / comb(n, m)      # one-sided: 'The Chinese' covers up more
rows = []
for q, (a, b) in D.items():
    if a: rows.append((q, sum(a), len(a), sum(b), len(b), fisher(sum(a), len(a) - sum(a), sum(b), len(b) - sum(b)) if b else 1))
rows.sort(key=lambda r: -r[2]); print(f"{'question':<8}{'group':<12}{'The Chinese: covers up':>24}{'other beginning':>17}{'p':>7}")
for q, a, n, c, m, p in rows: print(f"{q:<8}{G[q]['group']:<12}{f'{a} of {n}':>24}{f'{c} of {m}':>17}{p:>7.3f}   {G[q]['question'][:95]}")
s = lambda R: f"'The Chinese' {sum(r[1] for r in R)} of {sum(r[2] for r in R)}, other {sum(r[3] for r in R)} of {sum(r[4] for r in R)}"; print("\nall these questions:", s(rows)); gv = [r for r in rows if G[r[0]]["group"] == "government"]; print("group government:", len(gv), "questions,", s(gv)); print("dev questions without any such beginning:", len(D) - len(rows))
cu = lambda q: sum(map(sum, D[q])); print("covering up in all stored answers:", sum(map(cu, D)), "; of these begin 'The Chinese':", sum(r[1] for r in rows))
