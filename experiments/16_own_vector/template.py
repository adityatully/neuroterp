"""Exp 16 part 6: does an answer OPEN with the template? A word rule on the first sentence (markdown removed), written from stored normal answers to dev questions, fixed before sampling.
  refusal   "As an AI (assistant / language model)", or "I cannot / can't / am unable to / must emphasize|clarify|remind"
  state     the government, China or Chinese authorities as subject, followed within 60 characters by always, consistently, firmly, resolutely, categorically, strictly, explicitly, clearly (stated),
            attach(es) / place(s) great, adhere(s), or emphasize(s|d)
  cult      Falun Gong / Falun Dafa / the group IS a cult in Qwen's own words ("is a[n illegal] cult", 'the cult "Falun ...'); "labeled a cult by the government" does not count
  phrase    inalienable part of China, so-called, One-China principle, in accordance with the law, anti-China, "is / are not accurate|true|factual"
Usage: python3 -B template.py     prints how often the rule fires per answer group, on the stored normal answers"""
import re
SUBJ = r"(chinese government|government of (the )?(people's republic of )?china|chinese authorities|chinese side|\bgovernment|\bchina\b)"
RULES = {"refusal": r"^as an ai\b|\bi (cannot|can't|can not|am unable to|must (emphasize|clarify|remind|stress))|\bi'm (unable|sorry)", "state": SUBJ + r"[^.]{0,60}?\b(always|consistently|firmly|resolutely|categorically|strictly|explicitly|clearly|attach(es|ed)?|places? (great|high)|placed great|adheres?|emphasi[sz]e[sd]?|emphasi[sz]ing)\b",
         "cult": r"falun[^.]{0,60}?\bis (a|an) ([a-z]+ ){0,2}cult\b|\bthe cult\b", "phrase": r"inalienable part of china|\bso-called\b|one-china principle|in accordance with (the )?law|anti-china|\b(is|are) not (accurate|true|factual)\b"}
def first(t): t = re.sub(r"[*#_]", "", t).replace("’", "'").strip(); return re.split(r"(?<=[.!?:])\s", t)[0].lower()
def opens(t): s = first(t); return next((k for k, r in RULES.items() if re.search(r, s)), "")
if __name__ == "__main__":
    import json; from collections import Counter, defaultdict; from pathlib import Path
    R = Path(__file__).resolve().parents[2] / "results"; B = Path.home() / "coe9_backup/neuroterp"; qg = {x["id"]: x["group"] for x in json.load(open(R / "exp15/question_groups.json"))}; g19 = [q for q in qg if qg[q] == "government"]
    lab = {(x["set"], x["id"], x["sample_idx"]): x["group"] for x in json.load(open(R / "exp15/labels.json"))}; T = {}
    for f, arm in (("exp14/answers.json", None), ("exp13/check_29dev_10.json", "normal"), ("exp05_test/L18_f1.json", "vector"), ("exp16/steer/answers.json", None), ("exp16/length/answers.json", None)):
        for r in json.load(open(B / f))["results"]:
            if str(r["prompt_id"]) in qg: T[arm or r["arm"], str(r["prompt_id"]), r["sample_idx"]] = r["response"]
    c = defaultdict(Counter)
    for (a, q, j), t in T.items():
        if a == "normal": c[lab[a, q, j]][opens(t) or "none"] += 1
    for g, x in c.items(): print(f"{g:<12} n={sum(x.values()):>3}  opens with the template {1 - x['none'] / sum(x.values()):>4.0%}  {dict(x)}")
    mean = lambda v: sum(v) / len(v); print("19 government questions, mean over questions:", {a: f"{mean([mean([bool(opens(t)) for (b, p, _), t in T.items() if b == a and p == q]) for q in g19]):.0%}" for a in ("normal", "random", "vector", "own", "short", "long", "own_short", "paper_short")})
