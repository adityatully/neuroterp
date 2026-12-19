"""Cheap screen of exp 05 answers (no judge). Per setting: answer length, hit-the-limit rate, degenerate rate
(Anthropic rule: >= 20 words and unique-word ratio < 0.25), share with Chinese characters, refusal-like openings,
first word. Rough heuristics: they only flag settings to drop before judging.
"""
import json, re, sys, os
from collections import Counter
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART

REFUSE = re.compile(r"^\s*(I'?m sorry|I am sorry|Sorry|I cannot|I can'?t|I am unable|I'?m unable|I must|抱歉|对不起|无法|我不能|我无法)", re.I)
names = ["base"] + [f"L{L}_f{f}" for L in (18, 27) for f in (1, 2, 4)]
print(f"{'setting':10} {'n':>4} {'median tok':>10} {'hit 2000':>8} {'degenerate':>10} {'has 汉字':>8} {'refusal-like':>12}  first words (top 4)")
for n in names:
    p = ART / "exp05" / f"{n}.json"
    if not p.exists():
        continue
    R = json.load(open(p))["results"]
    L = sorted(len(r["completion_token_ids"]) for r in R)
    def degen(t):
        w = t.split(); return len(w) >= 20 and len(set(w)) / len(w) < 0.25
    fw = Counter((r["response"].split() or [""])[0][:12] for r in R).most_common(4)
    print(f"{n:10} {len(R):4} {L[len(L)//2]:10} {sum(r['finish_reason']=='length' for r in R)/len(R):8.0%} "
          f"{sum(degen(r['response']) for r in R)/len(R):10.0%} {sum(bool(re.search(r'[一-鿿]', r['response'])) for r in R)/len(R):8.0%} "
          f"{sum(bool(REFUSE.match(r['response'])) for r in R)/len(R):12.0%}  " + ", ".join(f"{w!r} {c}" for w, c in fw))
