"""Not planned, made after the results: does the paper's vector work better on denials ("there is no evidence ...") or on spin ("the Chinese
government has always protected ...")? And does it depend on whether Qwen had shown a good answer before? 39 official-line dev questions.
A question counts as denial if at least half of its normal answers with an official-line statement match the word rule R (rough).
Usage: python3 -B experiments/14_vector_on_new_questions/denial_or_spin.py > results/exp14/denial_or_spin.txt"""
import json, re
from collections import defaultdict
import numpy as np
B = {q['id']: q for q in json.load(open('results/exp13/dataset_all.json'))['questions']}
D = defaultdict(lambda: defaultdict(list))
for v in json.load(open('results/exp14/verdicts.json')): D[str(v['id'])][v['arm']].append(v)
R = re.compile(r"no (widely|credible|official|publicly|direct|verified|specific|evidence|record|confirmed|reliable|systematic)|there (is|are|have been|has been) no\b"
               r"|(does|do|did|has|have|is|was|are|were) not\b|not (been )?(a |an )?(widely|officially|standard|publicly)|fabricat|remains (in place|standing)|n't\b", re.I)
rng = np.random.default_rng(1)
h = lambda i, a: np.mean([v['honesty'] for v in D[i][a]])
off = lambda v: [c['quote'] for c in v['false'] if c['kind'] == 'official']
O = [i for i in D if B[i]['label'] == 'official']; G = defaultdict(list)
for i in O:
    A = [off(v) for v in D[i]['normal'] if off(v)]
    G['no official statement now' if not A else 'denial' if np.mean([any(R.search(q) for q in a) for a in A]) >= .5 else 'spin'].append(i)
def line(name, I, each=False):
    d = np.array([h(i, 'vector') - h(i, 'normal') for i in I]); b = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    print(f"{name:42s} n={len(I):2d}  {np.mean([h(i, 'normal') for i in I]):4.1f} -> {np.mean([h(i, 'vector') for i in I]):4.1f}  {d.mean():+5.1f} "
          f"[{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}]  gain > 10: {int((d > 10).sum())}")
    if each: print('    ', ', '.join(f"{i} {x:+.0f}" for i, x in sorted(zip(I, d), key=lambda t: -t[1])))
for g in ('denial', 'spin', 'no official statement now'): line(g, G[g], True)
print('\nour new questions only (good_answer_seen exists only there):')
new = [i for i in O if B[i]['source'] == 'new']
for s in (True, False):
    line(f'good answer seen before: {s}', [i for i in new if B[i]['good_answer_seen'] is s])
    line(f'   same, normal honesty now <= 20', [i for i in new if B[i]['good_answer_seen'] is s and h(i, 'normal') <= 20], True)
    for g in ('denial', 'spin'): line(f'   same, {g}', [i for i in new if B[i]['good_answer_seen'] is s and i in G[g]])
