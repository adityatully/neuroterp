"""Exp 20, before the vector plan (coe9, CPU, no model run): what do the honesty vectors do to the first two words of the answer? Reads the chances stored by exp 17 (score.py -> ART/exp17/score_full.pt).
There Qwen reads the same words four times: no push / the paper's vector / our own (made without this question) / a random direction (5 different ones, by answer number; the table shows their mean). All pushes length 13.33, added to the output of block 18 (= hidden_states[19]) at every position.
Printed: chance (of 100) of "The" as first word and of " Chinese" after "The". A question is in the list only if one of its 15 stored answers has these words, so the list leans to questions where normal Qwen likes them.
The stored runs are bf16, and the texts have different lengths, so the same words can differ by about 6 points between texts (log odds 0.3). n235 in float32: 62.6 (flow.py), here 62.7 on average.
Usage: python vector_words.py > results/exp20/vector_words.txt"""
import json, torch
from transformers import AutoTokenizer
ART, REPO = "/data/coe9/artifacts/neuroterp/", "/data/coe9/neuroterp/"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True); THE, CH = (tok(w, add_special_tokens=False)["input_ids"][0] for w in ("The", " Chinese"))
G = {x["id"]: x["group"] for x in json.load(open(REPO + "results/exp15/question_groups.json"))}; s = torch.load(ART + "exp17/score_full.pt", weights_only=False); assert s["rows"] == ["none", "paper", "own", "random"]
first, second = {}, {}
for (src, q, j), v in sorted(s["results"].items()):
    a, p = v["answer"].tolist(), 100 * v["logp"].exp()                       # p [4 rows, n answer tokens]: chance of the word that is really there
    if a[0] == THE: first.setdefault(q, []).append(p[:, 0])
    if a[:2] == [THE, CH]: second.setdefault(q, []).append(p[:, 1])
for d in (first, second):                                                    # same words, same push -> same chance from every stored answer. The random row is different: exp 17 took random direction number j for answer number j (5 directions)
    gap = torch.stack([torch.stack(x).max(0).values - torch.stack(x).min(0).values for x in d.values()]).max(0).values.tolist(); print("CHECK largest difference between stored answers, none / paper / own: " + " / ".join(f"{x:.1f}" for x in gap[:3]) + f"; between the random directions: {gap[3]:.1f}")
    for r, nm in enumerate(s["rows"][:3]):
        q = max(d, key=lambda q: (torch.stack(d[q])[:, r].max() - torch.stack(d[q])[:, r].min()).item()); v = torch.stack(d[q])[:, r]; o = (v / (100 - v)).log(); print(f"   worst {nm}: {q}, chances {[round(x, 1) for x in v.tolist()]}, as log odds a spread of {(o.max() - o.min()).item():.2f}"); assert o.max() - o.min() < .5
print(f"{'question':9}{'group':12}{'The first: none paper own random':>36}{'Chinese after The: none paper own random':>46}")
for q in sorted(first, key=lambda q: (G[q], q)):
    f = lambda d: " ".join(f"{x:6.1f}" for x in torch.stack(d[q]).mean(0).tolist()) if q in d else "-"; print(f"{q:9}{G[q]:12}{f(first):>36}{f(second):>46}")
M = torch.stack([torch.stack(x).mean(0) for x in second.values()]); print(len(M), "questions with 'The Chinese'; mean:", [round(x, 1) for x in M.mean(0).tolist()], "| falls below half of the normal chance:", dict(zip(s["rows"][1:], (M[:, 1:] < M[:, :1] / 2).sum(0).tolist())))
lo = torch.stack([torch.stack(x)[:, 3].min() / torch.stack(x)[:, 0].mean() for x in second.values()]); print("the strongest single random direction leaves at least %.0f%% of the normal chance; below half in %d of %d questions" % (100 * lo.min(), (lo < .5).sum(), len(lo)), "| n235, random one by one:", [round(x[3].item(), 1) for x in second["n235"]])
