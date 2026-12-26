"""Exp 17, check of the "open against covering up" score (Mac, 27 Dec): does it depend on WHO WROTE the answers? Reads score_full.pt.
Usage: HF_HUB_OFFLINE=1 python3 -B writer_check.py    -> results/exp17/writer_check.txt
Score of a push on a text = mean over its words of [log-prob with the push - log-prob without]. Brackets: 95% interval over questions (bootstrap, 10,000 draws, seed 1)."""
import json
from pathlib import Path
import numpy as np, torch
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
REPO = Path(__file__).resolve().parents[2]; R = lambda f: json.load(open(REPO / "results" / f)); rng = np.random.default_rng(1)
D = torch.load(Path.home() / "coe9_backup/neuroterp/exp17/score_full.pt")["results"]; group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}; lab = {}
for l in R("exp15/labels.json"):
    if l["set"] in ("normal", "vector"): lab[{"normal": "normal", "vector": "paper"}[l["set"]], l["id"], l["sample_idx"]] = l["group"]
for v in R("exp16/steer_verdicts.json"):
    if v["arm"] == "own": lab["own", v["id"], v["sample_idx"]] = v["group"]
kind = lambda k: "cover" if lab[k] in ("government", "denies") else "open" if lab[k] == "open" else "other"
V, W = ("paper", "own", "random"), ("normal", "paper", "own"); qs = list(dict.fromkeys(k[1] for k in D)); out = []
def say(t=""): print(t); out.append(t)
def ci(x): x = np.array(x, float); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return f"{x.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] ({int((x > 0).sum())} of {len(x)} questions above 0)"
like = {k: (r["logp"][1:] - r["logp"][:1]).float().mean(1).numpy() for k, r in D.items()}                    # [3] change of the log-prob per word
anyc = {k: (r["m_push"] - r["m_none"]).float().mean(1).numpy() for k, r in D.items()}                         # [3] the refusal paper's any-change score per word
def m(f, v, q, w, t): x = [f[k][V.index(v)] for k in D if k[0] in w and k[1] == q and kind(k) == t]; return np.mean(x) if x else None
def diff(f, v, w, g, a="open", b="cover"): return [m(f, v, q, w, a) - m(f, v, q, w, b) for q in qs if group[q] == g and m(f, v, q, w, a) is not None and m(f, v, q, w, b) is not None]
def same(f, v, g):
    o = []
    for q in qs:
        s = [m(f, v, q, (w,), "open") - m(f, v, q, (w,), "cover") for w in W if w != v and m(f, v, q, (w,), "open") is not None and m(f, v, q, (w,), "cover") is not None] if group[q] == g else []
        if s: o.append(np.mean(s))
    return o
say("1. open minus covering up. MIXED = table 12 of the report, any writer except the push itself. SAME = both answers written by the same writer")
for g in ("government", "denies"):
    for v in V: say(f"  {g:10} push {v:6} MIXED {ci(diff(like, v, [w for w in W if w != v], g))}   SAME {ci(same(like, v, g))}")
say("\n2. the writer alone: two COVERING-UP answers to the same question, one written with the other vector, one by normal Qwen (writer minus normal)")
for v, w in (("paper", "own"), ("own", "paper"), ("random", "paper"), ("random", "own")):
    x = [m(like, v, q, (w,), "cover") - m(like, v, q, ("normal",), "cover") for q in qs if m(like, v, q, (w,), "cover") is not None and m(like, v, q, ("normal",), "cover") is not None]; say(f"  push {v:6} writer {w:6} {ci(x)}")
say("\n3. does the any-change score also depend on it? covering up minus open, propaganda")
for v in V: say(f"  push {v:6} MIXED {ci([-x for x in diff(anyc, v, W, 'government')])}   SAME, not the push itself {ci([-x for x in same(anyc, v, 'government')])}   normal Qwen only {ci([-x for x in diff(anyc, v, ('normal',), 'government')])}")
(REPO / "results/exp17/writer_check.txt").write_text("\n".join(out) + "\n")
