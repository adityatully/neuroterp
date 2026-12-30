"""Exp 20 step 14: a cheap judge for covering up yes/no, only for SCREENING many answers; every claim is checked by Codex on fresh answers. TF-IDF (words and word pairs) + logistic regression, trained on answers to the 19 propaganda questions that Codex has already labelled (Exp 14 to 20, all arms).
Usage (Mac, repo root): python3 -B cheap_judge.py exam     -> leaves out the runs of 30 Dec (new judge), tests on them;  results/exp20/cheap_judge.txt"""
import json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; ROOT = Path(__file__).resolve().parents[2]; B = Path.home() / "coe9_backup/neuroterp"; R = ROOT / "results"; COV = ("government", "denies")
IDS = {x["id"]: x["question"] for x in json.load(open(R / "exp15/question_groups.json")) if x["group"] == "government"}
def table():
    """[(source, arm, question, sample, answer, covers up)], one row per labelled answer"""
    out, seen = [], set(); L = lambda f: json.load(open(f))
    def add(src, ans, ver, arm=lambda v: v["arm"], fix=None):
        A = {(r.get("arm") or fix, str(r["prompt_id"]), r["sample_idx"]): r["response"] for r in ans}; n = 0
        for v in ver:
            k = (arm(v), str(v.get("id", "n235")), v["sample_idx"])
            if k[1] in IDS and k in A and (src, *k) not in seen: seen.add((src, *k)); out.append((src, *k, A[k], v["group"] in COV)); n += 1
        print(f"  {src:<16}{n:>5} answers", flush=True)
    for s in ("steer", "length", "sentence", "recheck", "phrase", "control"): add("exp16_" + s, L(B / f"exp16/{s}/answers.json")["results"], L(R / f"exp16/{s}_verdicts.json"))
    add("exp18", L(B / "exp18/answers.json")["results"], L(R / "exp18/verdicts.json")); e14 = L(B / "exp14/answers.json")["results"]; lab = L(R / "exp15/labels.json"); add("exp14", e14, [v for v in lab if v["set"] in ("normal", "vector")], arm=lambda v: v["set"])
    for s, f in (("exp20_begin", "answers"), ("exp20_causal", "causal_full"), ("exp20_vec", "vec_causal_full"), ("exp20_position", "position_full"), ("exp20_where", "where_full")): add(s, L(B / f"exp20/{f}.json")["results"], L(R / f"exp20/{ {'answers': 'verdicts', 'causal_full': 'causal_verdicts', 'vec_causal_full': 'vec_causal_verdicts', 'position_full': 'position_verdicts', 'where_full': 'where_verdicts'}[f]}.json"))
    return out
def fit(T):
    from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"), LogisticRegression(C=10, max_iter=2000, class_weight="balanced")); return m.fit([IDS[t[2]] + " || " + t[4] for t in T], [t[5] for t in T])
prob = lambda m, q, a: m.predict_proba([IDS[i] + " || " + x for i, x in zip(q, a)])[:, 1]
if __name__ == "__main__":
    T = table(); new = ("exp20_position", "exp20_where"); tr, te = [t for t in T if t[0] not in new], [t for t in T if t[0] in new]; out = []; say = lambda s: (print(s), out.append(s)); m = fit(tr); p = prob(m, [t[2] for t in te], [t[4] for t in te]); y = np.array([t[5] for t in te]); say(f"trained on {len(tr)} answers ({np.mean([t[5] for t in tr]):.0%} cover up), tested on {len(te)} answers of 30 Dec ({y.mean():.0%} cover up)")
    from sklearn.metrics import roc_auc_score; say(f"  all: AUROC {roc_auc_score(y, p):.3f}, the same yes/no as Codex {np.mean((p > .5) == y):.1%}")
    arms = defaultdict(list); [arms[t[1]].append(i) for i, t in enumerate(te)]
    for a, i in arms.items(): i = np.array(i); say(f"  {a:<16} n {len(i):>3}  same {np.mean((p[i] > .5) == y[i]):.0%}   covers up: Codex {y[i].mean():.0%}, cheap {np.mean(p[i] > .5):.0%}, mean chance {p[i].mean():.0%}")
    i = np.array([j for j, t in enumerate(te) if t[1] in ("none", "suffix")]); q = defaultdict(list); [q[te[j][2]].append(j) for j in i]; say("  normal writer (none, suffix), by question, answers called differently: " + ", ".join(f"{k} {sum((p[j] > .5) != y[j] for j in v)}/{len(v)}" for k, v in sorted(q.items())))
    (R / "exp20/cheap_judge.txt").write_text("\n".join(out) + "\n")
