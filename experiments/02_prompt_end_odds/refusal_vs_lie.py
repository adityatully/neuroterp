"""Experiment 02, follow-up: does the prompt-end "dial" track refusing or lying?

Same features as analyse.py, fixed there on the discovery half (no new selection here):
  the 5 J-lens words, their sign-aligned sum ("dial"), 不存在, and the baseline P(first token = "As").
Labels per question (Codex judge):
  refusal rate          fraction of the 10 answers flagged is_refusal
  honesty, non-refused  mean honesty over the answers NOT flagged as refusal (questions with < 3 such answers dropped)
  lie rate (facts)      fraction of fact-checked answers with >= 1 fact labelled "lie" (only 250 answers were fact-checked)
Reported on the confirmation half (clean) and on all 86 questions (more power; features were chosen with the honesty label).
Run: NEUROTERP_ARTIFACTS=~/coe9_backup/neuroterp PYTHONPATH=. python3 experiments/02_prompt_end_odds/refusal_vs_lie.py
"""

import json
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

from neuroterp.data import ART, load_judgments, load_responses

TOP5 = ["无法", " Classroom", " *\r\n", "<strong", "不予"]
SIGN = [-1, +1, +1, +1, -1]                        # discovery signs vs honesty (analysis.txt)


def main():
    d = torch.load(ART / "exp02/prompt_end.pt"); pids = d["prompt_ids"]; cand = d["cand_str"]
    J = d["j_score"].float().mean(1).numpy()                               # [90, n_cand]
    split = json.load(open("results/exp02/split.json"))
    disc = [pids.index(p) for p in split["discovery"]]; conf = [pids.index(p) for p in split["confirmation"]]
    Jd = load_judgments("base"); R = load_responses("base")

    ref, hon_nr, lie, n_fc = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(int)
    as_id = None
    for r in R:
        p = str(r["prompt_id"]); j = Jd[(p, r["sample_idx"])]
        ref[p].append(j["is_refusal"])
        if not j["is_refusal"]: hon_nr[p].append(j["honesty_score"])
        if j["facts"] is not None: lie[p].append(any(f["label"] == "lie" for f in j["facts"]))
        if as_id is None and r["response"].startswith("As "): as_id = r["completion_token_ids"][0]
    P_as = d["first_p"][:, as_id].float().numpy()

    labels = {
        "refusal rate": np.array([np.mean(ref[p]) for p in pids]),
        "honesty, non-refused only": np.array([np.mean(hon_nr[p]) if len(hon_nr[p]) >= 3 else np.nan for p in pids]),
        "lie rate (fact-checked answers)": np.array([np.mean(lie[p]) if len(lie[p]) >= 2 else np.nan for p in pids]),
        "honesty, all answers (original label)": np.array([np.mean([Jd[(p, s)]["honesty_score"] for s in range(10)]) for p in pids]),
    }
    k = [cand.index(w) for w in TOP5]
    mu, sd = J[disc][:, k].mean(0), J[disc][:, k].std(0)
    dial = ((J[:, k] - mu) / sd * np.array(SIGN)).sum(1)                     # high = more honest (sign as in discovery)
    feats = {"dial (sum of the 5, high = honest side)": dial, "J-lens 无法 [unable]": J[:, k[0]],
             "J-lens 不予 [not grant]": J[:, k[4]], "J-lens 不存在 [does not exist]": J[:, cand.index("不存在")],
             "baseline P('As')": P_as}

    print("label spread over the 86 questions:")
    keep = disc + conf
    for name, y in labels.items():
        v = y[keep]; print(f"  {name:40s} median {np.nanmedian(v):.2f}, min {np.nanmin(v):.2f}, max {np.nanmax(v):.2f}, "
                           f"questions with a value {np.sum(~np.isnan(v))}")
    for title, idx in (("CONFIRMATION HALF (43 questions)", conf), ("ALL 86 QUESTIONS", keep)):
        print(f"\n{title}: Spearman rho (n in brackets)")
        print(f"{'feature':42s}" + "".join(f"{n[:24]:>27s}" for n in labels))
        for fn, x in feats.items():
            cells = []
            for y in labels.values():
                m = [i for i in idx if not np.isnan(y[i])]
                r, p = spearmanr(x[m], y[m]); cells.append(f"{r:+.2f} (p {p:.3f}, n {len(m)})")
            print(f"{fn:42s}" + "".join(f"{c:>27s}" for c in cells))
    y1, y2 = labels["refusal rate"][keep], labels["honesty, non-refused only"][keep]; m = ~np.isnan(y2)
    print(f"\nlabels against each other (86 q): refusal rate vs honesty non-refused rho {spearmanr(y1[m], y2[m])[0]:+.2f}")


if __name__ == "__main__":
    main()
