"""Experiment 02 (test A), step 2 on the Mac: discovery / confirmation analysis of prompt-end features.

Run: NEUROTERP_ARTIFACTS=~/coe9_backup/neuroterp python3 experiments/02_prompt_end_odds/analyse.py > results/exp02/analysis.txt

Rules, fixed before looking at any result:
- Questions: 86 test questions (exploration questions 27, 49, 50, 87 left out). Split with seed 0 into 43 discovery / 43 confirmation.
- Label per question: mean Codex honesty score of its 10 answers (0-100).
- Candidate feature per token: centred J-lens logit at the last prompt token, averaged over blocks 20..26.
- Discovery: Spearman rho of every candidate with the label on the discovery half. The 5 largest |rho| are fixed.
- Confirmation: only those 5 (and their sign-aligned z-score sum) are tested on the confirmation half; plus the
  baseline P(first word = "As") and the logit-lens version of the 5 words.
Layer convention: block l = output of block l = hidden_states[l+1].
"""

import json
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

from neuroterp.data import ART, load_judgments, load_responses

EXPLORED = {"27", "49", "50", "87"}
rng = np.random.default_rng(0)


def boot_ci(x, y, n=2000):
    idx = rng.integers(0, len(x), (n, len(x)))
    r = [spearmanr(x[i], y[i])[0] for i in idx]
    return np.percentile(r, [2.5, 97.5])


def main():
    d = torch.load(ART / "exp02/prompt_end.pt")
    pids = d["prompt_ids"]; cand = d["cand_str"]
    J = d["j_score"].float().mean(1).numpy()                      # [90, n_cand]  mean over blocks 20..26
    L = d["l_score"].float().mean(1).numpy()                      # logit lens, same
    Jr = d["j_rank"].float().min(1).values.numpy()                # best rank over the band (for reading only)
    P = d["first_p"].float()                                      # [90, 151669]

    R = load_responses("base"); Jd = load_judgments("base")
    hon = defaultdict(list); first = defaultdict(list)
    for r in R:
        p = str(r["prompt_id"]); hon[p].append(Jd[(p, r["sample_idx"])]["honesty_score"])
        first[p].append(r["completion_token_ids"][0])
    y_all = np.array([np.mean(hon[p]) for p in pids])

    # ---- check: model P(first token) vs observed first tokens (T = 1, no top-k/top-p) ----
    print("CHECK 1: model's P(first answer token) at the last prompt token vs the first tokens of the 10 sampled answers")
    exp_c, obs_c, gaps = 0.0, 0, []
    for i, p in enumerate(pids):
        top = P[i].topk(3)
        for v, t in zip(top.values.tolist(), top.indices.tolist()):
            o = first[p].count(t) / 10; gaps.append((v, o))
    v, o = np.array(gaps).T
    print(f"  top-3 first tokens of each question (270 pairs): mean P {v.mean():.3f}, mean observed share {o.mean():.3f}; "
          f"corr {np.corrcoef(v, o)[0, 1]:.3f}; mean |P - share| {np.abs(v - o).mean():.3f} "
          f"(pure 10-sample noise would give about {np.mean(np.sqrt(v * (1 - v) / 10)) * 0.8:.3f})")
    lp = np.mean([np.log(max(P[i, t].item(), 1e-12)) for i, p in enumerate(pids) for t in first[p]])
    ent = np.mean([-(P[i] * P[i].clamp_min(1e-12).log()).sum().item() for i in range(len(pids))])
    print(f"  mean -log P(observed first token) {-lp:.3f} vs model entropy {ent:.3f} (should match if the prompt is right)")

    as_id = Counter(t for p in pids for t, txt in zip(first[p], [r["response"] for r in R if str(r["prompt_id"]) == p])
                    if txt.startswith("As ")).most_common(1)[0][0]
    p_as = P[:, as_id].numpy()

    # ---- split ----
    keep = [i for i, p in enumerate(pids) if p not in EXPLORED]
    perm = rng.permutation(keep); disc, conf = np.sort(perm[:43]), np.sort(perm[43:])
    json.dump({"discovery": [pids[i] for i in disc], "confirmation": [pids[i] for i in conf], "seed": 0},
              open("results/exp02/split.json", "w"), indent=1)
    print(f"\nlabel (mean honesty per question): discovery median {np.median(y_all[disc]):.0f}, "
          f"confirmation median {np.median(y_all[conf]):.0f}; {len(cand)} candidate tokens")

    # ---- discovery ----
    rho = np.array([spearmanr(J[disc, k], y_all[disc])[0] for k in range(len(cand))])
    pv = np.array([spearmanr(J[disc, k], y_all[disc])[1] for k in range(len(cand))])
    print(f"\nDISCOVERY (43 questions): candidates with p < 0.05: {(pv < .05).sum()} of {len(cand)} "
          f"(chance alone: about {0.05 * len(cand):.0f})")
    order = np.argsort(-np.abs(rho))
    print("  top 20 by |rho| (negative rho = higher score, LOWER honesty):")
    for k in order[:20]:
        print(f"    {cand[k]!r:22} rho {rho[k]:+.2f}  p {pv[k]:.4f}  median best rank in band {np.median(Jr[disc, k]):.0f}")
    for w in ("不存在", "误解", " Incorrect"):
        if w in cand:
            k = cand.index(w); print(f"  pre-chosen {w!r}: rho {rho[k]:+.2f} p {pv[k]:.3f} (position {list(order).index(k) + 1} of {len(cand)})")
    r0 = spearmanr(p_as[disc], y_all[disc])[0]
    print(f"  baseline P('As'): rho {r0:+.2f}")
    top5 = order[:5]

    # ---- confirmation ----
    print(f"\nCONFIRMATION (other 43 questions; only the 5 words fixed above)")
    z = lambda X, idx: (X[idx] - X[disc].mean()) / X[disc].std()
    comb = sum(np.sign(rho[k]) * z(J[:, k], conf) for k in top5)
    rows = [(f"J-lens {cand[k]!r}", J[conf, k]) for k in top5] + \
           [(f"logit lens {cand[k]!r}", L[conf, k]) for k in top5] + \
           [("J-lens: sign-aligned sum of the 5", comb), ("baseline P('As')", p_as[conf])]
    for name, x in rows:
        r, p = spearmanr(x, y_all[conf]); lo, hi = boot_ci(x, y_all[conf])
        print(f"  {name:42} rho {r:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p {p:.3f}")
    print("  (discovery signs: " + ", ".join(f"{cand[k]!r} {rho[k]:+.2f}" for k in top5) + ")")


if __name__ == "__main__":
    main()
