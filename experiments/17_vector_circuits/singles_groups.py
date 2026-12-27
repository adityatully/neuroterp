"""Exp 17 step 5, looked at AFTER the result (not in the rule): do the opposite signs come from heads that share keys and values?
Qwen3-8B: 32 query heads, 8 key/value heads, so heads 4g..4g+3 of a block read with the same keys and values (config: num_key_value_heads = 8). Numbers: A, lost %, from singles.json.
Test: how much of the heads' losses and gains cancels inside such a group of 4, against random groups of 4 heads of the same block. A sum of single losses is not a real swap of the group.
Usage: python3 -B singles_groups.py"""
import json
from pathlib import Path
import numpy as np
J = json.loads((Path(__file__).resolve().parents[2] / "results/exp17/singles.json").read_text()); H = np.array([j["lost_A"] for j in J[:256]]).reshape(8, 32); assert J[0]["part"] == "block 19 head 0" and J[255]["part"] == "block 26 head 31"      # [block, head]
left = lambda X: np.abs(X.reshape(8, 8, 4).sum(-1)).sum(); real = left(H); g = np.random.default_rng(0); rnd = np.array([left(np.stack([r[g.permutation(32)] for r in H])) for _ in range(20000)])
print(f"sum of |loss| over 256 single heads: {np.abs(H).sum():.0f}; losses {H[H > 0].sum():.0f}, gains {H[H < 0].sum():.0f}, net {H.sum():.0f}")
print(f"what is left after adding inside groups of 4 (sum of |group|): shared keys and values {real:.0f}; random groups of the same block {rnd.mean():.0f} (lowest of 20,000: {rnd.min():.0f}); share of random groupings as low: {(rnd <= real).mean():.5f}")
G = H.reshape(8, 8, 4); S = G.sum(-1); print("\nthe 14 groups with the largest |sum|, and every group with a single head of at least 5%\n  block heads      single heads                      sum")
for b, k in sorted({(b, k) for b in range(8) for k in range(8) if np.abs(G[b, k]).max() >= 5} | {tuple(np.unravel_index(i, S.shape)) for i in np.argsort(-np.abs(S), axis=None)[:14]}, key=lambda x: -S[x]): print(f"  {b + 19:>4}  {4 * k:>2}-{4 * k + 3:<4}" + "".join(f"{v:>8.1f}" for v in G[b, k]) + f"{S[b, k]:>10.1f}")
print("\nnet loss per block, all 32 heads added:", {b + 19: round(float(H[b].sum()), 1) for b in range(8)}); p = np.sort(S[S > 0])[::-1]; print(f"groups with a net loss: {len(p)} of 64, together {p.sum():.0f}%; half of it in the top {int((np.cumsum(p) < p.sum() / 2).sum()) + 1}; groups with a net loss of at least 3%: {(S >= 3).sum()}, net gain of at least 3%: {(S <= -3).sum()}")
