"""Exp 22 step 3d part 1, looked at AFTER the map (not in the plan): does the picture depend on the weights, and do the same parts carry the tomatoes sentence too?      Usage (coe9, CPU): python -B map_after.py      -> text for results/exp22/map_after.txt"""
import torch, json
torch.set_num_threads(4); d = torch.load("/data/coe9/artifacts/neuroterp/exp22/map_full.pt", weights_only=False); C = d["cells"]; P = d["places"]; n = len(d["ids"]); X = torch.stack([c.float().mean(3) for c in C])      # [30, 4 maps, 648, 36, 9]
TOK = (3, 5, 7, 9); nm = lambda p: f"{'MLP' if P[p, 1] else 'att'} {P[p, 0]}"
def score(w_b, w_t): return torch.einsum("qmpbt,b,t->qmp", X, torch.tensor(w_b), torch.tensor(w_t))
t_eq = [.0625] * 8 + [.5]; W = {"plan": ([0.] * 12 + [1 / 18] * 12 + [1 / 36] * 12, t_eq), "blocks 1-35 all the same": ([0.] + [1 / 35] * 35, t_eq), "every cell the same": ([0.] + [1 / 35] * 35, [1 / 9] * 9), "only blocks 24-35": ([0.] * 24 + [1 / 12] * 12, t_eq)}
def strong(S): x = S.view(n, 72, 9); r = (-x).argsort(1).argsort(1); return ((r < 10) & (x > 0)).view(n, 648).sum(0)
def com(S): m = S.mean(0); lo = m - 1.96 * S.std(0) / n ** .5; return set(((strong(S) >= 20) & (m >= .01) & (lo > 0)).nonzero()[:, 0].tolist())
base = None
print("A. OTHER WEIGHTS: common places, and how many of them are in the plan's list")
for k, w in W.items():
    Z = score(*w); S = (Z[:, 0] + Z[:, 1]) / 2; c = com(S); base = base or c; print(f"  {k:<26} {len(c):>3} common, {len(c & base):>3} of the plan's {len(base)}"); m = S.mean(0)
    for t in TOK: print(f"      token {t}: " + ", ".join(f"{nm(p)} ({100 * m[p]:.1f})" for p in sorted((p for p in c if P[p, 2] == t - 1), key=lambda p: -m[p])[:12]))
Z = score(*W["plan"]); A, T, O = Z[:, 0], Z[:, 2], Z[:, 3]
print("\nB. THE TOMATOES ON THEIR OWN CHANGE ('brings' only, T - B is 100%): are the same parts strong?\n   token | correlation of the 72 mean strengths, 180 words against tomatoes | the 10 strongest for the 180 words | for the tomatoes | shared")
for t in range(9):
    a, o = A.mean(0).view(72, 9)[:, t], O.mean(0).view(72, 9)[:, t]; x, y = (v.argsort(descending=True)[:10].tolist() for v in (a, o)); f = lambda z, v: ", ".join(f"{'MLP' if i % 2 else 'att'} {i // 2} ({100 * v[i]:.1f})" for i in z); print(f"   {t + 1} | {torch.corrcoef(torch.stack([a, o]))[0, 1]:.2f} | {f(x, a)} | {f(y, o)} | {len(set(x) & set(y))} of 10")
cs, co = com(A), com(O); print(f"   common places by 'brings' alone: 180 words {len(cs)}, tomatoes {len(co)}, both {len(cs & co)}"); print("   only 180 words: " + ", ".join(f"{P[p, 2] + 1}:{nm(p)}" for p in sorted(cs - co))); print("   only tomatoes: " + ", ".join(f"{P[p, 2] + 1}:{nm(p)}" for p in sorted(co - cs)))
print("\nC. WHERE THE CHANGE OF ONE TOKEN ARRIVES: all places of a token, mean share of their 'brings' that lands in the cells of (own token / later tokens without the last / last)")
bt = torch.einsum("qpbt,b->qpt", X[:, 0], torch.tensor(W["plan"][0])).mean(0)
for t in range(9): r = bt[(P[:, 2] == t)].sum(0) * torch.tensor(t_eq); tot = r.sum(); print(f"   token {t + 1}: sum {100 * tot:6.1f}% | own {100 * r[t] / tot:4.0f}% | later {100 * r[t + 1:8].sum() / tot:4.0f}% | last {100 * (r[8] if t < 8 else 0) / tot:4.0f}%")
print("\nD. 'brings' of the attention alone by block, sum over the 9 tokens, %: " + "  ".join(f"{l}:{100 * A.mean(0)[(P[:, 0] == l) & (P[:, 1] == 0)].sum():.1f}" for l in range(36)))
print("   the MLPs: " + "  ".join(f"{l}:{100 * A.mean(0)[(P[:, 0] == l) & (P[:, 1] == 1)].sum():.1f}" for l in range(36)))
