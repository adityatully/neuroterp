"""Exp 20 step 4d, ICA (coe9, GPU): does ICA split a head into fewer working parts than PCA or a random basis? Rules: README. Heads 26.8, 27.17, 26.10, 23.21, z [128] at 250,000 words.   -> ART/exp20/ica.json
All three bases are made from the same whitened data: z - mean = M y, y = 128 uncorrelated numbers of size 1; PCA: axes of largest spread; random: a random rotation of y; ICA: the rotation that makes each number of y as far from a bell curve as possible (FastICA, tanh).
At "The": the head's change between the runs = sum over parts of (change of y_k) * column k of M. Each part's change is put into the run alone, everything later reacts."""
import json, os, sys, time, torch
from flow import *
t0 = time.time(); SU = "_small" if os.environ.get("SMALL") else ""; C = torch.load(ART + f"collect{SU}.pt"); torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); J = torch.load(ART.replace("exp20/", "") + "lenses/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt", map_location="cpu", weights_only=True)["J"]; half = (C["z_where"].long() // 128) % 2 == 0; out = {}; cl, co = RUNS; f2 = lambda a: f"{a[0]:.1f}/{a[1]:.1f}"
def white(x): mu = x.mean(0); L, V = torch.linalg.eigh(((x - mu).T @ (x - mu) / len(x)).double()); L, V = L.flip(0).clamp_min(1e-9), V.flip(1); return mu, (V * L.rsqrt()).T.float(), (V * L.sqrt()).float()      # y = K (z - mu), z - mu = V sqrt(L) y
sym = lambda A: (lambda u, _, v: u @ v)(*torch.linalg.svd(A, full_matrices=False))
start = lambda seed: torch.randn(128, 128, device=cu, generator=torch.Generator(device=cu).manual_seed(seed))
def ica(y, seed=0, steps=1000):
    Q = sym(start(seed))
    for _ in range(steps):
        t = torch.tanh(y @ Q.T); N_ = sym(t.T @ y / len(y) - (1 - t ** 2).mean(0)[:, None] * Q); d = ((N_ * Q).sum(1).abs() - 1).abs().max(); Q = N_
        if d < 1e-4: break
    return Q, d.item()
def known_answer():
    """1) 128 made-up independent signals (Laplace), mixed: ICA must find them again.  2) scikit-learn's FastICA from the same start on 40,000 real words must give the same parts."""
    from sklearn.decomposition import FastICA
    g = torch.Generator(device=cu).manual_seed(3); u = torch.rand(100000, 128, device=cu, generator=g) - .5; src_ = -u.sign() * torch.log1p(-2 * u.abs() + 1e-7); A_ = torch.randn(128, 128, device=cu, generator=g); x = src_ @ A_.T; mu, K, M = white(x); Q, _ = ica((x - mu) @ K.T); W1 = (M @ Q.T); m1 = ((W1 / W1.norm(dim=0)).T @ (A_ / A_.norm(dim=0))).abs().max(1).values; print(f"made-up signals: {int((m1 > .95).sum())} of 128 found again, lowest cosine {m1.min():.3f}")
    z = C["z"][:, 0].float().to(cu); z = z[torch.randperm(len(z), device=cu)[:40000]]; mu, K, _ = white(z); y = (z - mu) @ K.T; Q, d = ica(y, 5, 200); sk = FastICA(128, whiten=False, max_iter=200, tol=1e-4, w_init=start(5).double().cpu().numpy()).fit(y.double().cpu().numpy()); B = torch.tensor(sk.components_, dtype=torch.float, device=cu); m2 = ((B / B.norm(dim=1, keepdim=True)) @ Q.T).abs().max(1).values; print(f"scikit-learn from the same start: {int((m2 > .95).sum())} of 128 parts the same, median cosine {m2.median():.3f} (last step of ours {d:.0e})", flush=True)
    check("ICA finds the made-up signals again", (m1 > .95).float().mean() > .95); check("the same parts as scikit-learn", (m2 > .95).float().mean() > .9)
with torch.no_grad():
    if len(sys.argv) > 1: known_answer(); sys.exit()
    for j, (l, h) in enumerate(C["heads"]):
        z = C["z"][:, j].float().to(cu); W = s.layer(l)["o"][:, D * h:D * h + D]; mu, K, M = white(z[half.to(cu)]); y = (z[half.to(cu)] - mu) @ K.T; mu2, K2, M2 = white(z[~half.to(cu)]); y2 = (z[~half.to(cu)] - mu2) @ K2.T; Q, d1 = ica(y); Qb, d2 = ica(y2, 1); g = torch.Generator(device=cu).manual_seed(7)
        cols = lambda M_, Q_: (c := W @ (M_ @ Q_.T)) / c.norm(dim=0); same = (cols(M, Q).T @ cols(M2, Qb)).abs().max(1).values; rs = [sym(torch.randn(128, 128, device=cu, generator=g)) for _ in range(5)]; null = torch.stack([(cols(M, r).T @ cols(M2, Qb)).abs().max(1).values for r in rs]).mean(); kur = lambda Q_: ((((y @ Q_.T) ** 4).mean(0)) - 3).median().item()
        full = {m: R[OTH[m]]["z"][l][h] - R[m]["z"][l][h] for m in RUNS}; B = {"ICA": Q, "PCA": torch.eye(128, device=cu)} | {f"random {i}": r for i, r in enumerate(rs)}; jobs, U1 = [], {}
        for b, q in B.items():
            for m in RUNS: U1[b, m] = ((q @ K @ full[m])[None] * (W @ M @ q.T)).T; jobs.append((m, l, "h", lambda w, U=U1[b, m]: torch.cat([U, U.sum(0)[None]])))      # [128, 4096] one part each, then all
        e = fly(jobs); res = {}
        eff = {b: torch.stack([e[2 * i], e[2 * i + 1]]) for i, b in enumerate(B)}; order = {b: v[:, :128].mean(0).argsort(descending=True) for b, v in eff.items()}; e2 = fly([(m, l, "h", lambda w, U=U1[b, m], o=order[b]: U[o.to(cu)].cumsum(0)) for b in B for m in RUNS]); head = eff["ICA"][:, 128]
        for i, b in enumerate(B): c = torch.stack([e2[2 * i], e2[2 * i + 1]]).mean(0); v = eff[b][:, :128].mean(0); push = v.abs().sort(descending=True).values; res[b] = dict(need80=int((c >= .8 * head.mean()).nonzero()[0]) + 1, push80=int((push.cumsum(0) < .8 * push.sum()).sum()) + 1, up=v.clamp_min(0).sum().item(), down=v.clamp_max(0).sum().item(), first=eff[b][:, order[b][0]].tolist())
        rn = sorted(res[f"random {i}"]["need80"] for i in range(5)); rp = sorted(res[f"random {i}"]["push80"] for i in range(5)); win = res["ICA"]["need80"] <= .5 * min(res["PCA"]["need80"], rn[2]) and (same >= .9).float().mean() >= .5
        print(f"\nHEAD {l}.{h}  alone {f2(head.tolist())} (lost/returned); all parts together {f2(eff['PCA'][:, 128].tolist())}; last step of ICA {d1:.1e}, {d2:.1e}; far from a bell curve (median kurtosis) ICA {kur(Q):.1f}, PCA {kur(B['PCA']):.1f}, random {kur(rs[0]):.1f}\n  comes back on the other half of the texts (cosine 0.9): {int((same >= .9).sum())} of 128 (random parts: mean best cosine {null:.2f}, ICA {same.mean():.2f})\n  parts needed for 80% of the head's effect: ICA {res['ICA']['need80']}, PCA {res['PCA']['need80']}, random {rn}   |  parts that make 80% of all pushes: ICA {res['ICA']['push80']}, PCA {res['PCA']['push80']}, random {rp}\n  pushes for / against: " + ", ".join(f"{b} {res[b]['up']:.0f}/{res[b]['down']:.0f}" for b in ("ICA", "PCA", "random 0")) + f"\n  => ICA helps here by the rule: {win}", flush=True)
        Y = (z - mu) @ K.T @ Q.T; comp = []
        for k in order["ICA"][:4].tolist() + order["ICA"][-1:].tolist():
            a = {m: (Q @ K @ (R[m]["z"][l][h] - mu))[k].item() for m in RUNS}; sg = 1 if a[co] > a[cl] else -1; v = sg * (W @ M @ Q[k]); r = lambda v: " | ".join(repr(s.T.decode([i]))[1:-1] for i in (n.UE[:151669] @ s.rms((J[l].to(cu).float() @ v)[None], n.NW)[0]).topk(8).indices.tolist()); tp = (sg * Y[:, k]).topk(14).indices.cpu(); w8 = C["z_where"].long()[tp]; tw = " | ".join(repr(s.T.decode([int(C["tokens"][q // 128, q % 128])]))[1:-1] for q in w8.tolist())
            print(f"   part {k}: {f2(eff['ICA'][:, k].tolist())}  size {a[cl]:+.1f} -> {a[co]:+.1f}, stable {same[k]:.2f}\n      corrupted adds: {r(v)}\n      corrupted takes away: {r(-v)}\n      strongest at the words: {tw}"); comp.append(dict(k=k, effect=eff["ICA"][:, k].tolist(), a=a, stable=same[k].item(), adds=r(v), takes=r(-v), words=tw))
        out[f"{l}.{h}"] = dict(res=res, wins=bool(win), stable=(same >= .9).float().mean().item(), parts=comp); check("all 128 parts together = the head", all(abs(eff[b][x, 128] - head[x]) < .1 for b in B for x in (0, 1)))
print(f"\nTHE RULE: ICA helps in {sum(v['wins'] for v in out.values())} of 4 heads (needs 3)"); json.dump(out, open(ART + f"ica{SU}.json", "w"), ensure_ascii=False); print(f"{time.time() - t0:.0f} s\nICA OK")
