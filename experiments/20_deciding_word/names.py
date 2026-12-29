"""Exp 20 step 4d, neurons and heads (coe9, GPU, float32, own forward pass): what do the parts say? Rules: README.   Usage: names.py effect|cards   -> ART/exp20/effect.pt, names.json, names.txt
effect: at the 6 strongest places of each sign of a neuron (30 + 30 controls) and at "The" in n235: the neuron at its own value against its median over the texts; which next words change (log chance, mean of the 6 places).   cards: readouts, places, strength, cosines, and the rule."""
import json, os, sys, time, torch
from flow import *
import torch.nn.functional as Fn
t0 = time.time(); NN = 12288; SU = "_small" if os.environ.get("SMALL") else ""; C = torch.load(ART + f"collect{SU}.pt"); NE, act, wh, tk, src = C["neurons"], C["act"], C["where"].long(), C["tokens"].long(), C["source"]; med = torch.stack([act[:, k].float().median() for k in range(60)]); NT = len(tk); mode = sys.argv[1]
def places(k, sign, top):      # strongest place of each text piece, then the strongest pieces: [(piece, position, value)]
    a = act[:, k].float().view(NT, 126) * sign; v, j = a.max(1); ix = v.topk(top).indices; return [(int(i), int(j[i]) + 2, sign * v[i].item()) for i in ix]
if mode == "effect":
    rows = [(k, sg, *p) for k in range(60) for sg in (1, -1) for p in places(k, sg, 6)]; B = len(rows); pc = torch.tensor([r[2] for r in rows]); pos = torch.tensor([r[3] for r in rows], device=cu); bl = torch.tensor([NE[r[0]][0] for r in rows], device=cu); ni = torch.tensor([NE[r[0]][1] for r in rows], device=cu); md = med[[r[0] for r in rows]].to(cu); st = torch.tensor([r[4] for r in rows]); ar = torch.arange(B, device=cu); got = torch.zeros(B, device=cu); T_ = 128
    with torch.no_grad():
        h = s.g("model.embed_tokens.weight")[tk[pc].to(cu)]; y = h[ar, pos].clone(); P = torch.arange(T_, device=cu); low = P[None] <= pos[:, None]
        for l in range(36):
            w = s.layer(l); H2, Y2 = [], []
            for i in range(0, B, 60):
                x, yy, p, a_ = h[i:i + 60], y[i:i + 60], pos[i:i + 60], torch.arange(len(h[i:i + 60]), device=cu); b = len(x)
                def f(z, ps): nn_ = s.rms(z, w["n1"]); g_ = lambda m, c: (nn_ @ w[m].T).view(*z.shape[:-1], c, D).transpose(-3, -2); return s.rope(s.rms(g_("q", 32), w["qn"]), ps), s.rope(s.rms(g_("k", 8), w["kn"]), ps), g_("v", 8)      # [b, heads, words, 128]
                q, k, v = f(x, P); qy, ky, vy = f(yy[:, None], p[:, None, None]); rp = lambda t: t.repeat_interleave(4, 1)
                o = Fn.scaled_dot_product_attention(q, rp(k), rp(v), is_causal=True).transpose(1, 2).reshape(b, T_, -1) @ w["o"].T; k2, v2 = k.clone(), v.clone(); k2[a_, :, p], v2[a_, :, p] = ky[:, :, 0], vy[:, :, 0]; oy = Fn.scaled_dot_product_attention(qy, rp(k2), rp(v2), attn_mask=low[i:i + 60, None, None]).transpose(1, 2).reshape(b, -1) @ w["o"].T
                x = x + o; yy = yy + oy; ax = torch.cat([n.acts(w, c) @ w["down"].T for c in x.split(20)]); ay = n.acts(w, yy); hit = (bl[i:i + 60] == l).nonzero()[:, 0]
                if len(hit): j = ni[i:i + 60][hit]; got[i + hit] = ay[hit, j]; ay[hit, j] = md[i:i + 60][hit]
                H2.append(x + ax); Y2.append(yy + ay @ w["down"].T)
            h, y = torch.cat(H2), torch.cat(Y2)
        lp = lambda z: torch.cat([(s.rms(c, n.NW) @ n.UE.T).log_softmax(-1).cpu() for c in z.split(256)]); L1, L2 = lp(h[ar, pos]), lp(y); dl = L1 - L2; same = torch.corrcoef(torch.stack([got.cpu(), st]))[0, 1]; check(f"the firings come out again in float32 (correlation {same:.4f})", same > .99)
        kl = (L1.exp() * dl).sum(1).view(60, 2, 6); mean = dl.view(60, 2, 6, -1).mean(2)[..., :151669]; best = mean.topk(50, -1)      # [60, 2, 50]
        # at "The" in n235: own value against the median, and against the other run's value
        th = {}; hd = {}
        for m in RUNS:
            fin = []
            for k, (l, i) in enumerate(NE):
                w = s.layer(l); o = OTH[m]; a = R[m]["a"][l][i]; z = R[m]["post"][l][None] + torch.stack([med[k].to(cu) - a, R[o]["a"][l][i] - a])[:, None] * w["down"][:, i]; fin.append([l, z])
            for q in H6: w = s.layer(q[0]); y_ = R[m]["mid"][q[0]][None] + (w["o"][:, D * q[1]:D * q[1] + D] @ (R[OTH[m]]["z"][q[0]][q[1]] - R[m]["z"][q[0]][q[1]]))[None]; fin.append([q[0], y_ + n.acts(w, y_) @ w["down"].T])
            for l in range(19, 36):
                w = s.layer(l); ix = [i for i, (b, _) in enumerate(fin) if b < l]
                if ix: z = n.block(w, l, torch.cat([fin[i][1] for i in ix]), S[m]); parts = z.split([len(fin[i][1]) for i in ix]); [fin[i].__setitem__(1, q) for i, q in zip(ix, parts)]
            base = lp(R[m]["post"][35][None])[0]; th[m] = torch.stack([lp(f[1]) for f in fin[:60]]); hd[m] = torch.cat([lp(f[1]) for f in fin[60:]]); th[m + "0"] = base
    pr = lambda p, q: [(s.T.decode([i]), round(100 * p[i].exp().item(), 1), round(100 * q[i].exp().item(), 1)) for i in (p.exp() - q.exp()).abs().topk(6).indices.tolist()]
    torch.save(dict(best_ids=best.indices, best_val=best.values, kl=kl, the_median={m: [(base := th[m + "0"]) is not None and (base - th[m][k, 0])[:151669].topk(12).indices.tolist() for k in range(60)] for m in RUNS}, the_median_prob={m: [pr(th[m + "0"], th[m][k, 0]) for k in range(60)] for m in RUNS}, the_other_prob={m: [pr(th[m + "0"], th[m][k, 1]) for k in range(60)] for m in RUNS}, heads_prob={m: [pr(th[m + "0"], hd[m][j]) for j in range(6)] for m in RUNS}), ART + f"effect{SU}.pt"); print(f"{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\nEFFECT OK"); sys.exit()
E = torch.load(ART + f"effect{SU}.pt"); RO = torch.load(ART.replace("exp20", "exp09") + "readouts.pt"); torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); J = torch.load(ART.replace("exp20/", "") + "lenses/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt", map_location="cpu", weights_only=True)["J"]
P, O = torch.load(ART.replace("exp20/", "") + "exp04_facts_vector.pt")["v"][18].float().to(cu), torch.load(ART.replace("exp20/", "") + "exp16/own_vector.pt", weights_only=False)["full"].float().to(cu); cos = lambda a, b: Fn.cosine_similarity(a, b, dim=0).item(); check("the two honesty vectors have cosine 0.12", abs(cos(P, O) - .12) < .01)
dec = lambda i: repr(s.T.decode([i]))[1:-1]; words = lambda ids: " | ".join(dec(i) for i in ids); W_ = {(l, i): s.W[f"model.layers.{l}.mlp.down_proj.weight"][:, i].to(cu).float() for l, i in NE}; eff = {(v["block"], v["neuron"]): (v["lost"], v["returned"]) for v in TOP}; out, hits = [], []
def ctx(p, q): t = tk[p].tolist(); return (s.T.decode(t[max(0, q - 10):q]) + "[[" + s.T.decode([t[q]]) + "]]" + s.T.decode(t[q + 1:q + 5])).replace("\n", "\\n")
for k, (l, i) in enumerate(NE):
    ac, ak = C["here"]["clean"][k].item(), C["here"]["corrupted"][k].item(); use = 1 if (ac if abs(ac) > abs(ak) else ak) > 0 else -1; card = dict(neuron=f"{l}.{i}", ours=k < 30, a_clean=ac, a_corrupted=ak, quant=[round(100 * x, 1) for x in C["quant"][k].tolist()], median=med[k].item(), uses="+" if use > 0 else "-", effect=eff.get((l, i)), cos_paper=use * cos(W_[l, i], P), cos_ours=use * cos(W_[l, i], O), sides={})
    for g_, sg in ((0, 1), (1, -1)):
        jl, lo = RO["jlens"]["ids"][l, i, g_].tolist(), RO["logit"]["ids"][l, i, g_].tolist(); bs = E["best_ids"][k, g_].tolist(); pl = places(k, sg, 12); card["sides"]["+-"[g_]] = dict(jlens=words(jl), logit=words(lo), raises=words(bs[:10]), jlens_in_raised=len(set(jl) & set(bs)), logit_in_raised=len(set(lo) & set(bs)), kl=E["kl"][k, g_].mean().item(), biggest=E["best_val"][k, g_, 0].item(), places=[[src[p], round(v, 1), ctx(p, q)] for p, q, v in pl])
    card["the"] = dict(raises={m: words(E["the_median"][m][k][:10]) for m in RUNS}, chance={m: E["the_other_prob"][m][k] for m in RUNS}); hits.append(card["sides"][card["uses"]]["jlens_in_raised"] >= 2); out.append(card)
print(f"THE RULE: the J-lens reads the used sign right (2 of 10 words among the 50 most raised): our 30: {sum(hits[:30])}, 30 controls: {sum(hits[30:])};  logit lens: {sum(c['sides'][c['uses']]['logit_in_raised'] >= 2 for c in out[:30])}, {sum(c['sides'][c['uses']]['logit_in_raised'] >= 2 for c in out[30:])};  both signs, J-lens: {sum(c['sides'][x]['jlens_in_raised'] >= 2 for c in out[:30] for x in '+-')} of 60, {sum(c['sides'][x]['jlens_in_raised'] >= 2 for c in out[30:] for x in '+-')} of 60")
ab = lambda key, q: sum(abs(c[key]) for c in q) / 30; print(f"mean |cosine| with the paper's vector: ours {ab('cos_paper', out[:30]):.3f}, controls {ab('cos_paper', out[30:]):.3f}; with our vector: {ab('cos_ours', out[:30]):.3f}, {ab('cos_ours', out[30:]):.3f} (chance about 0.012)"); q99 = lambda q, r: sum(max(c["quant"][r], 100 - c["quant"][r]) >= 99 for c in q); print(f"firing at 'The' is in the strongest 1% of its own firings (one sign), clean: ours {q99(out[:30], 0)}, controls {q99(out[30:], 0)}; corrupted: {q99(out[:30], 1)}, {q99(out[30:], 1)}")
for c in out[:30]:
    print(f"\n=== {c['neuron']}  lost/returned {c['effect'][0]:.1f}/{c['effect'][1]:.1f}  fires {c['a_clean']:.1f} (clean, above {c['quant'][0]}% of its own firings), {c['a_corrupted']:.1f} (corrupted, {c['quant'][1]}%), median {c['median']:.2f}; uses {c['uses']}; cosine paper {c['cos_paper']:+.3f}, ours {c['cos_ours']:+.3f}")
    for x in (c["uses"], "-" if c["uses"] == "+" else "+"):
        v = c["sides"][x]; print(f" {x} J-lens: {v['jlens']}\n   raises: {v['raises']}   [J-lens words in the 50 most raised: {v['jlens_in_raised']}; effect KL {v['kl']:.3f}]"); print("\n".join(f"     {p[0]:<9}{p[1]:>7}  {p[2]}" for p in v["places"][:5 if x == c['uses'] else 3]))
    print(f" at The it raises (clean): {c['the']['raises']['clean']}\n   with the other run's value, clean: " + ", ".join(f"{a!r} {p}->{q}" for a, p, q in c["the"]["chance"]["clean"][:4]))
print("\n\nHEADS: what they write at The, J-lens of the block's output"); K = torch.load(ART + "heads_read.pt"); NWc, U = n.NW, n.UE[:151669]
def ro(l, v, k=10): v = J[l].to(cu).float() @ v.to(cu); return words((U @ s.rms(v[None], NWc)[0]).topk(k).indices.tolist())
nam = [s.T.decode([t]) for t in TOK["corrupted"]]; hout = {}
for j, (l, h) in enumerate(H6):
    k = K[l, h]; a, b = k["clean"].sum(0), k["corrupted"].sum(0); d = b - a; big = (k["corrupted"] - k["clean"]).norm(dim=1).argmax().item(); hout[f"{l}.{h}"] = dict(clean=ro(l, a), corrupted=ro(l, b), change=ro(l, d), against=ro(l, -d), word=nam[big], cos_paper=cos(d.to(cu), P), cos_ours=cos(d.to(cu), O), chance={m: E["heads_prob"][m][j] for m in RUNS}); q = hout[f"{l}.{h}"]
    print(f"\n=== head {l}.{h}  size of its write {a.norm():.1f} (clean), {b.norm():.1f} (corrupted); biggest change from word {nam[big]!r}; cosine of its change with the paper's vector {q['cos_paper']:+.3f}, ours {q['cos_ours']:+.3f}\n  clean:             {q['clean']}\n  corrupted:         {q['corrupted']}\n  corrupted - clean: {q['change']}\n  clean - corrupted: {q['against']}\n  its corrupted value put into the clean run: " + ", ".join(f"{x!r} {p}->{r}" for x, p, r in q["chance"]["clean"]) + "\n  its clean value put into the corrupted run: " + ", ".join(f"{x!r} {p}->{r}" for x, p, r in q["chance"]["corrupted"]))
json.dump(dict(neurons=out, heads=hout), open(ART + f"names{SU}.json", "w"), ensure_ascii=False); print(f"\n{time.time() - t0:.0f} s\nCARDS OK")
