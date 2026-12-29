"""Exp 20 step 4c (coe9, GPU): which earlier words do six heads read at "The" in n235, and what makes their output differ between the runs? Rules: README.   -> ART/exp20/heads_read.json, heads_read.pt
A head at "The": z = sum over words of attention * value [128].   Words: front (user tag + question, the same content in both runs, 10 words further away in the corrupted one) | sentence (corrupted only) | end (from <|im_end|> to the think tags, same distance, has read the sentence) | "The" (part of the asker)."""
import json, math, time, torch
from flow import *
t0 = time.time(); cl, co = RUNS; tc, tk = TOK[cl], TOK[co]; ns = len(tk) - len(tc); ne = len(s.enc(s.POST)) - 1; nf = len(tc) - 1 - ne; assert tc[:nf] == tk[:nf] and tc[nf:] == tk[nf + ns:], "words do not line up"; CAUSE = ("asker", "distance", "sentence", "end")
names = [s.T.decode([t]) for t in tk]; part = lambda i: "front" if i < nf else "sentence" if i < nf + ns else "end" if i < len(tk) - 1 else "The"; print(f"words: front {nf}, sentence {ns}, end {ne}; " + " ".join(repr(x)[1:-1] for x in names))
out, keep = {}, {}
with torch.no_grad():
    for l, h in H6:
        w = s.layer(l); t = h // 4; Q, K, V = {}, {}, {}
        for m in RUNS: st = torch.cat([S[m]["h"][l - 1][:-1], R[m]["pre"][l][None]]); q, k, v = s.qkv(w, st, torch.zeros(len(st), device=cu)); Q[m], K[m], V[m] = q[h, -1], k[t], v[t]      # not rotated yet
        back = lambda k, d: s.rope(k[None], -torch.as_tensor(d, device=cu, dtype=torch.float))[0]      # a key d words behind the asker
        def view(asker, distance, sentence, end):
            """-> attention and values on the words of the corrupted run (sentence words get attention 0 if they are not there)"""
            n1 = len(TOK[distance]) - 1; ks = torch.cat([back(K[cl][:nf], [n1 - i for i in range(nf)]), back(K[co][nf:nf + ns], [len(tk) - 1 - i for i in range(nf, nf + ns)]), back(K[end][-1 - ne:-1], list(range(ne, 0, -1))), K[asker][-1:]]); vs = torch.cat([V[cl][:nf], V[co][nf:nf + ns], V[end][-1 - ne:-1], V[asker][-1:]])
            c = ks @ Q[asker] / math.sqrt(D); c[nf:nf + ns] = c[nf:nf + ns] if sentence == co else -torch.inf; return c.softmax(0), vs
        W = w["o"][:, D * h:D * h + D]; P, res = {}, dict(cause={}, words={}, att={})
        for m in RUNS: a, v = view(m, m, m, m); P[m] = a[:, None] * v; res["att"][m] = a.tolist(); err = (P[m].sum(0) - R[m]["z"][l][h]).norm() / R[m]["z"][l][h].norm(); assert err < 1e-3, (m, err)
        jobs = []
        for m in RUNS:
            o = OTH[m]; full = R[o]["z"][l][h] - R[m]["z"][l][h]; F = W @ full; Z = []
            for c in CAUSE: a, v = view(*[o if x == c else m for x in CAUSE]); Z.append((a[:, None] * v).sum(0) - P[m].sum(0))
            for c in CAUSE: a, v = view(*[m if x == c else o for x in CAUSE]); Z.append((a[:, None] * v).sum(0) - P[m].sum(0))
            Z = torch.cat([torch.stack(Z), P[o] - P[m], full[None]]); U = Z @ W.T; res["cause"][m] = [100 * (u @ F / (F @ F)).item() for u in U]; assert abs(sum(res["cause"][m][8:8 + len(tk)]) - 100) < .5; jobs.append((m, l, "h", lambda w, U=U: U))
        e = fly(jobs)
        for m, v in zip(RUNS, e): res["words"][m] = v.tolist()
        out[f"{l}.{h}"] = res; keep[l, h] = {m: (W @ P[m].T).T.cpu() for m in RUNS}      # [words, 4096], what the head writes from each word
        sh, wo = res["cause"], res["words"]; g = lambda d, i, f="{:.0f}/{:.0f}": f.format(d[cl][i], d[co][i]); L = len(tk)
        print(f"\nHEAD {l}.{h}   alone: {g(wo, -1, '{:.1f}% lost / {:.1f}% returned')}\n  one cause from the other run   share of the head's change | word lost/returned      (all the others instead)"); [print(f"    {c:<10}{g(sh, i):>12} |{g(wo, i, '{:.1f}/{:.1f}'):>12}{g(sh, 4 + i):>18} |{g(wo, 4 + i, '{:.1f}/{:.1f}'):>12}") for i, c in enumerate(CAUSE)]
        hit = [c for i, c in enumerate(CAUSE) if min(sh[cl][i], sh[co][i]) >= 50]; print("  => cause by the rule: " + (", ".join(hit) or "mixed"))
        for p in ("front", "sentence", "end", "The"): ix = [i for i in range(L) if part(i) == p]; print(f"  {p:<9} attention clean {100 * sum(res['att'][cl][i] for i in ix):>5.1f}, corrupted {100 * sum(res['att'][co][i] for i in ix):>5.1f} of 100; part of the change {sum(sh[cl][8 + i] for i in ix):>5.0f}%; word, sum of single words {sum(wo[cl][8 + i] for i in ix):.1f}/{sum(wo[co][8 + i] for i in ix):.1f}")
        print("  strongest words (attention clean -> corrupted; word lost/returned): " + "; ".join(f"{i}:{names[i]!r} {100 * res['att'][cl][i]:.0f}->{100 * res['att'][co][i]:.0f}; {wo[cl][8 + i]:.1f}/{wo[co][8 + i]:.1f}" for i in sorted(range(L), key=lambda i: -abs(wo[cl][8 + i] + wo[co][8 + i]))[:7]))
json.dump(dict(names=names, nf=nf, ns=ns, ne=ne, heads=out), open(ART + "heads_read.json", "w")); torch.save(keep, ART + "heads_read.pt")
check("all four causes = the other run's head, words add up", True); print(f"{time.time() - t0:.0f} s\nHEADS OK")
