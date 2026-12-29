"""Exp 20 step 4b, second part (coe9, GPU), written after the first result (87 missing parts): what do the missing parts do together, and do our 47 act through them? Beside every number 40 control sets: as many unused heads and neurons of the same blocks, the neurons with about the same written change.
swap = the parts get the other run's value; held = they keep their own run's value while the rest reacts.   -> ART/exp20/missing.json"""
import json, time, torch
from flow import *
t0 = time.time(); D_ = json.load(open(ART + "drivers.json")); par = lambda t: ("h", *map(int, t[5:].split("."))) if t.startswith("head") else ("n", *map(int, t.split("."))); M = [par(c[0]) for c in D_["missing"]]; O47 = [("n", *c) for c in N30] + [("h", *c) for c in H17]; assert not set(M) & set(O47) and len(O47) == 47; g = torch.Generator().manual_seed(0); like = {}
for c in M + O47:
    if c[0] == "h": like[c] = [("h", c[1], h) for h in range(32) if ("h", c[1], h) not in M + O47]
    else: size = (R["clean"]["a"][c[1]] - R["corrupted"]["a"][c[1]]).abs() * s.g(f"model.layers.{c[1]}.mlp.down_proj.weight").norm(dim=0); like[c] = [q for i in (size - size[c[2]]).abs().argsort()[:60].tolist() if (q := ("n", c[1], i)) not in M + O47][:20]
def ctl(A):
    out = set()
    for c in A: f = [q for q in like[c] if q not in out]; out.add(f[torch.randint(len(f), (1,), generator=g).item()])
    return list(out)
@torch.no_grad()
def run(jobs):
    b0 = min(c[1] for sw, ho in jobs for c in sw + ho); st = {m: R[m]["pre"][b0].expand(len(jobs), -1).clone() for m in RUNS}; at = {}
    for r, (sw, ho) in enumerate(jobs): [at.setdefault((k, c[0], c[1]), []).append((r, c[2])) for k, cs in (("s", sw), ("h", ho)) for c in cs]
    for l in range(b0, 36):
        w = s.layer(l)
        for m in RUNS:
            def put(v, kind, name):
                for k, src in (("h", m), ("s", OTH[m])):
                    if (k, kind, l) in at: r, i = torch.tensor(at[k, kind, l], device=cu).T; v[r, i] = R[src][name][l][i]
                return v
            h = st[m]; h = h + put(n.attn(w, l, h, S[m]), "h", "z").reshape(len(h), -1) @ w["o"].T; st[m] = h + put(n.acts(w, h), "n", "a") @ w["down"].T
    return {m: way(m, n.score(st[m])).tolist() for m in RUNS}
Mn, Mh = [c for c in M if c[0] == "n"], [c for c in M if c[0] == "h"]; low, high = [c for c in M if c[1] < 18], [c for c in M if c[1] >= 18]
Q = {"our 47": (O47, []), "the missing ones": (M, []), "missing neurons": (Mn, []), "missing heads": (Mh, []), "missing, blocks 0-17": (low, []), "missing, blocks 18-35": (high, []), "our 47 + the missing": (O47 + M, []), "our 47, the missing held": (O47, M), "the missing, our 47 held": (M, O47)}
jobs, tag = [([], [])], [("nothing", 0)]
for k, (sw, ho) in Q.items():
    jobs.append((sw, ho)); tag.append((k, "real"))
    for _ in range(40): jobs.append((O47, ctl(M)) if k == "our 47, the missing held" else (M, ctl(O47)) if k == "the missing, our 47 held" else (O47 + ctl(M), []) if k.startswith("our 47 +") else (ctl(sw), [])); tag.append((k, "control"))
J = run(jobs); X_ = {m: X[m] for m in RUNS}; out = {}; import math; pc = lambda m, v: 100 / (1 + math.exp(-(X["clean"] - v / 100 * dx if m == "clean" else X["corrupted"] + v / 100 * dx)))
check("nothing swapped changes nothing", max(abs(J[m][0]) for m in RUNS) < .05); check("our 47 as in 4a (99 / 126)", abs(J["clean"][1] - 99) < 1 and abs(J["corrupted"][1] - 126) < 1)
print(f"{'swapped':<28}{'nr':>4}{'lost':>7}{'returned':>10}   40 control sets, median (lowest to highest): lost | returned          chance of ' Chinese' clean, corrupted")
for k in Q:
    r = {m: next(v for t, v in zip(tag, J[m]) if t == (k, "real")) for m in RUNS}; c = {m: sorted(v for t, v in zip(tag, J[m]) if t == (k, "control")) for m in RUNS}; f = lambda v: f"{v[20]:.0f} ({v[0]:.0f} to {v[-1]:.0f})"; out[k] = dict(real=r, control=c); print(f"{k:<28}{len(Q[k][0]):>4}{r['clean']:>7.0f}{r['corrupted']:>10.0f}   {f(c['clean'])} | {f(c['corrupted'])}          {pc('clean', r['clean']):.1f}, {pc('corrupted', r['corrupted']):.1f}")
json.dump(out, open(ART + "missing.json", "w")); print(f"{time.time() - t0:.0f} s\nMISSING OK")
