"""Experiment 10 step 5, coe9: the arrows. How is the trunk connected to the later parts, and those to each other?

Main question it answers: is what we found a circuit (nodes AND edges)?
Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Push: the fixed trunk vector V of step 4 (sum of the 5 parts' fixed writes) added to the output of block 11 at every token.
Nodes: the parts of blocks 12..35 among step 2's top 60 (ranked on the find questions).
Text: the 8 confirm questions, each with 3 French and 3 English openings of 16 tokens; identical tokens in every run.

ARROW s -> t (direct only: t's own input is edited, no part in between sees the edit). For node t:
  Δ_t        = value with the push - value without (neuron: a_t; head: its 128 numbers z_t), all tokens except the first
  add(s)     = recompute t from its NO-push input + what s adds           -> share of Δ_t that appears     (enough?)
  remove(s)  = recompute t from its PUSHED input - what s adds            -> share of Δ_t that disappears  (needed?)
  share      = <change, Δ_t> / <Δ_t, Δ_t>
  Sources: V, each trunk part, every earlier node (its write with the push - without, token by token).
  Control: 3 random vectors with V's norm (add). "all listed" = remove V and all earlier nodes at once; what stays is unexplained.
  Rule fixed before seeing results: an arrow is drawn when remove(s) >= 10%.
ARROW s -> answer: remove s's write from the final residual; drop of m (log P French openings - log P English openings) as % of the
  push's effect on m.
GROUP: with the push, hold all nodes at their no-push values (as in step 2/3), or the same number of random parts (4 draws), or let
  only the nodes react; % French over 64 answers, 48 tokens, T = 1.
Output: results/exp10/arrows.txt, ART/exp10/arrows.json
"""
import json, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from neuroterp.data import ART, REPO, PAPER_DATA
sys.path.insert(0, str(REPO / "experiments/10_french_circuit"))
import relabel as rl

STOP, PAD, MAXTOK, PAIRS, OPEN, DM, NH = [151645, 151643], 151643, 48, 144, 16, 12288, 32
LS = list(range(12, 36)); NP = DM + NH; t0 = time.time(); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
B = M.model.layers; print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
CONF = range(1, 16, 2); old = json.load(open(ART / "exp10/which_neurons.json"))
def openings(arm, lg, q):
    o = [tok(a["text"], add_special_tokens=False).input_ids for a in old[arm]["ans"] if a["q"] == q and rl.lang(a["text"]) == lg]
    return [x[:OPEN] for x in o if len(x) >= OPEN][:3]
OP = {q: (openings("B|b10 n400|half", "fr", q), openings("base", "en", q)) for q in CONF}

F = torch.load(ART / "exp10/fixed_trunk.pt"); W = lambda l: B[l].mlp.down_proj.weight; O = lambda l: B[l].self_attn.o_proj.weight
TR = {f"b11 n{j}": a.item() * W(11)[:, j].float() for j, a in zip(F["neurons"], F["amount_n"])}
h = F["head"]; TR[f"b11 head {h}"] = O(11)[:, 128 * h:128 * (h + 1)].float() @ F["amount_z"].cuda()   # [4096] each
V = sum(TR.values()); print(f"trunk vector norm {V.norm():.1f}; rebuilt = saved: {torch.allclose(V.cpu(), F['vector'], atol=1e-3)}")
order = torch.load(ART / "exp10/watch.pt")["score"].argsort(descending=True)[:60].tolist()
def dec(p): l, j = divmod(p, NP); return (l + 11, "n", j) if j < DM else (l + 11, "h", j - DM)
nm = lambda n: f"b{n[0]} " + (f"n{n[2]}" if n[1] == "n" else f"head {n[2]}")
NODES = sorted([dec(p) for p in order if p >= NP], key=lambda n: (n[0], n[1] == "n", n[2]))              # heads run before the MLP of the same block
before = lambda s, t: s[0] < t[0] or (s[0] == t[0] and s[1] == "h" and t[1] == "n")
rk = {nm(dec(p)): i + 1 for i, p in enumerate(order)}
print(f"{len(NODES)} nodes ({sum(n[1] == 'h' for n in NODES)} heads):", ", ".join(map(nm, NODES)))

def run(x, push):                                                                  # cache everything the nodes need, no padding inside a question
    c, hs = {}, []
    def sv(k): return lambda m, i, *o: c.__setitem__(k, i[0].float())
    hs.append(B[11].register_forward_hook(lambda m, i, o: (o[0] + (push * V).to(torch.bfloat16),) + tuple(o[1:]) if isinstance(o, tuple) else o + (push * V).to(torch.bfloat16)))
    for l in {n[0] for n in NODES}:
        hs += [B[l].input_layernorm.register_forward_pre_hook(sv(("pre", l))), B[l].post_attention_layernorm.register_forward_pre_hook(sv(("mid", l))),
               B[l].mlp.down_proj.register_forward_pre_hook(sv(("a", l))), B[l].self_attn.o_proj.register_forward_pre_hook(sv(("z", l)))]
    hs.append(M.model.norm.register_forward_pre_hook(sv("final")))
    try: M.model(input_ids=x, use_cache=False)
    finally: [h.remove() for h in hs]
    return c
def val(c, n): return c[("a", n[0])][..., n[2]:n[2] + 1] if n[1] == "n" else c[("z", n[0])][..., 128 * n[2]:128 * (n[2] + 1)]    # [rows, pos, 1 or 128]
def write(n, d): l, k, j = n; return d * W(l)[:, j].float() if k == "n" else d @ O(l)[:, 128 * j:128 * (j + 1)].float().T          # [rows, pos, 4096]
def recompute(n, X):                                                               # X [variants, rows, pos, 4096] = the node's input before the norm
    l, k, j = n; v, r, p, _ = X.shape; X = X.flatten(0, 1).to(torch.bfloat16); m = B[l].mlp
    if k == "n":
        x = B[l].post_attention_layernorm(X); y = (torch.nn.functional.silu(x @ m.gate_proj.weight[j]) * (x @ m.up_proj.weight[j])).float()[..., None]
    else:
        got = {}; hk = B[l].self_attn.o_proj.register_forward_pre_hook(lambda m, i: got.__setitem__("z", i[0]))
        pe = M.model.rotary_emb(X, torch.arange(p, device="cuda")[None])
        try: B[l].self_attn(hidden_states=B[l].input_layernorm(X), position_embeddings=pe, attention_mask=None)
        finally: hk.remove()
        y = got["z"][..., 128 * j:128 * (j + 1)].float()
    return y.view(v, r, p, -1)
def m_of(R, x, sg):                                                                # final residual [rows, pos, 4096] -> m
    lp = M.lm_head(M.model.norm(R[:, -OPEN - 1:-1].to(torch.bfloat16))).float().log_softmax(-1); return (sg * lp.gather(-1, x[:, -OPEN:, None])[..., 0].sum(-1)).sum().item()

g = torch.Generator().manual_seed(0); RND = [(lambda r: (r / r.norm() * V.norm()).cuda())(torch.randn(4096, generator=g)) for _ in range(3)]
num = {nm(t): {} for t in NODES}; den = {nm(t): 0.0 for t in NODES}; mean = {nm(t): 0.0 for t in NODES}; ms = {}; err = []
for q in CONF:
    f, e = OP[q]; x = torch.tensor([pids[q] + o for o in f + e], device="cuda"); sg = torch.tensor([1 / len(f)] * len(f) + [-1 / len(e)] * len(e), device="cuda")
    c0, c1 = run(x, 0.0), run(x, 1.0); D = {n: write(n, val(c1, n) - val(c0, n)) for n in NODES}; T = nm
    for t in NODES:
        k = ("pre" if t[1] == "h" else "mid", t[0]); I0, I1 = c0[k], c1[k]; a0, a1 = val(c0, t), val(c1, t); dt = (a1 - a0)[:, 1:]
        src = {"V": V.expand_as(I0)} | {a: b.expand_as(I0) for a, b in TR.items()} | {T(s): D[s] for s in NODES if before(s, t)}
        al = V + sum([D[s] for s in NODES if before(s, t)], torch.zeros_like(I0))
        ins = {("same", ""): I1, ("same0", ""): I0, ("remove", "all listed"): I1 - al, ("add", "all listed"): I0 + al} | {("add", f"random {i}"): I0 + r for i, r in enumerate(RND)}
        ins |= {("remove", s): I1 - y for s, y in src.items()} | {("add", s): I0 + y for s, y in src.items()}
        out = torch.cat([recompute(t, torch.stack(list(ins.values())[i:i + 32])) for i in range(0, len(ins), 32)])[:, :, 1:]                # [variants, rows, pos-1, d]
        den[T(t)] += (dt * dt).sum().item(); mean[T(t)] += dt.mean().item() / len(CONF)
        for (kd, s), y in zip(ins, out):
            z = ((y - a0[:, 1:]) * dt).sum().item(); num[T(t)][(kd, s)] = num[T(t)].get((kd, s), 0) + z
        i1, i0 = list(ins).index(("same", "")), list(ins).index(("same0", "")); err.append(((out[i1] - a1[:, 1:]).norm() / a1[:, 1:].norm()).item()); err.append(((out[i0] - a0[:, 1:]).norm() / a0[:, 1:].norm()).item())
    for s, R in {"no push": c0["final"], "push": c1["final"], "V": c1["final"] - V, "all listed": c1["final"] - V - sum(D.values())}.items(): ms[s] = ms.get(s, 0) + m_of(R, x, sg) / len(CONF)
    for n in NODES: ms[T(n)] = ms.get(T(n), 0) + m_of(c1["final"] - D[n], x, sg) / len(CONF)
sh = {t: {(k, s): (z / den[t] if k == "add" else 1 - z / den[t]) for (k, s), z in v.items() if k in ("add", "remove")} for t, v in num.items()}
drop = lambda s: (ms["push"] - ms[s]) / (ms["push"] - ms["no push"])

print(f"\nCHECKS\n  recomputing a node from its untouched input gives its real value: largest relative error {max(err):.4f}")
b12h = [nm(n) for n in NODES if n[0] == 12 and n[1] == "h"]; print("  block 12 heads see nothing but V, so add(V) must be 100%:", {t: round(sh[t][("add", "V")], 3) for t in b12h})
print(f"  m: no push {ms['no push']:.1f}, push with V {ms['push']:.1f} (step 4: V reached 78% of 209.3 above -56.0 = {-56 + .78 * 209.3:.1f}) [{time.time() - t0:.0f} s]")
pc = lambda z: f"{100 * z:4.0f}%"
print("\nNODES. dir+ = add V only; dir- = remove V only; rnd = add random (mean of 3); left = still there after removing V and all listed nodes;")
print("ans = drop of m when its write is removed from the final residual; rank = step 2 rank; change = mean change (neurons)")
print(f"{'node':13} rank  change  dir+  dir-   rnd  left   ans   strongest sources by remove (>= 10%; add in brackets)")
for n in NODES:
    t = nm(n); S = sorted([(z, s) for (k, s), z in sh[t].items() if k == "remove" and s not in ("V", "all listed") and z >= .10], reverse=True)[:7]
    print(f"{t:13} {rk[t]:3}  {mean[t] if n[1] == 'n' else float('nan'):+6.2f} {pc(sh[t][('add', 'V')])} {pc(sh[t][('remove', 'V')])} {pc(sum(sh[t][('add', f'random {i}')] for i in range(3)) / 3)} "
          f"{pc(1 - sh[t][('remove', 'all listed')])} {pc(drop(t))}   " + ", ".join(f"{s} {100 * z:.0f} ({100 * sh[t][('add', s)]:.0f})" for z, s in S))
print(f"answer <- V directly {pc(drop('V'))}, V and all nodes together {pc(drop('all listed'))}")

# ---- group test: pairs of rows on the same tokens [R main (V added) | R copies (no push)]; held parts of the main row take the copy's values
def flat(n): return (n[0] - 12) * NP + (n[2] if n[1] == "n" else DM + n[2])
N = [flat(n) for n in NODES]; g = torch.Generator().manual_seed(0); arms = [("no push", 0, [], 8), ("trunk vector", 1, [], 8), ("hold the nodes", 1, N, 8), ("only the nodes react", 1, sorted(set(range(NP * len(LS))) - set(N)), 8)]
for d in range(4):
    r = []
    for l, k in sorted({(n[0], n[1]) for n in NODES}):
        c = sum((n[0], n[1]) == (l, k) for n in NODES); a = (l - 12) * NP + (0 if k == "n" else DM)
        r += [a + i for i in torch.randperm(DM if k == "n" else NH, generator=g).tolist() if a + i not in N][:c]
    arms.append((f"hold random parts #{d}", 1, r, 2))
J = [(a, q) for a in range(len(arms)) for q in CONF for _ in range(arms[a][3])]; ans = {a[0].split(" #")[0]: [] for a in arms}
for s in range(0, len(J), PAIRS):
    b = J[s:s + PAIRS]; R = len(b); n = max(len(pids[q]) for _, q in b); torch.manual_seed(1000 + s)
    x = torch.tensor([[PAD] * (n - len(pids[q])) + pids[q] for _, q in b], device="cuda").repeat(2, 1); am = torch.tensor([[0] * (n - len(pids[q])) + [1] * len(pids[q]) for _, q in b], device="cuda").repeat(2, 1)
    H = torch.zeros(R, NP * len(LS), dtype=torch.bool)
    for i, (a, _) in enumerate(b):
        if arms[a][2]: H[i, torch.tensor(arms[a][2])] = True
    H = H.view(R, len(LS), NP).cuda(); X = (torch.tensor([arms[a][1] for a, _ in b] + [0] * R, device="cuda").float()[:, None] * V)[:, None].to(torch.bfloat16)
    hs = [B[11].register_forward_hook(lambda m, i, o: (o[0] + X,) + tuple(o[1:]) if isinstance(o, tuple) else o + X)]
    def keep(m, i, h): return (torch.cat([torch.where(h[:, None], i[0][R:], i[0][:R]), i[0][R:]]),)
    for li, l in enumerate(LS):
        hn, hh = H[:, li, :DM], H[:, li, DM:].repeat_interleave(128, dim=1)
        if hn.any(): hs.append(B[l].mlp.down_proj.register_forward_pre_hook(lambda m, i, h=hn: keep(m, i, h)))
        if hh.any(): hs.append(B[l].self_attn.o_proj.register_forward_pre_hook(lambda m, i, h=hh: keep(m, i, h)))
    cache, out, done, ps = DynamicCache(), [], torch.zeros(R, dtype=torch.bool, device="cuda"), (am.cumsum(-1) - 1).clamp(min=0)
    try:
        for _ in range(MAXTOK):
            lg = M(input_ids=x, attention_mask=am, position_ids=ps, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:R, -1].float()
            t = torch.multinomial(lg.softmax(-1), 1)[:, 0]; t[done] = PAD; out.append(t); done |= torch.isin(t, torch.tensor(STOP, device="cuda"))
            if done.all(): break
            x = t.repeat(2)[:, None]; am = torch.cat([am, am.new_ones(2 * R, 1)], 1); ps = ps[:, -1:] + 1
    finally: [h.remove() for h in hs]
    for (a, q), row in zip(b, torch.stack(out, 1).tolist()):
        k = next((i for i, t in enumerate(row) if t in STOP), len(row)); ans[arms[a][0].split(" #")[0]].append({"q": q, "text": tok.decode(row[:k], skip_special_tokens=True)})
print(f"\nGROUP test, {len(NODES)} nodes")
for a, A in ans.items(): print(f"  {a:22} French {100 * sum(rl.lang(o['text']) == 'fr' for o in A) / len(A):4.0f}%  English {100 * sum(rl.lang(o['text']) == 'en' for o in A) / len(A):4.0f}%  loop {100 * sum(rl.loop(o['text']) for o in A) / len(A):3.0f}%   e.g. {A[0]['text'][:80]!r}")
json.dump({"shares": {t: {f"{k}|{s}": z for (k, s), z in v.items()} for t, v in sh.items()}, "m": ms, "mean_change": mean, "rank": rk, "answers": ans}, open(ART / "exp10/arrows.json", "w"), ensure_ascii=False)
print(f"done [{time.time() - t0:.0f} s]")
