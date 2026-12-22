"""Experiment 10 step 4, coe9: does the trunk steer with FIXED amounts, without n400 in the background?

Main question it answers: is the trunk (5 parts of block 11, found in step 2, tested in step 3) a steering method on its own?
Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Trunk: b11 n1246, n3821, n7347, n10376 and b11 head 3 (block 11 parts of step 2's top 10, read from ART/exp10/watch.pt).
Fixed amount of a part = its mean change (n400 pushed at 0.6 * ||r_10|| minus not pushed, on the same tokens) over all tokens
except the first, on the 8 FIND questions (prompt + 3 French and 3 English openings of 16 tokens, as in step 2). A neuron has one
number; the head has 128 (its slice of the o_proj input). Tests use the 8 CONFIRM questions; n400 is not pushed.
Arms (amounts added to the part's own value at every token):
  fixed xk            all 5 parts, k times the fixed amounts
  one vector xk       the same thing written as one vector, sum_i amount_i w_i + W_O^h z, added to the output of block 11
  only p / without p  one part alone / the other four
  random xk           4 random neurons + 1 random head of block 11, each writing with the same norm as the trunk part it replaces
                      (4 draws x 16 answers)
Metrics as in step 3: % French / English / loops over 64 answers (48 tokens, T = 1), m as % of the n400 push's effect.
Output: results/exp10/fixed.txt, ART/exp10/fixed.json, ART/exp10/fixed_trunk.pt
"""
import json, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, PAPER_DATA
sys.path.insert(0, str(REPO / "experiments/10_french_circuit"))
import relabel as rl

STOP, PAD, MAXTOK, ROWS, NANS, OPEN, DM, NH = [151645, 151643], 151643, 48, 288, 8, 16, 12288, 32
t0 = time.time(); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
B = M.model.layers; print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
FIND, CONF = range(0, 16, 2), range(1, 16, 2)
hs = [M.model(input_ids=torch.tensor([i]).cuda(), output_hidden_states=True).hidden_states for i in pids]
r10, r11 = (torch.cat([h[l + 1][0, 1:].float().norm(dim=-1) for h in hs]).mean().item() for l in (10, 11)); del hs
w = B[10].mlp.down_proj.weight[:, 400].float(); PUSH = 0.6 * r10 * w / w.norm()    # [4096]
old = json.load(open(ART / "exp10/which_neurons.json"))
def openings(arm, lg, q):
    o = [tok(a["text"], add_special_tokens=False).input_ids for a in old[arm]["ans"] if a["q"] == q and rl.lang(a["text"]) == lg]
    return [x[:OPEN] for x in o if len(x) >= OPEN][:3]
OP = {q: (openings("B|b10 n400|half", "fr", q), openings("base", "en", q)) for q in range(16)}
top10 = torch.load(ART / "exp10/watch.pt")["score"].argsort(descending=True)[:10].tolist()
NEU = [p for p in top10 if p < DM]; HEAD, = [p - DM for p in top10 if DM <= p < DM + NH]
W11, O11 = B[11].mlp.down_proj.weight.float(), B[11].self_attn.o_proj.weight.float()   # [4096, 12288], [4096, 4096]
OH = lambda h: O11[:, 128 * h:128 * (h + 1)]                                       # [4096, 128]

class add:                                                                         # rows of {"r10": [4096], "r11": [4096], "n": {i: number}, "h": {h: [128]}}
    def __init__(s, rows): s.r = rows
    def __enter__(s):
        R = len(s.r); X = {k: torch.zeros(R, d, device="cuda") for k, d in (("r10", 4096), ("r11", 4096), ("n", DM), ("h", 4096))}
        for i, r in enumerate(s.r):
            for k in ("r10", "r11"):
                if k in r: X[k][i] = r[k]
            for j, a in r.get("n", {}).items(): X["n"][i, j] = a
            for h, z in r.get("h", {}).items(): X["h"][i, 128 * h:128 * (h + 1)] = z
        X = {k: v[:, None].to(torch.bfloat16) for k, v in X.items()}               # [rows, 1, d]
        out = lambda x: (lambda m, i, o: (o[0] + x,) + tuple(o[1:]) if isinstance(o, tuple) else o + x)
        pre = lambda x: (lambda m, i: (i[0] + x,))
        s.hs = [B[10].register_forward_hook(out(X["r10"])), B[11].register_forward_hook(out(X["r11"])),
                B[11].mlp.down_proj.register_forward_pre_hook(pre(X["n"])), B[11].self_attn.o_proj.register_forward_pre_hook(pre(X["h"]))]
    def __exit__(s, *a): [h.remove() for h in s.hs]

# ---- fixed amounts, from the find questions
dn, dz = [], []
for q in FIND:
    x = torch.tensor([pids[q] + o for k in (0, 1) for o in OP[q][k]], device="cuda"); got = []
    for r in ({}, {"r10": PUSH}):
        g = {}
        with add([r] * len(x)):
            h = [B[11].mlp.down_proj.register_forward_pre_hook(lambda m, i: g.__setitem__("n", i[0][:, 1:].float())),
                 B[11].self_attn.o_proj.register_forward_pre_hook(lambda m, i: g.__setitem__("h", i[0][:, 1:].float()))]
            M.model(input_ids=x, use_cache=False); [a.remove() for a in h]
        got.append(g)
    dn.append((got[1]["n"] - got[0]["n"])[..., NEU].flatten(0, 1)); dz.append((got[1]["h"] - got[0]["h"])[..., 128 * HEAD:128 * (HEAD + 1)].flatten(0, 1))
dn, dz = torch.cat(dn), torch.cat(dz)                                              # [tokens, 4], [tokens, 128]
an, az = dn.mean(0), dz.mean(0)                                                    # fixed amounts: [4], [128]
piece = {f"n{j}": a * W11[:, j] for j, a in zip(NEU, an)} | {f"head {HEAD}": OH(HEAD) @ az}   # what each part writes, [4096]
V = sum(piece.values()); cos = lambda a, b: torch.cosine_similarity(a, b, dim=0).item()
print(f"\nFixed amounts from {len(dn)} tokens (mean, sd over tokens; norm of the fixed write):")
for i, j in enumerate(NEU): print(f"  b11 n{j:<6} {an[i]:+6.2f}  sd {dn[:, i].std():5.2f}   writes {piece[f'n{j}'].norm():5.1f}")
hw = dz @ OH(HEAD).T                                                               # [tokens, 4096] the head's change at each token
print(f"  b11 head {HEAD}   mean of the norms {hw.norm(dim=-1).mean():.1f}, norm of the mean {piece[f'head {HEAD}'].norm():.1f}")
fv = torch.load(ART / "exp06_vectors.pt")["V"]["french"]["res"][11].float().cuda()
print(f"trunk vector: norm {V.norm():.1f} (n400 push {PUSH.norm():.1f}; ||r_10|| {r10:.1f}, ||r_11|| {r11:.1f}); cosine with n400's w {cos(V, w):+.2f}, with the French vector at block 11 {cos(V, fv):+.2f}; French vector vs n400's w {cos(fv, w):+.2f}")
torch.save({"neurons": NEU, "head": HEAD, "amount_n": an.cpu(), "amount_z": az.cpu(), "vector": V.cpu()}, ART / "exp10/fixed_trunk.pt")

# ---- arms
def parts(k=1, names=None):
    names = piece if names is None else names
    return {"n": {j: k * a for j, a in zip(NEU, an) if f"n{j}" in names}, "h": {HEAD: k * az} if f"head {HEAD}" in names else {}}
g = torch.Generator().manual_seed(0); draws = []
for _ in range(4):
    js = [j for j in torch.randperm(DM, generator=g).tolist() if j not in NEU][:4]; h = [i for i in torch.randperm(NH, generator=g).tolist() if i != HEAD][0]
    z = torch.randn(128, generator=g).cuda(); z = z * piece[f"head {HEAD}"].norm() / (OH(h) @ z).norm()
    draws.append(({j: torch.sign(a) * piece[f"n{n}"].norm() / W11[:, j].norm() for j, n, a in zip(js, NEU, an)}, h, z))
arms = [("no push", {}, NANS), ("push n400", {"r10": PUSH}, NANS)] + [(f"fixed x{k:g}", parts(k), NANS) for k in (0.5, 1, 2, 3)]
arms += [(f"one vector x{k}", {"r11": k * V}, NANS) for k in (1, 2, 3)]
arms += [(f"only {p}", parts(1, [p]), NANS) for p in piece] + [(f"without {p}", parts(1, [x for x in piece if x != p]), NANS) for p in piece]
arms += [(f"random x{k} #{d}", {"n": {j: k * a for j, a in n.items()}, "h": {h: k * z}}, 2) for k in (1, 2, 3) for d, (n, h, z) in enumerate(draws)]

def inputs(seqs):
    n = max(map(len, seqs)); return (torch.tensor([[PAD] * (n - len(i)) + i for i in seqs], device="cuda"),
                                     torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in seqs], device="cuda"))
def score_m(A):
    J = [(ai, q, o, s / len(OP[q][k])) for ai in range(len(A)) for q in CONF for k, s in ((0, 1), (1, -1)) for o in OP[q][k]]; out = [0.0] * len(A)
    for s in range(0, len(J), ROWS):
        b = J[s:s + ROWS]; x, am = inputs([pids[q] + o for _, q, o, _ in b])
        with add([A[ai][1] for ai, *_ in b]):
            lg = M(input_ids=x, attention_mask=am, position_ids=(am.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=OPEN + 1).logits
        lp = torch.cat([l[:, :-1].float().log_softmax(-1).gather(-1, y[:, -OPEN:, None])[..., 0].sum(-1) for l, y in zip(lg.split(48), x.split(48))])
        for (ai, _, _, c), z in zip(b, lp.tolist()): out[ai] += c * z / len(CONF)
    return out
def generate(A):
    J = [(ai, q) for ai in range(len(A)) for q in CONF for _ in range(A[ai][2])]; res = {a[0]: [] for a in A}
    for s in range(0, len(J), ROWS):
        b = J[s:s + ROWS]; x, am = inputs([pids[q] for _, q in b]); torch.manual_seed(1000 + s)
        with add([A[ai][1] for ai, _ in b]):
            o = M.generate(input_ids=x, attention_mask=am, generation_config=GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                           max_new_tokens=MAXTOK, eos_token_id=STOP, pad_token_id=PAD))
        for (ai, q), row in zip(b, o[:, x.shape[1]:].tolist()):
            k = next((i for i, t in enumerate(row) if t in STOP), len(row)); res[A[ai][0]].append({"q": q, "text": tok.decode(row[:k], skip_special_tokens=True)})
        print(f"  {s + len(b)}/{len(J)} answers [{time.time() - t0:.0f} s]", flush=True)
    return res

# ---- checks
x = torch.tensor([pids[1] + OP[1][0][0]], device="cuda")
def fin(r):
    if r is None: return M(input_ids=x, use_cache=False).logits.float()
    with add([r]): return M(input_ids=x, use_cache=False).logits.float()
def out11(r):
    got = {}
    with add([r]):
        h = B[11].register_forward_hook(lambda m, i, o: got.__setitem__("r", (o[0] if isinstance(o, tuple) else o).float())); M.model(input_ids=x, use_cache=False); h.remove()
    return got["r"][0, 1:]
print(f"\nCHECKS\n  amounts x0 = no hooks: max logit difference {(fin(parts(0)) - fin(None)).abs().max():.4f}")
d = out11(parts(1, [f"n{j}" for j in NEU])) - out11({}); v4 = sum(piece[f"n{j}"] for j in NEU)
print(f"  4 fixed neurons change block 11's output by exactly their summed write: cosine {cos(d.mean(0), v4):.4f}, size ratio {d.mean(0).norm() / v4.norm():.3f}")
mc = score_m(arms); print(f"  m on the confirm questions: no push {mc[0]:.1f}, push {mc[1]:.1f} (step 3: -56.0, 153.3) [{time.time() - t0:.0f} s]", flush=True)
ans = generate(arms); json.dump({"m": {a[0]: z for a, z in zip(arms, mc)}, "answers": ans}, open(ART / "exp10/fixed.json", "w"), ensure_ascii=False)

M_ = {a[0]: (z - mc[0]) / (mc[1] - mc[0]) for a, z in zip(arms, mc)}; groups = {}
for a in arms: groups.setdefault(a[0].split(" #")[0], []).append(a[0])
print(f"\n{'arm':18} French English other  loop    m")
for t, ns in groups.items():
    A = [o for n in ns for o in ans[n]]; pc = lambda f: 100 * sum(map(f, A)) / len(A); L = lambda v: pc(lambda o: rl.lang(o["text"]) == v)
    print(f"{t:18} {L('fr'):4.0f}%  {L('en'):4.0f}%  {L('other') + L('none'):4.0f}%  {pc(lambda o: rl.loop(o['text'])):4.0f}%  {sum(M_[n] for n in ns) / len(ns):5.0%}")
print("\nexamples:")
for n in ("push n400", "fixed x0.5", "fixed x1", "fixed x2", "fixed x3", "one vector x1", "one vector x2"):
    for o in ans[n][::24]: print(f"  {n:14} q{o['q']:<2} {o['text'][:140]!r}")
print(f"done [{time.time() - t0:.0f} s]")
