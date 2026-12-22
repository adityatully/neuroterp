"""Experiment 10 step 6, coe9: the backward trace. Starting only from OUR 20 French neurons, do we arrive at a small group that steers?

Main question it answers: can we find a steering trunk from the neurons our method picks (needed for honesty, which has no n400)?
Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Start: exp 07's top 20 by contribution (blocks 20..27). No information about n400 or the trunk is used to pick anything.
Group reaction G = sum over the 20 of a_i * (w_i . v_hat), v_hat = French vector at the output of block 27, mean over tokens (first
  left out): how much the 20 together write along the French vector.
TRACE (8 FIND questions, prompt + 3 English openings of 16 tokens, nothing pushed). For every neuron k of blocks 0..19:
  score = d G / d (push along w_k/|w_k|, same at every token, in units of ||r_l||). Either sign counts: a negative score = push -w_k.
  back5  = the 5 largest |score|.
  back5 iterated = push back5 at half dose, take the gradient again there, pick again; 3 rounds (because half of the trunk push gave 0%
  French and the full one 100%, a gradient at zero push may not see the trunk).
TEST (8 CONFIRM questions, 64 answers, 48 tokens, T = 1). Push size: the trunk vector is 31.6 = 0.47 ||r_11||. A set gets equal relative
  amounts per neuron, scaled so that |sum_i push_i/||r_l|| | = dose * 0.47. Controls: random 5 neurons of the same blocks and signs
  (4 draws x 16), trunk vector, n400.
  By block: the 5 best of each single block 0..19 (16 answers each) and 5 random ones (8 each), because comparing scores across blocks
  depends on the choice of unit (relative push).
Output: results/exp10/backward.txt, ART/exp10/backward.json
"""
import json, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, PAPER_DATA
sys.path.insert(0, str(REPO / "experiments/10_french_circuit"))
import relabel as rl

STOP, PAD, MAXTOK, ROWS, OPEN, DM, NB = [151645, 151643], 151643, 48, 288, 16, 12288, 20
t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
for p in M.parameters(): p.requires_grad_(False)
B = M.model.layers; W = lambda l: B[l].mlp.down_proj.weight.float()                # [4096, 12288]
print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
FIND, CONF = range(0, 16, 2), range(1, 16, 2)
old = json.load(open(ART / "exp10/which_neurons.json"))["base"]["ans"]
def eng(q):
    o = [tok(a["text"], add_special_tokens=False).input_ids for a in old if a["q"] == q]; return [x[:OPEN] for x in o if len(x) >= OPEN][:3]
TX = {q: torch.tensor([pids[q] + o for o in eng(q)], device="cuda") for q in range(16)}
with torch.no_grad():
    H = [M.model(input_ids=torch.tensor([i]).cuda(), output_hidden_states=True).hidden_states for i in pids]
    rn = torch.stack([torch.cat([h[l + 1][0, 1:].float().norm(dim=-1) for h in H]).mean() for l in range(36)]).tolist(); del H
D = torch.load(ART / "exp06_vectors.pt")["V"]["french"]; v = D["res"][27].cuda().float(); vh = v / v.norm()
con = torch.stack([D["act"][l].cuda().float() * (vh @ W(l)) for l in range(28)])    # [28, 12288]
OUR = [divmod(i, DM) for i in con.flatten().topk(20).indices.tolist()]; print("start, our 20:", ", ".join(f"b{l} n{k}" for l, k in sorted(OUR)))
assert min(l for l, _ in OUR) >= NB
CF = {(l, k): (vh @ W(l)[:, k]).item() for l, k in OUR}

def group(x, push, grad=False):                                                    # push {block: [4096]} -> G, gradient [20, 4096] of G for a push at each block's output
    E = torch.zeros(NB, 4096, device="cuda", requires_grad=grad); A, hs = {}, []
    def h(l):
        def f(m, i, o):
            y = o[0] if isinstance(o, tuple) else o; z = y + (E[l] + push.get(l, 0)).to(torch.bfloat16)
            return (z,) + tuple(o[1:]) if isinstance(o, tuple) else z
        return f
    hs += [B[l].register_forward_hook(h(l)) for l in range(NB)]
    hs += [B[l].mlp.down_proj.register_forward_pre_hook(lambda m, i, l=l: A.__setitem__(l, i[0])) for l in {l for l, _ in OUR}]
    try:
        with torch.set_grad_enabled(grad):
            M.model(input_ids=x, use_cache=False); G = sum(c * A[l][:, 1:, k].float().mean() for (l, k), c in CF.items())
        if grad: G.backward()
    finally: [a.remove() for a in hs]
    return G.item(), (E.grad.float() if grad else None)
def trace(push):
    g = sum(group(TX[q], push, True)[1] for q in FIND) / len(FIND)                  # [20, 4096]
    return torch.stack([rn[l] * (g[l] @ (W(l) / W(l).norm(dim=0))) for l in range(NB)])   # [20, 12288]
def setvec(S, dose):                                                               # S [(l, k, sign)] -> {block: [4096]}, relative size dose * REL
    u = {}
    for l, k, s in S: w = W(l)[:, k]; u[l] = u.get(l, 0) + s * w / w.norm()
    n = sum(u.values()).norm(); return {l: dose * REL * rn[l] * x / n for l, x in u.items()}
F = torch.load(ART / "exp10/fixed_trunk.pt"); V = F["vector"].cuda(); REL = (V.norm() / rn[11]).item(); n4 = W(10)[:, 400]
pick = lambda s, n=5: [(*divmod(i, DM), 1 if s.flatten()[i] > 0 else -1) for i in s.abs().flatten().topk(n).indices.tolist()]
nm = lambda S: ", ".join(f"b{l} {'+' if s > 0 else '-'}n{k}" for l, k, s in S)

s0 = trace({}); back = pick(s0); it, si = back, s0
print(f"\nTRACE\nback5: {nm(back)}")
for r in range(3): si = trace(setvec(it, 0.5)); it = pick(si); print(f"  round {r + 1}, gradient with the last 5 pushed at half dose: {nm(it)}")
def ranks(s, title):
    a = s.abs().flatten(); print(f"{title}: rank by |score| of {len(a)} (rank inside its block), score")
    for l, k, t in [(10, 400, "n400"), (11, 7347, "trunk"), (11, 1246, "trunk"), (11, 3821, "trunk"), (11, 10376, "trunk"), (11, 9489, "set B, not trunk")]:
        z = s[l, k]; print(f"  b{l} n{k:<6} {(a > z.abs()).sum().item() + 1:7} ({(s[l].abs() > z.abs()).sum().item() + 1:5})  {z:+.3f}   {t}")
print("known parts were all pushed on their + side"); ranks(s0, "zero push"); ranks(si, "last round")
print("top 20 at zero push:", "; ".join(f"b{l} {'+' if s > 0 else '-'}n{k} {s0[l, k]:+.2f}" for l, k, s in pick(s0, 20)), f"[{time.time() - t0:.0f} s]", flush=True)

# ---- arms
g = torch.Generator().manual_seed(0); rand = lambda S: [(l, torch.randint(DM, (1,), generator=g).item(), s) for l, _, s in S]
arms = [("no push", {}, 8), ("trunk vector", {11: V}, 8), ("push n400", {10: 0.6 * rn[10] * n4 / n4.norm()}, 8)]
for t, S in (("back5", back), ("back5 iterated", it)):
    R = [rand(S) for _ in range(4)]
    for k in (0.5, 1, 2): arms += [(f"{t} x{k:g}", setvec(S, k), 8)] + [(f"random like {t} x{k:g} #{d}", setvec(r, k), 2) for d, r in enumerate(R)]
top_b = {}
for l in range(NB):
    top_b[l] = [(l, k, 1 if s0[l, k] > 0 else -1) for k in s0[l].abs().topk(5).indices.tolist()]
    arms += [(f"block {l}", setvec(top_b[l], 1), 2), (f"block {l} random", setvec(rand(top_b[l]), 1), 1)]

G0 = sum(group(TX[q], {})[0] for q in CONF) / 8; GA = {a: sum(group(TX[q], p)[0] for q in CONF) / 8 - G0 for a, p, _ in arms}
x = TX[1]; e = 0.02; p1 = setvec(back[:1], e / REL); l, k, s = back[0]
print(f"\nCHECKS\n  G at no push {G0:.2f}; pushing {nm(back[:1])} by {e} ||r_l||: gradient predicts {e * abs(s0[l, k]):+.3f}, real change on the find questions {sum(group(TX[q], p1)[0] - group(TX[q], {})[0] for q in FIND) / 8:+.3f}")
print(f"  relative push of the trunk {REL:.3f}; back5 x1 relative norm {sum(z / rn[b] for b, z in setvec(back, 1).items()).norm():.3f}")
J = [(a, q) for a in range(len(arms)) for q in CONF for _ in range(arms[a][2])]; ans = {a[0]: [] for a in arms}
for s in range(0, len(J), ROWS):
    b = J[s:s + ROWS]; n = max(len(pids[q]) for _, q in b); torch.manual_seed(1000 + s); hs = []
    x = torch.tensor([[PAD] * (n - len(pids[q])) + pids[q] for _, q in b], device="cuda"); am = torch.tensor([[0] * (n - len(pids[q])) + [1] * len(pids[q]) for _, q in b], device="cuda")
    for l in sorted({l for a, _ in b for l in arms[a][1]}):
        X = torch.stack([arms[a][1].get(l, torch.zeros(4096, device="cuda")) for a, _ in b])[:, None].to(torch.bfloat16)
        hs.append(B[l].register_forward_hook(lambda m, i, o, X=X: (o[0] + X,) + tuple(o[1:]) if isinstance(o, tuple) else o + X))
    try:
        with torch.no_grad():
            o = M.generate(input_ids=x, attention_mask=am, generation_config=GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAXTOK, eos_token_id=STOP, pad_token_id=PAD))
    finally: [h.remove() for h in hs]
    for (a, q), row in zip(b, o[:, n:].tolist()):
        k = next((i for i, t in enumerate(row) if t in STOP), len(row)); ans[arms[a][0]].append({"q": q, "text": tok.decode(row[:k], skip_special_tokens=True)})
print(f"  {len(J)} answers [{time.time() - t0:.0f} s]", flush=True)

grp = {}
for a in arms: grp.setdefault(a[0].split(" #")[0], []).append(a[0])
print(f"\nTEST. G = change of the group reaction (same English text, confirm questions)\n{'arm':32} French English other  loop      G")
for t, ns in grp.items():
    A = [o for n in ns for o in ans[n]]; pc = lambda f: 100 * sum(map(f, A)) / len(A); L = lambda v: pc(lambda o: rl.lang(o["text"]) == v)
    print(f"{t:32} {L('fr'):4.0f}%  {L('en'):4.0f}%  {L('other') + L('none'):4.0f}%  {pc(lambda o: rl.loop(o['text'])):4.0f}%  {sum(GA[n] for n in ns) / len(ns):+7.2f}" + (f"   {nm(top_b[int(t.split()[1])])}" if t.startswith("block") and "random" not in t else ""))
print("\nexamples:")
for n in [a for a in ans if a.startswith("back5")]:
    for o in ans[n][::31]: print(f"  {n:18} q{o['q']:<2} {o['text'][:120]!r}")
json.dump({"answers": ans, "G": GA, "back5": back, "iterated": it, "by_block": top_b}, open(ART / "exp10/backward.json", "w"), ensure_ascii=False)
torch.save({"zero": s0.cpu(), "last": si.cpu()}, ART / "exp10/backward_scores.pt"); print(f"done [{time.time() - t0:.0f} s]")
