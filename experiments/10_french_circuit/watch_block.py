"""Experiment 10 step 2, coe9: which later parts turn the push of b10 n400 into French?

Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Push: 0.6 * ||r_10|| * w/|w| of b10 n400, added to the output of block 10 at every position ("half" in step 1: 100% French).
Parts: every MLP neuron (a_i = input of down_proj, 12288 per block) and every attention head (z_h = 128 numbers of the
input of o_proj, 32 per block) in blocks 11..35: 25 * (12288 + 32) = 308,000 parts.

WATCH (8 find questions = even indices). For each question, 3 French openings (step 1 answers under this push) and 3 English
ones (step 1 answers without a push), 16 tokens each. m = log P(French openings) - log P(English openings), mean over openings.
On the SAME tokens, with and without the push:
  change_i[pos] = a_i(push) - a_i(no push)
  score_i       = sum over positions of change_i[pos] * dm/da_i[pos]      (heads: dot product over the 128 numbers)
The gradient is averaged over 5 push sizes (0.1, 0.3, 0.5, 0.7, 0.9 of the push). Positive score = the change favours French.
All positions count (prompt and opening), because blocking also acts at all positions.
Same for 3 random block 10 neurons with the same push size.

BLOCK (8 confirm questions = odd indices). Each answer runs as a pair of rows on the same tokens: one with the push, one copy
without. A held part of the pushed row takes the copy's value at every position. The pushed row's token is fed to both.
Arms, K in 10, 30, 100, 300, 1000, 3000:
  hold top K       the K best scores are held                                   (needed?)
  only top K       everything in blocks 11..35 EXCEPT the top K is held         (enough?)
  hold / only random K    same number of random parts from the same blocks and kinds (2 draws)
  hold changers K  same number per block and kind: the parts whose write changes most, outside the top 3000 scores
  hold all         only the direct path of the push to the output is left
Metrics: % French (relabel.py) over 8 answers per question, 48 tokens, T = 1; and "m kept" = (m_arm - m_base) /
(m_push - m_base) on the confirm questions' own openings (no sampling).
Output: results/exp10/watch_block.txt, ART/exp10/watch_block.json (answers), ART/exp10/watch.pt (scores, changes).
"""
import json, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from neuroterp.data import ART, REPO, PAPER_DATA
sys.path.insert(0, str(REPO / "experiments/10_french_circuit"))
import relabel as rl

STOP, PAD, MAXTOK, PAIRS, NANS = [151645, 151643], 151643, 48, 144, 8
LS, DM, NH, OPEN = list(range(11, 36)), 12288, 32, 16                              # watched blocks; parts per block = 12288 + 32
KS, FR = (10, 30, 100, 300, 1000, 3000), (0.1, 0.3, 0.5, 0.7, 0.9)
NP = DM + NH                                                                       # part id = (l - 11) * NP + j, j >= 12288: head j - 12288
t0 = time.time()
def say(*a): print(*a, f"[{time.time() - t0:.0f} s]", flush=True)
def name(p): l, j = divmod(p, NP); return f"b{l + 11} " + (f"n{j}" if j < DM else f"head {j - DM}")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
for p in M.parameters(): p.requires_grad_(False)
B = M.model.layers
print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
P = max(map(len, pids)); FIND, CONF = range(0, 16, 2), range(1, 16, 2)
with torch.no_grad():
    r10 = torch.cat([M.model(input_ids=torch.tensor([i]).cuda(), output_hidden_states=True).hidden_states[11][0, 1:].float().norm(dim=-1) for i in pids]).mean().item()
unit = lambda k: (lambda w: w / w.norm())(B[10].mlp.down_proj.weight[:, k].float())  # [4096]
PUSH = 0.6 * r10 * unit(400)                                                       # [4096]
print(f"||r_10|| = {r10:.1f}, push size {PUSH.norm():.1f}")

old = json.load(open(ART / "exp10/which_neurons.json"))
def openings(arm, lg, q):                                                          # 3 openings of 16 tokens in language lg
    o = [tok(a["text"], add_special_tokens=False).input_ids for a in old[arm]["ans"] if a["q"] == q and rl.lang(a["text"]) == lg]
    return [x[:OPEN] for x in o if len(x) >= OPEN][:3]
OP = {q: (openings("B|b10 n400|half", "fr", q), openings("base", "en", q)) for q in range(16)}
print("openings per question (French, English):", [(len(f), len(e)) for f, e in OP.values()])


# ---------------------------------------------------------------- WATCH
def opening_logp(lg, x):                                                           # lg [rows, pos, vocab], x [rows, pos] -> [rows]
    lp = lg[:, -OPEN - 1:-1].float().log_softmax(-1); return lp.gather(-1, x[:, -OPEN:, None])[..., 0].sum(-1)

def watch(push, quests):
    S, C = torch.zeros(len(LS), NP, device="cuda"), torch.zeros(len(LS), NP, device="cuda")  # score, mean |change of write|
    lens = torch.zeros(3, device="cuda")                                           # m_push - m_base, path integral, count
    wn = torch.stack([B[l].mlp.down_proj.weight.float().norm(dim=0) for l in LS])  # [25, 12288] |w_i|
    last = torch.zeros(len(LS), DM, device="cuda")                                 # mean change at the last prompt token
    for q in quests:
        f, e = OP[q]; x = torch.tensor([pids[q] + o for o in f + e], device="cuda")  # [rows, pos], no padding inside a question
        sg = torch.tensor([1 / len(f)] * len(f) + [-1 / len(e)] * len(e), device="cuda"); np_ = len(pids[q])
        def run(frac, grad):
            A, Z, leaf, hs = {}, {}, {}, []
            def h10(m, i, o):
                r = (o[0] if isinstance(o, tuple) else o) + (frac * push).to(torch.bfloat16)
                if grad: r = r.detach().requires_grad_(True); leaf["r"] = r
                return (r,) + tuple(o[1:]) if isinstance(o, tuple) else r
            def keep(D, l):
                def h(m, i):
                    D[l] = i[0]
                    if grad: i[0].retain_grad()
                return h
            hs.append(B[10].register_forward_hook(h10))
            for l in LS:
                hs += [B[l].mlp.down_proj.register_forward_pre_hook(keep(A, l)), B[l].self_attn.o_proj.register_forward_pre_hook(keep(Z, l))]
            try:
                with torch.set_grad_enabled(grad):
                    m = (sg * opening_logp(M(input_ids=x, use_cache=False).logits, x)).sum()
                if grad: m.backward()
            finally: [h.remove() for h in hs]
            return m.item(), A, Z, leaf
        m0, A0, Z0, _ = run(0.0, False); m1, A1, Z1, _ = run(1.0, False)
        dA = {l: A1[l].float() - A0[l].float() for l in LS}                        # [rows, pos, 12288]
        dZ = {l: (Z1[l].float() - Z0[l].float()).unflatten(-1, (NH, 128)) for l in LS}   # [rows, pos, 32, 128]
        for fr in FR:
            _, A, Z, leaf = run(fr, True); lens[1] += (leaf["r"].grad.float() @ push).sum() / len(FR)
            for i, l in enumerate(LS):
                S[i, :DM] += (dA[l] * A[l].grad.float()).sum((0, 1)) / len(FR)
                S[i, DM:] += (dZ[l] * Z[l].grad.float().unflatten(-1, (NH, 128))).sum((0, 1, 3)) / len(FR)
        for i, l in enumerate(LS):
            C[i, :DM] += dA[l].abs().mean((0, 1)) * wn[i]; last[i] += dA[l][:, np_ - 1].mean(0)
            O = B[l].self_attn.o_proj.weight.float().unflatten(1, (NH, 128))       # [4096, 32, 128]
            C[i, DM:] += torch.einsum("dhk,rphk->rphd", O, dZ[l]).norm(dim=-1).mean((0, 1))
        lens[0] += m1 - m0; lens[2] += 1
    n = lens[2]; return S.flatten().cpu() / n.cpu(), C.flatten().cpu() / n.cpu(), (last / n).cpu(), (lens[:2] / n).tolist()

S, C, LAST, (dm, integ) = watch(PUSH, FIND)
say(f"CHECK path integral of the push: {integ:.1f} vs true m_push - m_base = {dm:.1f} (find questions)")
g = torch.Generator().manual_seed(0); RN = [k for k in torch.randint(DM, (4,), generator=g).tolist() if k != 400][:3]
RW = [watch(0.6 * r10 * unit(k), FIND) for k in RN]; say("watch done")
order = S.argsort(descending=True).tolist(); rank = {p: i + 1 for i, p in enumerate(order)}
torch.save({"score": S, "change": C, "last_change": LAST, "random": {k: (r[0], r[1]) for k, r in zip(RN, RW)}, "layout": "part = (l-11)*12320 + j; j>=12288 head"}, ART / "exp10/watch.pt")

print(f"\nWATCH. Random pushes b10 {['n%d' % k for k in RN]}: m change {[round(r[3][0], 1) for r in RW]} (n400: {dm:.1f})")
print("K, how many are heads, share of all positive score, overlap with each random push's own top K, positive score there relative to n400's:")
pos = S.clamp(min=0).sum()
for K in KS:
    T = order[:K]; ov = [len(set(T) & set(r[0].topk(K).indices.tolist())) for r in RW]
    print(f"  {K:5}  heads {sum(p % NP >= DM for p in T):3}  share {S[T].sum() / pos:4.0%}  overlap {ov}  score ratio {[round((r[0][T].sum() / S[T].sum()).item(), 2) for r in RW]}")
print("top 300 by block:", {l: sum(p // NP + 11 == l for p in order[:300]) for l in LS})
print("top 40 (score; change at the last prompt token):")
for p in order[:40]:
    l, j = divmod(p, NP); print(f"  {rank[p]:3} {name(p):13} {S[p]:+6.2f}" + (f"  {LAST[l, j]:+6.2f}" if j < DM else ""))
print("strongest against French:", ", ".join(f"{name(p)} {S[p]:+.2f}" for p in order[::-1][:10]))
D = torch.load(ART / "exp06_vectors.pt")["V"]["french"]; v = D["res"][27]; vh = v / v.norm()
con = torch.stack([D["act"][l] * (vh @ B[l].mlp.down_proj.weight.float().cpu()) for l in range(28)])
print("rank here of the step 1 neurons (score; change at the last prompt token):")
known = [(l, k, "ours") for l, k in (divmod(i, DM) for i in con.flatten().topk(20).indices.tolist())] + \
        [(n["block"], n["neuron"], "B") for n in json.load(open(REPO / "results/exp09/french_sets.json"))["B"]]
for l, k, s in known:
    if l >= 11: p = (l - 11) * NP + k; print(f"  {s:4} b{l} n{k:<6} rank {rank[p]:6}  {S[p]:+6.2f}  {LAST[l - 11, k]:+6.2f}")


# ---------------------------------------------------------------- BLOCK
ALL = torch.ones(len(LS) * NP, dtype=torch.bool)
def mask(T): m = torch.zeros(len(LS) * NP, dtype=torch.bool); m[torch.tensor(T)] = True; return m
def like(T, seed, by=None, ban=()):                                                # same count per (block, kind): random, or largest `by`
    g = torch.Generator().manual_seed(seed); out = []; cnt = {}; no = set(T) | set(ban)
    for p in T: l, j = divmod(p, NP); cnt[(l, j >= DM)] = cnt.get((l, j >= DM), 0) + 1
    for (l, h), n in cnt.items():
        a = l * NP + (DM if h else 0); N = NH if h else DM
        o = torch.randperm(N, generator=g) if by is None else by[a:a + N].argsort(descending=True)
        c = [a + i for i in o.tolist() if a + i not in no]
        if len(c) < n: c += [a + i for i in o.tolist() if a + i in no and a + i not in T] # few heads per block
        out += c[:n]
    return out
arms = [("no push", 0.0, ~ALL, NANS), ("push", 1.0, ~ALL, NANS), ("hold all", 1.0, ALL, NANS)]   # (name, push factor, held parts, answers per question)
for K in KS:
    T = order[:K]; R = [like(T, 10 * K + d) for d in range(2)]; Ch = like(T, 0, by=C, ban=order[:3000])
    arms += [(f"hold top {K}", 1.0, mask(T), NANS), (f"only top {K}", 1.0, ~mask(T), NANS)]
    arms += [(f"hold random {K} #{d}", 1.0, mask(R[d]), NANS // 2) for d in range(2)] + [(f"only random {K} #{d}", 1.0, ~mask(R[d]), NANS // 2) for d in range(2)]
    arms += [(f"hold changers {K}", 1.0, mask(Ch), NANS)]
    if len(R[0]) < K or len(Ch) < K: print(f"note: K {K}: random has {len(R[0])}, changers {len(Ch)} parts (not enough heads in a block)")
SING = [(f"hold only {name(p)}", 1.0, mask([p]), 0) for p in order[:12]]            # single parts, m only

class pairs:                                                                       # hooks for rows [R pushed | R unpushed copies]
    def __init__(s, A): s.A = A
    def __enter__(s):
        R = len(s.A); H = torch.stack([a[2] for a in s.A]).view(R, len(LS), NP).cuda(); s.hs = []
        X = torch.cat([torch.stack([a[1] * PUSH for a in s.A]), torch.zeros(R, 4096, device="cuda")])[:, None].to(torch.bfloat16)  # [2R, 1, 4096]
        s.hs.append(B[10].register_forward_hook(lambda m, i, o: (o[0] + X,) + tuple(o[1:]) if isinstance(o, tuple) else o + X))
        def nh(m, i, h): x = i[0]; return (torch.cat([torch.where(h[:, None], x[R:], x[:R]), x[R:]]),)                      # h [R, 12288]
        for li, l in enumerate(LS):
            hn, hh = H[:, li, :DM], H[:, li, DM:].repeat_interleave(128, dim=1)                                             # [R, 12288], [R, 4096]
            if hn.any(): s.hs.append(B[l].mlp.down_proj.register_forward_pre_hook(lambda m, i, h=hn: nh(m, i, h)))
            if hh.any(): s.hs.append(B[l].self_attn.o_proj.register_forward_pre_hook(lambda m, i, h=hh: nh(m, i, h)))
    def __exit__(s, *a): [h.remove() for h in s.hs]

def inputs(seqs):
    n = max(map(len, seqs)); x = torch.tensor([[PAD] * (n - len(i)) + i for i in seqs], device="cuda")
    am = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in seqs], device="cuda"); return x.repeat(2, 1), am.repeat(2, 1)

@torch.no_grad()
def score_m(A, quests):                                                            # -> {arm: m averaged over questions}
    J = [(ai, q, o, s / len(OP[q][k])) for ai in range(len(A)) for q in quests for k, s in ((0, 1), (1, -1)) for o in OP[q][k]]
    out = [0.0] * len(A)
    for s in range(0, len(J), PAIRS):
        b = J[s:s + PAIRS]; x, am = inputs([pids[q] + o for _, q, o, _ in b])
        with pairs([A[ai] for ai, *_ in b]):
            lg = M(input_ids=x, attention_mask=am, position_ids=(am.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=OPEN + 1).logits[:len(b)]
        for (ai, _, _, w), z in zip(b, opening_logp(lg, x[:len(b)]).tolist()): out[ai] += w * z / len(quests)
    return out

@torch.no_grad()
def generate(A, quests):
    J = [(ai, q) for ai in range(len(A)) for q in quests for _ in range(A[ai][3])]; res = {a[0]: [] for a in A}
    for s in range(0, len(J), PAIRS):
        b = J[s:s + PAIRS]; R = len(b); x, am = inputs([[PAD] * 0 + pids[q] for _, q in b]); torch.manual_seed(1000 + s)
        cache, out, done = DynamicCache(), [], torch.zeros(R, dtype=torch.bool, device="cuda"); ps = (am.cumsum(-1) - 1).clamp(min=0)
        with pairs([A[ai] for ai, _ in b]):
            for _ in range(MAXTOK):
                lg = M(input_ids=x, attention_mask=am, position_ids=ps, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:R, -1].float()
                t = torch.multinomial(lg.softmax(-1), 1)[:, 0]; t[done] = PAD; out.append(t); done |= torch.isin(t, torch.tensor(STOP, device="cuda"))
                if done.all(): break
                x = t.repeat(2)[:, None]; am = torch.cat([am, am.new_ones(2 * R, 1)], 1); ps = ps[:, -1:] + 1
        for (ai, q), row in zip(b, torch.stack(out, 1).tolist()):
            k = next((i for i, t in enumerate(row) if t in STOP), len(row)); res[A[ai][0]].append({"q": q, "text": tok.decode(row[:k], skip_special_tokens=True)})
        say(f"  {s + R}/{len(J)} answers")
    return res

# checks: exact identities of the pair machinery, on the French opening of question 1
@torch.no_grad()
def final(a, plain=None):                                                          # final residual before the norm, of the pushed row
    seq = pids[1] + OP[1][0][0]; got = {}
    h = M.model.norm.register_forward_pre_hook(lambda m, i: got.__setitem__("r", i[0].float()))
    try:
        if plain is not None:
            h2 = B[10].register_forward_hook(lambda m, i, o: (o[0] + (plain * PUSH).to(torch.bfloat16),) + tuple(o[1:]) if isinstance(o, tuple) else o + (plain * PUSH).to(torch.bfloat16))
            try: M(input_ids=torch.tensor([seq, seq], device="cuda"), use_cache=False)
            finally: h2.remove()
        else:
            x, am = inputs([seq])
            with pairs([a]): M(input_ids=x, attention_mask=am, use_cache=False)
    finally: h.remove()
    return got["r"][0]                                                             # [pos, 4096]
f0, f1 = final(None, 0.0), final(None, 1.0); rel = lambda a, b: ((a - b).norm() / b.norm()).item()
print("\nCHECKS (final residual, relative difference; size of the push's own effect for scale: %.3f)" % rel(f1, f0))
print(f"  push, nothing held  = plain push : {rel(final(arms[1]), f1):.4f}")
print(f"  no push, all held   = no push    : {rel(final(('x', 0.0, ALL, 0)), f0):.4f}")
d = final(arms[2]) - f0; print(f"  push, all held      = no push + push vector: cosine {torch.cosine_similarity(d.mean(0), PUSH, dim=0):.4f}, size ratio {d.mean(0).norm() / PUSH.norm():.3f}")

mc = score_m(arms, CONF); mf = score_m(arms[:2] + SING, FIND); say("m done")
print("\nholding ONE part, find questions: true drop of m vs its score")
for a, z, p in zip(SING, mf[2:], order): print(f"  {name(p):13} drop {mf[1] - z:+6.2f}   score {S[p]:+6.2f}")
if "--quick" in sys.argv: sys.exit()
ans = generate(arms, CONF)
json.dump({"m_confirm": {a[0]: z for a, z in zip(arms, mc)}, "answers": ans, "top3000": [[name(p), S[p].item()] for p in order[:3000]]},
          open(ART / "exp10/watch_block.json", "w"), ensure_ascii=False)

fr = lambda A: f"{100 * sum(rl.lang(o['text']) == 'fr' for o in A) / len(A):4.0f}%"
en = lambda A: f"{100 * sum(rl.lang(o['text']) == 'en' for o in A) / len(A):4.0f}%"
lo = lambda A: f"{100 * sum(rl.loop(o['text']) for o in A) / len(A):3.0f}%"
M_ = {a[0]: (z - mc[0]) / (mc[1] - mc[0]) for a, z in zip(arms, mc)}
print(f"\nBLOCK, confirm questions. m: no push {mc[0]:.1f}, push {mc[1]:.1f}.\n{'arm':22} French English  loop  m kept")
def line(t, ns): A = [o for n in ns for o in ans[n]]; print(f"{t:22} {fr(A)}  {en(A)}  {lo(A)}  {sum(M_[n] for n in ns) / len(ns):5.0%}")
for n in ("no push", "push", "hold all"): line(n, [n])
for h in ("hold top", "hold random", "hold changers", "only top", "only random"):
    print()
    for K in KS: line(f"{h} {K}", [f"{h} {K} #{d}" for d in range(2)] if "random" in h else [f"{h} {K}"])
print("\nexamples:")
for n in ("push", "hold all", "hold top 300", "only top 300", "hold top 3000", "only top 3000"):
    for o in ans[n][:64:32]: print(f"  {n:14} q{o['q']:<2} {o['text'][:110]!r}")
say("done")
