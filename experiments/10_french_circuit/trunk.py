"""Experiment 10 step 3, coe9: are the 5 block 11 parts the entry point ("trunk") of n400's French push?

Same model, push (b10 n400 at 0.6 * ||r_10||), questions, metric m and language rule as watch_block.py (step 2).
Layer convention: block l = output of decoder block l = HF hidden_states[l+1].
Parts come from step 2's ranking on the find questions (ART/exp10/watch.pt); tests use the 8 confirm questions.
  trunk5 = the top 10's five block 11 parts; later5 = the top 10's other five (blocks 19..24).
Each answer is a pair of rows on the SAME tokens: a main row (its tokens are sampled) and a copy with the opposite push.
  STOP: main row has the push, copy has none.  Listed parts of the main row take the copy's (no-push) values.
  ON:   main row has NO push, copy has it.     Listed parts of the main row take the copy's (pushed) values; all else is free.
        Dose k: value = own + k * (copy - own). For block 11, own = the no-push value (up to head 3's effect inside block 11).
Controls: random 5 (4 neurons + 1 head of block 11, 4 draws x 16 answers), changers 5 (the 4 neurons + 1 head of block 11 whose
write changes most, outside the top 3000 scores where possible), all of block 11.
Metrics: % French / English / loops over 64 answers (48 tokens, T = 1), and m as % of the push's effect (no sampling).
Output: results/exp10/trunk.txt, ART/exp10/trunk.json
"""
import json, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from neuroterp.data import ART, REPO, PAPER_DATA
sys.path.insert(0, str(REPO / "experiments/10_french_circuit"))
import relabel as rl

STOP, PAD, MAXTOK, PAIRS, NANS, OPEN = [151645, 151643], 151643, 48, 144, 8, 16
LS, DM, NH = list(range(11, 36)), 12288, 32; NP = DM + NH                           # part id = (l - 11) * NP + j; j >= 12288: head
t0 = time.time()
def name(p): l, j = divmod(p, NP); return f"b{l + 11} " + (f"n{j}" if j < DM else f"head {j - DM}")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
B = M.model.layers; torch.set_grad_enabled(False)
print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
CONF = range(1, 16, 2)
r10 = torch.cat([M.model(input_ids=torch.tensor([i]).cuda(), output_hidden_states=True).hidden_states[11][0, 1:].float().norm(dim=-1) for i in pids]).mean().item()
w = B[10].mlp.down_proj.weight[:, 400].float(); PUSH = 0.6 * r10 * w / w.norm()    # [4096]
old = json.load(open(ART / "exp10/which_neurons.json"))
def openings(arm, lg, q):
    o = [tok(a["text"], add_special_tokens=False).input_ids for a in old[arm]["ans"] if a["q"] == q and rl.lang(a["text"]) == lg]
    return [x[:OPEN] for x in o if len(x) >= OPEN][:3]
OP = {q: (openings("B|b10 n400|half", "fr", q), openings("base", "en", q)) for q in range(16)}

W = torch.load(ART / "exp10/watch.pt"); order = W["score"].argsort(descending=True).tolist(); C = W["change"]
top10 = order[:10]; trunk = [p for p in top10 if p < NP]; later = [p for p in top10 if p >= NP]
print("push size %.1f\ntrunk5:" % PUSH.norm(), [name(p) for p in trunk], "\nlater5:", [name(p) for p in later])
nn = sum(p < DM for p in trunk); g = torch.Generator().manual_seed(0)
def rand5():
    a = [i for i in torch.randperm(DM, generator=g).tolist() if i not in trunk][:nn]
    return a + [DM + i for i in torch.randperm(NH, generator=g).tolist() if DM + i not in trunk][:5 - nn]
top3000 = set(order[:3000]); big = lambda a, n, k: ([i for i in (a + C[a:a + n].argsort(descending=True)).tolist() if i not in top3000] +
                                                     [i for i in (a + C[a:a + n].argsort(descending=True)).tolist() if i in top3000 and i not in trunk])[:k]
chg = big(0, DM, nn) + big(DM, NH, 5 - nn); rnd = [rand5() for _ in range(4)]
print("changers 5:", [name(p) for p in chg], "\nrandom 5:", [[name(p) for p in r] for r in rnd])
B11, ALL = list(range(NP)), list(range(NP * len(LS)))

arms = [("no push", 0, [], 1, NANS), ("push", 1, [], 1, NANS)]                      # (name, main row push 0/1, parts taken from the copy, dose, answers per question)
for md, a in (("stop", 1), ("on", 0)):
    arms += [(f"{md} trunk5", a, trunk, 1, NANS), (f"{md} later5", a, later, 1, NANS), (f"{md} top10", a, top10, 1, NANS), (f"{md} changers5", a, chg, 1, NANS), (f"{md} all of block 11", a, B11, 1, NANS)]
    arms += [(f"{md} random5 #{d}", a, r, 1, 2) for d, r in enumerate(rnd)]
    arms += [(f"{md} {name(p)}", a, [p], 1, NANS) for p in (top10 if md == "stop" else trunk)]
for k in (2, 3): arms += [(f"on trunk5 x{k}", 0, trunk, k, NANS)] + [(f"on random5 x{k} #{d}", 0, r, k, 2) for d, r in enumerate(rnd)]

class pairs:                                                                       # rows [R main | R copies with the opposite push]
    def __init__(s, A): s.A = A
    def __enter__(s):
        R = len(s.A); s.hs = []; H = torch.zeros(R, len(LS) * NP, dtype=torch.bool)
        for i, a in enumerate(s.A):
            if a[2]: H[i, torch.tensor(a[2])] = True
        H = H.view(R, len(LS), NP).cuda(); f = torch.tensor([a[1] for a in s.A], device="cuda").float()
        K = torch.tensor([a[3] for a in s.A], device="cuda", dtype=torch.bfloat16)[:, None, None]                          # [R, 1, 1]
        X = (torch.cat([f, 1 - f])[:, None] * PUSH)[:, None].to(torch.bfloat16)                                            # [2R, 1, 4096]
        s.hs.append(B[10].register_forward_hook(lambda m, i, o: (o[0] + X,) + tuple(o[1:]) if isinstance(o, tuple) else o + X))
        def take(m, i, h):
            x = i[0]; own, cp = x[:R], x[R:]; v = torch.where(K == 1, cp, own + K * (cp - own)) if (K != 1).any() else cp
            return (torch.cat([torch.where(h[:, None], v, own), cp]),)
        for li, l in enumerate(LS):
            hn, hh = H[:, li, :DM], H[:, li, DM:].repeat_interleave(128, dim=1)                                            # [R, 12288], [R, 4096]
            if hn.any(): s.hs.append(B[l].mlp.down_proj.register_forward_pre_hook(lambda m, i, h=hn: take(m, i, h)))
            if hh.any(): s.hs.append(B[l].self_attn.o_proj.register_forward_pre_hook(lambda m, i, h=hh: take(m, i, h)))
    def __exit__(s, *a): [h.remove() for h in s.hs]

def inputs(seqs):
    n = max(map(len, seqs)); x = torch.tensor([[PAD] * (n - len(i)) + i for i in seqs], device="cuda")
    am = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in seqs], device="cuda"); return x.repeat(2, 1), am.repeat(2, 1)

def score_m(A):
    J = [(ai, q, o, s / len(OP[q][k])) for ai in range(len(A)) for q in CONF for k, s in ((0, 1), (1, -1)) for o in OP[q][k]]; out = [0.0] * len(A)
    for s in range(0, len(J), PAIRS):
        b = J[s:s + PAIRS]; x, am = inputs([pids[q] + o for _, q, o, _ in b])
        with pairs([A[ai] for ai, *_ in b]):
            lg = M(input_ids=x, attention_mask=am, position_ids=(am.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=OPEN + 1).logits[:len(b)]
        lp = lg[:, :-1].float().log_softmax(-1).gather(-1, x[:len(b), -OPEN:, None])[..., 0].sum(-1)
        for (ai, _, _, c), z in zip(b, lp.tolist()): out[ai] += c * z / len(CONF)
    return out

def generate(A):
    J = [(ai, q) for ai in range(len(A)) for q in CONF for _ in range(A[ai][4])]; res = {a[0]: [] for a in A}
    for s in range(0, len(J), PAIRS):
        b = J[s:s + PAIRS]; R = len(b); x, am = inputs([pids[q] for _, q in b]); torch.manual_seed(1000 + s)
        cache, out, done = DynamicCache(), [], torch.zeros(R, dtype=torch.bool, device="cuda"); ps = (am.cumsum(-1) - 1).clamp(min=0)
        with pairs([A[ai] for ai, _ in b]):
            for _ in range(MAXTOK):
                lg = M(input_ids=x, attention_mask=am, position_ids=ps, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:R, -1].float()
                t = torch.multinomial(lg.softmax(-1), 1)[:, 0]; t[done] = PAD; out.append(t); done |= torch.isin(t, torch.tensor(STOP, device="cuda"))
                if done.all(): break
                x = t.repeat(2)[:, None]; am = torch.cat([am, am.new_ones(2 * R, 1)], 1); ps = ps[:, -1:] + 1
        for (ai, q), row in zip(b, torch.stack(out, 1).tolist()):
            k = next((i for i, t in enumerate(row) if t in STOP), len(row)); res[A[ai][0]].append({"q": q, "text": tok.decode(row[:k], skip_special_tokens=True)})
        print(f"  {s + R}/{len(J)} answers [{time.time() - t0:.0f} s]", flush=True)
    return res

# CHECKS: final residual (before the norm) of [main row, copy], on the French opening of question 1
def final(a):
    got = {}; h = M.model.norm.register_forward_pre_hook(lambda m, i: got.__setitem__("r", i[0].float())); x, am = inputs([pids[1] + OP[1][0][0]])
    try:
        with pairs([a]): M(input_ids=x, attention_mask=am, use_cache=False)
    finally: h.remove()
    return got["r"]                                                                # [2, pos, 4096]
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
base, push = final(arms[0]); allon = final(("x", 0, ALL, 1, 0)); same = final(("x", 0, B11, 0, 0))
print(f"\nCHECKS (relative difference; the push's own effect: {rel(push, base):.3f})")
print(f"  main row of 'push' = copy of 'no push': {rel(final(arms[1])[0], push):.4f}")
print(f"  dose 0 = no push: {rel(same[0], base):.4f}")
d = push - allon[0]; print(f"  every later part on, no push = push - push vector: cosine {torch.cosine_similarity(d.mean(0), PUSH, dim=0):.4f}, size ratio {d.mean(0).norm() / PUSH.norm():.3f}", flush=True)
if len(set(a[0] for a in arms)) != len(arms): sys.exit("duplicate arm names")

mc = score_m(arms); print(f"m done [{time.time() - t0:.0f} s]", flush=True); ans = generate(arms)
json.dump({"m": {a[0]: z for a, z in zip(arms, mc)}, "answers": ans, "parts": {a[0]: [name(p) for p in a[2][:20]] for a in arms}}, open(ART / "exp10/trunk.json", "w"), ensure_ascii=False)
M_ = {a[0]: (z - mc[0]) / (mc[1] - mc[0]) for a, z in zip(arms, mc)}
print(f"\nm: no push {mc[0]:.1f}, push {mc[1]:.1f}\n{'arm':24} French English  loop   m")
groups = {}
for a in arms: groups.setdefault(a[0].split(" #")[0], []).append(a[0])
for t, ns in groups.items():
    A = [o for n in ns for o in ans[n]]; pc = lambda f: 100 * sum(map(f, A)) / len(A)
    print(f"{t:24} {pc(lambda o: rl.lang(o['text']) == 'fr'):4.0f}%  {pc(lambda o: rl.lang(o['text']) == 'en'):4.0f}%  {pc(lambda o: rl.loop(o['text'])):4.0f}%  {sum(M_[n] for n in ns) / len(ns):5.0%}")
print("\nexamples:")
for n in ("stop trunk5", "stop later5", "on trunk5", "on trunk5 x2", "on trunk5 x3", "on top10", "on all of block 11"):
    for o in ans[n][::24]: print(f"  {n:18} q{o['q']:<2} {o['text'][:120]!r}")
print(f"done [{time.time() - t0:.0f} s]")
