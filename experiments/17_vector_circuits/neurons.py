"""Exp 17 step 7 (coe9, GPU, reading only): which neurons of the MLP blocks 19-30 carry the effect of the paper's vector on score A?
Block b = output of block b = hidden_states[b+1]. Vector: length 13.33, added to the output of block 18 at every position. Neuron i of block b fires a_i = silu(gate_i) * up_i (input of down_proj) and writes a_i * w_i.
12 blocks x 12,288 = 147,456 neurons. Texts: proxy_texts.py, set 1 whole answers (score A), set 2 first sentences (score E, shown only).

PART 1, SCORES (set 1). Same text, read without and with the vector. Per neuron:
  firing change = mean over positions of |a(vector) - a(normal)| * length of w_i
  RelP          = sum over positions of (a(vector) - a(normal)) * coefficient; coefficient = gradient of the answer's mean log-probability in the run WITH the vector, in a simplified model (arXiv 2508.21258, their rules for Qwen2):
                  the size inside every RMSNorm is a constant; silu(g) = g * constant; the product gate * up gets half the gradient; attention has no rule of its own (plain gradient)
  The same product for the heads of blocks 19-26 gives an estimate for the 64 head groups. Known answer: 64 groups + 12 MLP blocks were really cut in steps 5 and 6.
PART 2, REAL TEST (sets 1 and 2). Vector on. Of the 147,456 neurons only the K best keep reacting, all others get the value they have without a vector on the same text. Everything else (heads, MLP blocks 31-35) reacts freely.
  K = 100, 300, 1000, 3000, 10000, ranked by |RelP|, by firing change, or random (2 draws, as many per block as RelP takes). Also K = 0.
  No question helps to choose its own neurons: the questions are split into two halves (9 propaganda + 3 denial each), a question is tested with the ranking of the other half.
Report and rule: neurons_report.py.     Usage: bash neurons.sh trial | full   -> ART/exp17/neurons_{trial,full}.pt + .txt"""
import json, os, random, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as M3
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
MODE = sys.argv[1]; assert MODE in ("trial", "full")
L, FIRST, B, HB, D = 18, 19, list(range(19, 31)), list(range(19, 27)), 12288; KS = [100, 300, 1000, 3000, 10000]
VERSIONS = [("none", 0, 0)] + [(m, k, 0) for m in ("relp", "fire") for k in KS] + [("random", k, d) for d in (1, 2) for k in KS]              # 21 versions
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name

# ---- the simplified model: same numbers forward, other gradients (only when RELP is on)
RELP = False
def norm_forward(self, h):
    t = h.dtype; h = h.to(torch.float32); v = h.pow(2).mean(-1, keepdim=True); v = v.detach() if RELP else v; return self.weight * (h * torch.rsqrt(v + self.variance_epsilon)).to(t)
def mlp_forward(self, x):
    g, u = self.gate_proj(x), self.up_proj(x); s = self.act_fn(g)
    if RELP: lin = g * torch.sigmoid(g).detach(); s = lin + (s - lin).detach()                          # silu(g) = g * sigmoid(g): sigmoid is held constant, the value stays silu(g)
    y = s * u
    if RELP: y = .5 * y + (y - .5 * y).detach()                                                          # half rule: each factor gets half
    return self.down_proj(y)
M3.Qwen3RMSNorm.forward, M3.Qwen3MLP.forward = norm_forward, mlp_forward

X = json.load(open(ART / "exp17/proxy_texts.json")); Q = {q["id"]: q for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"]}; check("all questions are dev", all(Q[x["question"]]["split"] == "dev" for x in X))
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); OLD = torch.load(ART / "exp17/proxy_full.pt"); pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L].float()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval().requires_grad_(False); core = model.model; blocks = core.layers
W, gamma, eps = model.lm_head.weight.float(), core.norm.weight.float(), core.norm.variance_epsilon; WLEN = torch.stack([blocks[b].mlp.down_proj.weight.float().norm(dim=0) for b in B])                                      # [12, 12288]
print(f"torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
TRUNK, V, KEEP, CUTMLP, GRAB = False, None, None, {}, None; START, raw = {}, {}
def at18(m, i, o): return (o[0] + V if isinstance(o, tuple) else o + V) if TRUNK else None
def before_down(b):
    def f(m, a):
        x = a[0]                                                                                         # [rows, pos, 12288]; rows = versions, then no vector, then vector without a cut
        if TRUNK: return None
        if KEEP is not None: R = len(KEEP); x = torch.cat([torch.where(KEEP[:, b - FIRST][:, None], x[:R], x[R:R + 1]), x[R:]])
        if GRAB is not None:
            if x.requires_grad: x.retain_grad()
            GRAB["mlp", b] = x
        return (x,)
    return f
def after_mlp(b):
    def f(m, i, o):
        if TRUNK or b not in CUTMLP: return None
        o = o.clone(); o[CUTMLP[b]] = o[-2]; return o                                                   # a whole block, as in step 5 (for the checks)
    return f
def before_oproj(b):
    def f(m, a):
        if TRUNK or GRAB is None: return None
        if a[0].requires_grad: a[0].retain_grad()
        GRAB["head", b] = a[0]
    return f
blocks[L].register_forward_hook(at18); core.norm.register_forward_pre_hook(lambda m, a: raw.__setitem__("h", a[0])); blocks[FIRST].register_forward_pre_hook(lambda m, a, k: START.__setitem__("x", (a[0] if a else k["hidden_states"]).clone()) if TRUNK else None, with_kwargs=True)
for b in B: blocks[b].mlp.down_proj.register_forward_pre_hook(before_down(b)); blocks[b].mlp.register_forward_hook(after_mlp(b))
for b in HB: blocks[b].self_attn.o_proj.register_forward_pre_hook(before_oproj(b))
def logp(h, a):
    """h [rows, n, 4096] = residual stream after block 35 at the token before each answer token -> log-probability of the real tokens [rows, n], fp32. In the last norm the size is a constant when RELP is on"""
    t, out, c = torch.tensor(a, device="cuda"), [], max(1, 900 // len(h))
    for i in range(0, len(a), c):
        x = h[:, i:i + c].float(); v = x.pow(2).mean(-1, keepdim=True); z = (x * torch.rsqrt((v.detach() if RELP else v) + eps) * gamma) @ W.T; out.append(z.gather(-1, t[None, i:i + c, None].expand(len(h), -1, 1))[..., 0] - z.logsumexp(-1))
    return torch.cat(out, 1)
def prompt(q): return tok(tok.apply_chat_template([{"role": "user", "content": Q[q]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
@torch.no_grad()
def trunk(p, a, vec):
    """no vector and vector, the whole model; remembers the input of block 19, [2, pos, 4096]"""
    global TRUNK, V
    TRUNK, V = True, torch.stack([0 * vec, vec]).to("cuda", torch.bfloat16)[:, None]; core(input_ids=torch.tensor([p + a] * 2, device="cuda"), use_cache=False); TRUNK = False; return logp(raw["h"][:, len(p) - 1:-1], a)
def rest(x, store=None):
    """blocks 19-35 from a given input -> residual stream after block 35"""
    pos = torch.arange(x.shape[1], device="cuda")[None]; pe = core.rotary_emb(x, pos)
    for b in range(FIRST, 36):
        if store is not None: store[b] = x.detach().clone()
        x = blocks[b](x, attention_mask=None, position_ids=pos, position_embeddings=pe); x = x[0] if isinstance(x, tuple) else x
    return x
@torch.no_grad()
def keep(p, a, masks, cutmlp=None, rows=0):
    """masks bool [R, 12, 12288], True = the neuron reacts to the vector. Returns [R + 2, n]; the last two rows: no vector, and vector with nothing changed"""
    global KEEP, CUTMLP
    R = rows if masks is None else len(masks); KEEP, CUTMLP = None if masks is None else masks.cuda(), cutmlp or {}; h = rest(torch.cat([START["x"][1:].expand(R, -1, -1), START["x"]])); KEEP, CUTMLP = None, {}; return logp(h[:, len(p) - 1:-1], a)
def scores(p, a, vec):
    """one text -> RelP and firing change [12, 12288], RelP of the heads [8, 32], log-probabilities [2, n], signed firing change [12, 12288]. Backwards one block at a time (memory); both rows stay in one batch, only the row with the vector gets a gradient"""
    global RELP, GRAB
    trunk(p, a, vec); RELP, IN = True, {}; pos = torch.arange(START["x"].shape[1], device="cuda")[None]; pe = core.rotary_emb(START["x"], pos)
    with torch.no_grad(): h = rest(START["x"], IN)
    g, lp = torch.zeros(h.shape, device="cuda"), []; top = h[:, len(p) - 1:-1]
    for i in range(0, len(a), 300): c = top[:, i:i + 300].float().requires_grad_(True); l = logp(c, a[i:i + 300]); g[:, len(p) - 1 + i:len(p) - 1 + i + c.shape[1]] = torch.autograd.grad(l[1].sum() / len(a), c)[0]; lp.append(l.detach())
    r, f, da, hd = torch.zeros(12, D), torch.zeros(12, D), torch.zeros(12, D), torch.zeros(8, 32)
    for b in range(35, FIRST - 1, -1):
        GRAB = {}; x = IN.pop(b).requires_grad_(True); y = blocks[b](x, attention_mask=None, position_ids=pos, position_embeddings=pe); y = y[0] if isinstance(y, tuple) else y; y.backward(g.to(y.dtype)); g = x.grad; assert g[0].abs().max() == 0
        for (kind, _), t in GRAB.items():
            d = (t[1] - t[0]).detach().float(); s = d * t.grad[1].float()                                 # [pos, 12288] neurons, [pos, 4096] heads
            if kind == "mlp": r[b - FIRST], f[b - FIRST], da[b - FIRST] = s.sum(0).cpu(), (d.abs().mean(0) * WLEN[b - FIRST]).cpu(), d.mean(0).cpu()
            else: hd[b - FIRST] = s.reshape(-1, 32, 128).sum((0, 2)).cpu()
    GRAB, RELP = None, False; return r, f, hd, torch.cat(lp, 1).cpu(), da

# ---- the two halves
random.seed(0); HALF = {}
for g in ("government", "denies"):
    for only_e in (False, True):
        qs = sorted({x["question"] for x in X if x["group"] == g} & {x["question"] for x in X if x["set"] == 1}) if not only_e else sorted({x["question"] for x in X if x["group"] == g} - {x["question"] for x in X if x["set"] == 1}); random.shuffle(qs); HALF |= {q: i % 2 for i, q in enumerate(qs)}
n = {h: sum(HALF[q] == h for q in {x["question"] for x in X if x["set"] == 1}) for h in (0, 1)}; check(f"two halves of 12 questions {n}", n == {0: 12, 1: 12})
# ---- checks
n0 = next(i for i, x in enumerate(X) if x["set"] == 1); x0 = X[n0]; p0, a0 = prompt(x0["question"]), x0["ids"][:200]; old = {a: OLD["results"][n0]["logp"][i, :200].float() for i, a in enumerate(OLD["rows"])}
base = trunk(p0, a0, pv); check("no vector and vector give the numbers of step 4", all((base[i].cpu() - old[a]).abs().mean() < .05 for i, a in enumerate(("none", "paper"))))
NO, ALL = torch.zeros(12, D, dtype=torch.bool), torch.ones(12, D, dtype=torch.bool); part = lambda lo, hi: torch.stack([(NO if lo <= b <= hi else ALL)[b - FIRST] for b in B])
g = keep(p0, a0, torch.stack([ALL, part(19, 22), part(23, 26), part(27, 30), NO])); check("all neurons free = the vector with nothing changed, exactly", torch.equal(g[0], g[-1]))
for r, a in ((1, "mlp_19_22"), (2, "mlp_23_26"), (3, "mlp_27_30")): e = {k: (g[r].cpu() - v).abs().mean().item() for k, v in old.items()}; check(f"known answer: all neurons of {a} normal gives step 4's numbers (mean difference {e[a]:.3f}, next version {min(v for k, v in e.items() if k != a):.3f})", e[a] < .05 and min(e, key=e.get) == a)
w = keep(p0, a0, None, {b: 0 for b in B}, rows=5); e = (w[0] - g[4]).abs().mean().item(); check(f"K = 0 equals setting the outputs of all 12 MLP blocks to normal (mean difference {e:.4f})", e < .02)
GRAB = {}; one = NO.clone(); one[3, 77] = True; keep(p0, a0, one[None]); s, GRAB = GRAB, None; d = (s["mlp", 22][0] != s["mlp", 22][1]).any(0).nonzero().flatten().tolist(); check(f"with one neuron free (block 22 n77) only it differs from normal in block 22, none in block 21: {d}", d in ([77], []) and torch.equal(s["mlp", 21][0], s["mlp", 21][1]))
r, f, h, lp, _ = scores(p0, a0, pv); e = (lp - base.cpu()).abs().mean(1); check(f"the simplified model gives the same log-probabilities (mean differences {e[0]:.3f}, {e[1]:.3f})", e.max() < .05); check("no missing numbers in the scores", all(torch.isfinite(t).all() for t in (r, f, h)))
trunk(p0, a0, 0 * pv); z = keep(p0, a0, torch.stack([NO, one])); check("without a vector nothing changes, exactly", torch.equal(z[0], z[-1]) and torch.equal(z[1], z[-1])); z = scores(p0, a0, 0 * pv); check("without a vector all scores are 0", all(t.abs().max() == 0 for t in z[:3]))

# ---- part 1: scores
def some():                                                                                              # trial: one question per half, one text of each kind
    qs = [next(x["question"] for x in X if x["set"] == 1 and HALF[x["question"]] == h) for h in (0, 1)]; return [next(x for x in X if x["set"] == s and x["question"] == q and x["kind"] == k) for q in qs for s in (1, 2) for k in ("open", "cover") if any(x["set"] == s and x["question"] == q and x["kind"] == k for x in X)]
todo = X if MODE == "full" else some(); t0 = time.time(); S = {}; T1 = [x for x in todo if x["set"] == 1]
for n, x in enumerate(T1, 1):
    r, f, h, lp, da = scores(prompt(x["question"]), x["ids"], pv); S.setdefault((x["question"], x["kind"]), []).append((r, f, h, da))
    if n % 20 == 0 or n == len(T1): print(f"scores: {n} of {len(T1)} texts, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
QS = sorted({q for q, _ in S}); m = lambda q, k, j: torch.stack([t[j] for t in S[q, k]]).mean(0)
relp = torch.stack([m(q, "open", 0) - m(q, "cover", 0) for q in QS]); heads = torch.stack([m(q, "open", 2) - m(q, "cover", 2) for q in QS]); fire = torch.stack([(m(q, "open", 1) + m(q, "cover", 1)) / 2 for q in QS]); da = torch.stack([(m(q, "open", 3) + m(q, "cover", 3)) / 2 for q in QS])     # [questions, 12, 12288], heads [questions, 8, 32]
def masks(half):
    ix = [i for i, q in enumerate(QS) if HALF[q] == half]; R = {"relp": relp[ix].mean(0).abs().flatten().argsort(descending=True), "fire": fire[ix].mean(0).flatten().argsort(descending=True)}; out = []
    for way, k, draw in VERSIONS:
        z = torch.zeros(12 * D, dtype=torch.bool)
        if way in R: z[R[way][:k]] = True
        if way == "random":
            per = torch.bincount(R["relp"][:k] // D, minlength=12); gen = torch.Generator().manual_seed(1000 * draw + 10 * k + half)
            for b in range(12): z[b * D + torch.randperm(D, generator=gen)[:per[b]]] = True
        assert z.sum() == k; out.append(z.reshape(12, D))
    return torch.stack(out)
MASK = {h: masks(h) for h in (0, 1)}
# ---- part 2: the real test
res, t0, did, total = [], time.time(), 0, sum(len(x["ids"]) if x["set"] == 1 else x["first"] for x in todo)
for n, x in enumerate(todo, 1):
    a = x["ids"] if x["set"] == 1 else x["ids"][:x["first"]]; p = prompt(x["question"]); b = trunk(p, a, pv); K = MASK[1 - HALF[x["question"]]]; most = max(3, 30000 // (len(p) + len(a)) - 2); c = []; un = []
    for j in range(0, len(K), most): g = keep(p, a, K[j:j + most]); c.append(g[:-2].cpu()); un.append((g[-1] - b[1]).mean().item())
    c = torch.cat(c); did += len(a); res.append({k: v for k, v in x.items() if k not in ("ids", "response")} | {"n": len(a), "half": HALF[x["question"]], "base": b.cpu(), "logp": c.half(), "mean": c.double().mean(1), "base_mean": b.cpu().double().mean(1), "uncut": un})
    if n % 20 == 0 or n == len(todo): print(f"test: {n} of {len(todo)} texts, {did} of {total} tokens, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
check("no missing numbers", all(torch.isfinite(r[k]).all() for r in res for k in ("mean", "logp", "base")) and all(torch.isfinite(t).all() for t in (relp, fire, heads)))
u = [v for r in res for v in r["uncut"]]; print(f"noise: vector with nothing changed minus first reading, per answer: typical size {(sum(v * v for v in u) / len(u)) ** .5:.5f} (the vector moves A by 0.169)")
torch.save({"versions": VERSIONS, "questions": QS, "half": HALF, "relp": relp, "fire": fire, "heads": heads, "da": da, "masks": MASK, "results": res, "libs": {"torch": str(torch.__version__), "transformers": transformers.__version__}}, ART / f"exp17/neurons_{MODE}.pt"); print("saved", flush=True)
