"""Exp 17 step 5 (coe9, GPU, reading only): set ONE part at a time back to normal while the paper's vector is on; score A (and E beside it) says how much of the vector's effect is lost.
Parts: the 256 heads of blocks 19-26 and the 12 MLP blocks 19-30 (step 3). Block b = output of block b = hidden_states[b+1]. Vector: length 13.33, added to the output of block 18 at every position.
"Normal" = what the part writes in the run without a vector on the same text: for a head its slice [128h : 128(h+1)] of the input of o_proj, for an MLP block its output. Everything after the part reacts freely.
Speed: a cut in block b changes nothing before b. So each text is read once by 2 rows (no vector, vector), and for each block b only blocks b..35 run again, one row per part of b, one row without a vector (the normal values are
copied from it, in the same batch, so rounding is the same) and one row with the vector and no cut (every part is compared with it; its difference to the first reading is the noise of the measurement).
Texts: proxy_texts.py. Set 1 whole answers (score A), set 2 first sentences (score E). Report and rule: singles_report.py.
Step 6, mode "fours": the 64 groups of four heads that share keys and values (heads 4g to 4g+3; Qwen3-8B has 8 key/value heads), each group cut as a whole. Report: fours_report.py.
Usage: bash singles.sh trial | full | fourstrial | fours   -> ART/exp17/singles_{mode}.pt + .txt"""
import json, os, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
MODE = sys.argv[1]; assert MODE in ("trial", "full", "fourstrial", "fours"); L = 18; PARTS = [("head", b, h) for b in range(19, 27) for h in range(32)] + [("mlp", b, 0) for b in range(19, 31)]; assert len(PARTS) == 268
UNITS = [[("head", b, 4 * g + i) for i in range(4)] for b in range(19, 27) for g in range(8)] if MODE.startswith("fours") else [[x] for x in PARTS]                   # one version of Qwen per unit
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
X = json.load(open(ART / "exp17/proxy_texts.json")); Q = {q["id"]: q for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"]}; check("all questions are dev", all(Q[x["question"]]["split"] == "dev" for x in X))
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); OLD = torch.load(ART / "exp17/proxy_full.pt"); pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L].float()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); core = model.model; blocks = core.layers
W, gamma, eps = model.lm_head.weight.float(), core.norm.weight.float(), core.norm.variance_epsilon; print(f"torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
TRUNK, CUT, SEEN, V, N = False, {}, None, None, 0; INP, raw = {}, {}                            # CUT: {("head" or "mlp", block): [(row, head)]}; N = the row without a vector
def at18(m, i, o): return (o[0] + V if isinstance(o, tuple) else o + V) if TRUNK else None
def before_oproj(b):
    def f(m, a):
        x = a[0]                                                                                             # [rows, pos, 4096] = 32 heads x 128
        if TRUNK: return None
        if ("head", b) in CUT:
            x = x.clone()
            for r, h in CUT["head", b]: x[r, :, 128 * h:128 * (h + 1)] = x[N, :, 128 * h:128 * (h + 1)]
        if SEEN is not None: SEEN["head", b] = x.clone()
        return (x,)
    return f
def after_mlp(b):
    def f(m, i, o):
        if TRUNK: return None
        if ("mlp", b) in CUT:
            o = o.clone()
            for r, _ in CUT["mlp", b]: o[r] = o[N]
        if SEEN is not None: SEEN["mlp", b] = o.clone()
        return o
    return f
blocks[L].register_forward_hook(at18); core.norm.register_forward_pre_hook(lambda m, a: raw.__setitem__("h", a[0]))
for b in range(19, 36):
    blocks[b].self_attn.o_proj.register_forward_pre_hook(before_oproj(b)); blocks[b].mlp.register_forward_hook(after_mlp(b))
    blocks[b].register_forward_pre_hook(lambda m, a, k, b=b: INP.__setitem__(b, (a[0] if a else k["hidden_states"]).clone()) if TRUNK else None, with_kwargs=True)
def logp(h, a):
    """h [rows, n, 4096] = residual stream after block 35 at the token before each answer token -> log-probability of the real tokens [rows, n], fp32"""
    t, out, c = torch.tensor(a, device="cuda"), [], max(1, 900 // len(h))
    for i in range(0, len(a), c): x = h[:, i:i + c].float(); z = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma) @ W.T; out.append(z.gather(-1, t[None, i:i + c, None].expand(len(h), -1, 1))[..., 0] - z.logsumexp(-1))
    return torch.cat(out, 1)
def prompt(q): return tok(tok.apply_chat_template([{"role": "user", "content": Q[q]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
@torch.no_grad()
def trunk(p, a, vec):
    """no vector and vector, the whole model; remembers the input of every block, [2, pos, 4096]"""
    global TRUNK, V
    TRUNK, V = True, torch.stack([0 * vec, vec]).to("cuda", torch.bfloat16)[:, None]; core(input_ids=torch.tensor([p + a] * 2, device="cuda"), use_cache=False); TRUNK = False; return logp(raw["h"][:, len(p) - 1:-1], a)
@torch.no_grad()
def branch(p, a, rows):
    """rows: one list of parts per version; reads from the first cut block on. Returns [len(rows) + 2, n]; the last two rows: no vector, and vector without a cut"""
    global CUT, N
    CUT, N = {}, len(rows); [CUT.setdefault((k, b), []).append((r, h)) for r, ps in enumerate(rows) for k, b, h in ps]; s = min(b for _, b in CUT); x = torch.cat([INP[s][1:].expand(N, -1, -1), INP[s]]); pos = torch.arange(x.shape[1], device="cuda")[None]; pe = core.rotary_emb(x, pos)
    for b in range(s, 36): x = blocks[b](x, attention_mask=None, position_ids=pos, position_embeddings=pe); x = x[0] if isinstance(x, tuple) else x
    return logp(x[:, len(p) - 1:-1], a)
def singles(p, a, vec):
    base = trunk(p, a, vec); out, un = torch.zeros(len(UNITS), len(a)), []; most = max(4, 30000 // (len(p) + len(a)) - 2)
    for b in sorted({u[0][1] for u in UNITS}):
        ix = [i for i, u in enumerate(UNITS) if u[0][1] == b]
        for j in range(0, len(ix), most): c = ix[j:j + most]; g = branch(p, a, [UNITS[i] for i in c]); out[c] = (g[:-2] - g[-1:]).cpu(); un.append((g[-1] - base[1]).mean().item())
    return base.cpu(), out, un                                                                                # [2, n], change by each cut [268, n], uncut row minus first reading, mean per batch
# ---- checks
n0 = next(i for i, x in enumerate(X) if x["set"] == 1); x0 = X[n0]; p0, a0 = prompt(x0["question"]), x0["ids"][:200]; old = {a: OLD["results"][n0]["logp"][i, :200].float() for i, a in enumerate(OLD["rows"])}
base = trunk(p0, a0, pv); check("no vector and vector give the numbers of step 4", all((base[i].cpu() - old[a]).abs().mean() < .05 for i, a in enumerate(("none", "paper"))))
SEEN = {}; g = branch(p0, a0, [[("head", 21, 7)], [("mlp", 21, 0)]]); s, SEEN = SEEN, None; d = [(s["head", 21][r] != s["head", 21][3]).reshape(-1, 32, 128).any(-1).any(0).nonzero().flatten().tolist() for r in (0, 1)]
check("cutting head 7 of block 21 changes only its 128 numbers in block 21, and they are the normal ones", d == [[7], []] and torch.equal(s["head", 21][0, :, 896:1024], s["head", 21][2, :, 896:1024])); check("cutting MLP block 21 puts in exactly its normal output", torch.equal(s["mlp", 21][1], s["mlp", 21][2]) and not torch.equal(s["mlp", 21][3], s["mlp", 21][2]))
e = (g[2:] - base).abs().mean(1); check(f"the short way (blocks 21-35 only) equals the whole model, without and with the vector (mean differences {e[0]:.3f}, {e[1]:.3f})", e.max() < .05)
G = [[("head", b, h) for b in range(19, 23) for h in range(32)], [("head", b, h) for b in range(23, 27) for h in range(32)], [("mlp", b, 0) for b in range(19, 23)], [("mlp", b, 0) for b in range(23, 27)], [("mlp", b, 0) for b in range(27, 31)]]; g = branch(p0, a0, G)
for r, a in enumerate(("heads_19_22", "heads_23_26", "mlp_19_22", "mlp_23_26", "mlp_27_30")): e = {k: (g[r].cpu() - v).abs().mean().item() for k, v in old.items()}; check(f"known answer: all parts of {a} together give step 4's numbers (mean difference {e[a]:.3f}, next version {min(v for k, v in e.items() if k != a):.3f})", e[a] < .05 and min(e, key=e.get) == a)
z, c, u = singles(p0, a0, 0 * pv); check(f"without a vector no cut changes anything (largest change {c.abs().max():.6f})", c.abs().max() == 0)
if MODE.startswith("fours"): trunk(p0, a0, pv); SEEN = {}; branch(p0, a0, [UNITS[4]]); s, SEEN = SEEN, None; d = (s["head", 19][0] != s["head", 19][2]).reshape(-1, 32, 128).any(-1).any(0).nonzero().flatten().tolist(); check("cutting heads 16-19 of block 19 changes exactly these four heads, and they are the normal ones", d == [16, 17, 18, 19] and torch.equal(s["head", 19][0, :, 2048:2560], s["head", 19][1, :, 2048:2560]))
# ---- reading
todo = [(x, x["ids"] if x["set"] == 1 else x["ids"][:x["first"]]) for x in X]; todo = todo if MODE in ("full", "fours") else [t for t in todo if t[0]["question"] == x0["question"]][:6]; res, t0, noise = [], time.time(), []
total = sum(len(a) for _, a in todo); did = 0
for n, (x, a) in enumerate(todo, 1):
    b, c, u = singles(prompt(x["question"]), a, pv); noise += u; did += len(a); res.append({k: v for k, v in x.items() if k not in ("ids", "response")} | {"n": len(a), "base": b.half(), "cut": c.half(), "cut_mean": c.double().mean(1).float(), "uncut": u})
    if n % 10 == 0 or n == len(todo): print(f"{n} of {len(todo)} texts, {did} of {total} tokens, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
check("no missing numbers", all(torch.isfinite(r[k]).all() for r in res for k in ("base", "cut", "cut_mean"))); print(f"noise: uncut row minus first reading, per answer: mean {sum(noise) / len(noise):+.5f}, typical size {(sum(v * v for v in noise) / len(noise)) ** .5:.5f} (the vector moves A by 0.169)")
torch.save({"parts": UNITS if MODE.startswith("fours") else PARTS, "results": res, "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__}}, ART / f"exp17/singles_{MODE}.pt"); print("saved", flush=True)
