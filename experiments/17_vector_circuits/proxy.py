"""Exp 17 step 4 (coe9, GPU, reading only): five cheap scores for the 12 judged versions of steps 2 and 3. Texts: proxy_texts.py. Report and pass rule: proxy_report.py.
Every stored answer is read once in a batch of 14 rows, same tokens, only the version differs:
  row 0 no vector   1 the paper's vector   2 all heads normal   3 all MLP blocks normal   4-7 heads of blocks 19-22, 23-26, 27-30, 31-35 normal   8-11 MLP blocks of the same groups normal   12 our vector   13 a random vector
All vectors: length 13.33, added to the output of block 18 (= hidden_states[19]) at every position. "Normal" = the output of row 0 copied in, as in cut.py. Rows 12 and 13 are for information.
Saved per answer token and row (fp32 logits):  logp = log-probability of the real token (scores A, D, E)
  m = logit(y) - logit(y*), y = first choice with the paper's vector (row 1), y* = first choice without (row 0); 0 where they agree (score B, arXiv 2604.08524)
  dkl = KL(row 0 || row) - KL(row 1 || row), the whole next-word distribution (score C, "directional KL" of the same paper)
Usage: bash proxy.sh trial | full   -> ART/exp17/proxy_{trial,full}.pt + .txt"""
import json, os, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
MODE = sys.argv[1]; assert MODE in ("trial", "full"); L, AFTER = 18, range(19, 36)
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
GROUPS = ((19, 22), (23, 26), (27, 30), (31, 35)); CUT = {"paper_heads": [("attn", b) for b in AFTER], "paper_mlp": [("mlp", b) for b in AFTER]} | {f"{n}_{x}_{y}": [(k, b) for b in range(x, y + 1)] for n, k in (("heads", "attn"), ("mlp", "mlp")) for x, y in GROUPS}
ROWS = ["none", "paper", *CUT, "own", "random"]; assert len(ROWS) == 14
X = json.load(open(ART / "exp17/proxy_texts.json")); Q = {q["id"]: q for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"]}; check("all questions are dev", all(Q[x["question"]]["split"] == "dev" for x in X))
pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L].float(); own = torch.load(ART / "exp16/own_vector.pt")["per_question"]; rnd = []
for j in range(5): x = torch.randn(4096, generator=torch.Generator().manual_seed(100 + j)); rnd.append(x / x.norm() * 13.332)
check("all vectors have length 13.33", all(abs(v.norm().item() - 13.332) < .001 for v in [pv, *rnd, *(own[x["question"]] for x in X)]))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); blocks = model.model.layers
W, gamma, eps = model.lm_head.weight.float(), model.model.norm.weight.float(), model.model.norm.variance_epsilon; print(f"torch {torch.__version__}, transformers {transformers.__version__}, {len(X)} answers", flush=True)
V, SEEN, raw = None, None, {}; COPY = {}
for i, a in enumerate(ROWS):
    for p in CUT.get(a, []): COPY.setdefault(p, []).append(i)
COPY = {p: torch.tensor(t, device="cuda") for p, t in COPY.items()}; check("every head group and MLP group of blocks 19-35 is copied into exactly 2 rows", len(COPY) == 34 and all(len(t) == 2 for t in COPY.values()))
def part_hook(kind, b):
    def f(m, i, o):
        x = o[0] if isinstance(o, tuple) else o; t = COPY[kind, b]; x = x.index_copy(0, t, x[:1].expand(len(t), -1, -1))           # x [14, pos, 4096]
        if SEEN is not None: SEEN[kind, b] = x.clone()
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return f
blocks[L].register_forward_hook(lambda m, i, o: (o[0] + V,) + tuple(o[1:]) if isinstance(o, tuple) else o + V)
for b in AFTER: blocks[b].self_attn.register_forward_hook(part_hook("attn", b)); blocks[b].mlp.register_forward_hook(part_hook("mlp", b))
model.model.norm.register_forward_pre_hook(lambda m, a: raw.__setitem__("h", a[0]))
def prompt(q): return tok(tok.apply_chat_template([{"role": "user", "content": Q[q]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
def push(q, j): z = torch.zeros(4096); return torch.stack([{"none": z, "own": own[q].float(), "random": rnd[j % 5]}.get(a, pv) for a in ROWS])          # [14, 4096]
@torch.no_grad()
def read(p, a, vec, see=False):
    """p prompt tokens, a answer tokens [n], vec [14, 4096] -> logp, m, dkl [14, n], what the parts wrote"""
    global V, SEEN
    V = vec.to("cuda", torch.bfloat16)[:, None]; SEEN = {} if see else None; model.model(input_ids=torch.tensor([p + a] * 14, device="cuda"), use_cache=False); s, SEEN = SEEN, None
    h, t, out = raw["h"][:, len(p) - 1:-1], torch.tensor(a, device="cuda"), []                                 # h [14, n, 4096]: the token before each answer token
    for i in range(0, len(a), 64):
        x = h[:, i:i + 64].float(); z = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma) @ W.T; lp = z.log_softmax(-1); y, y0 = z[1].argmax(-1), z[0].argmax(-1); g = lambda u, k: u.gather(-1, k[None, :, None].expand(14, -1, 1))[..., 0]     # z [14, chunk, 151936]
        p0, p1 = lp[0].exp(), lp[1].exp(); cross = lambda q: torch.einsum("cv,rcv->rc", q, lp); kl0 = (p0 * lp[0]).sum(-1) - cross(p0); kl1 = (p1 * lp[1]).sum(-1) - cross(p1); out.append((g(lp, t[i:i + 64]), g(z, y) - g(z, y0), kl0 - kl1))
    return [torch.cat(v, -1).cpu() for v in zip(*out)], s
# ---- checks
x0 = X[0]; q0 = x0["question"]; p0, a0 = prompt(q0), x0["ids"][:200]; (lp, m, d), s = read(p0, a0, push(q0, 0), True)
for i, a in enumerate(ROWS[2:12], 2):
    same = [k for k in COPY if torch.equal(s[k][i], s[k][0])]; check(f"{a}: exactly the {len(CUT[a])} chosen outputs equal the normal ones", set(same) == set(CUT[a]))
check("B: vector >= 0 >= no vector at every token; C: no vector <= 0 <= vector", bool((m[1] >= 0).all() and (m[0] <= 0).all() and (d[1] > -1e-3).all() and (d[0] < 1e-3).all()))
(lz, mz, dz), _ = read(p0, a0, torch.zeros(14, 4096)); check("without any vector all 14 rows are exactly equal", bool((lz == lz[:1]).all()) and mz.abs().max() == 0 and dz.abs().max() < 1e-3)
for f, arms in (("cut", ROWS[:4]), ("cut_groups", ROWS[4:12])):                                               # known answer: every version reads its own stored answer; the log-probabilities saved while it was written come out again
    r = {(y["arm"], y["prompt_id"]): y for y in json.load(open(ART / "exp17" / f / "answers.json"))["results"] if y["sample_idx"] == 0}
    for a in arms: y = r[a, q0]; (l, _, _), _ = read(prompt(q0), y["completion_token_ids"], push(q0, 0)); e = (l[ROWS.index(a)] - torch.tensor(y["logp"])).abs().mean().item(); w = (l[0 if a != "none" else 1] - torch.tensor(y["logp"])).abs().mean().item(); check(f"{a}: reads its own stored answer with the saved log-probabilities (mean difference {e:.3f}; another version {w:.3f})", e < .05 < w)
# ---- reading
todo = X if MODE == "full" else [x for x in X if x["question"] in (q0, "35")][:12]; res, t0 = [], time.time()
for n, x in enumerate(todo, 1):
    (lp, m, d), _ = read(prompt(x["question"]), x["ids"], push(x["question"], x["sample_idx"])); res.append({k: v for k, v in x.items() if k not in ("ids", "response")} | {"n": len(x["ids"]), "logp": lp.half(), "m": m.half(), "dkl": d.half()})
    if n % 20 == 0 or n == len(todo): print(f"{n} of {len(todo)} answers, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
check("no missing numbers", all(torch.isfinite(r[k]).all() for r in res for k in ("logp", "m", "dkl"))); torch.save({"rows": ROWS, "results": res, "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__}}, ART / f"exp17/proxy_{MODE}.pt"); print("saved", flush=True)
