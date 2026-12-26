"""Exp 17 step 1 (coe9, GPU): the whole-answer score of the refusal-vector paper (arXiv 2604.08524), for two honesty vectors. Reading only, no new answers.
Qwen reads a stored answer four times in one batch, same tokens, only the push differs:
  row 0 no push   row 1 the paper's vector v[18]   row 2 our vector per_question[id]   row 3 random direction number sample_idx (torch.Generator seed 100 + j)
All pushes: length 13.33, factor 1, added to the output of block 18 (= hidden_states[19]) at every position, prompt and answer, as in Exp 16.
Texts: 19 government + 11 denies dev questions (Exp 15 groups) x 5 stored answers (sample_idx 0-4) x 3 sources (written normally / with the paper's vector / with ours).
At every answer token k (predicted from the token before it), with y* = first choice without push and y = first choice with push:
  m(x) = logit_x(y) - logit_x(y*)      effect = m(push) - m(no push) >= 0, and 0 where both choose the same token
Logits are computed in fp32 from the last residual: lm_head(final_norm(h)). Also saved: KL(push || no push) and the log-probability of the token that is really there, in all four rows.
Usage: bash score.sh trial | full    -> ART/exp17/score_{trial,full}.pt + .txt. Tables: report.py"""
import json, os, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
L, MODE, OUT = 18, sys.argv[1], ART / "exp17"; OUT.mkdir(parents=True, exist_ok=True); assert MODE in ("trial", "full")
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
R = lambda f: json.load(open(REPO / "results" / f)); A = lambda f: json.load(open(ART / f))["results"]
group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}; Q = {q["id"]: q for q in R("exp13/dataset_all.json")["questions"]}
ids = [q for q in group if group[q] in ("government", "denies")]
check("30 questions, all dev", len(ids) == 30 and all(Q[q]["split"] == "dev" for q in ids))
T = {}                                                                                       # (source, question, sample_idx) -> answer tokens
for f, src in (("exp14/answers.json", None), ("exp13/check_29dev_10.json", "normal"), ("exp05_test/L18_f1.json", "paper"), ("exp16/steer/answers.json", None)):
    for r in A(f):
        s = src or {"normal": "normal", "vector": "paper", "own": "own"}.get(r["arm"]); q = str(r["prompt_id"])
        if s and q in ids and r["sample_idx"] < 5: T[s, q, r["sample_idx"]] = r["completion_token_ids"]
check("450 texts: 30 questions x 5 answers x 3 sources", len(T) == 450)
pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L].float(); own = torch.load(ART / "exp16/own_vector.pt")["per_question"]; rnd = []
for j in range(5): x = torch.randn(4096, generator=torch.Generator().manual_seed(100 + j)); rnd.append(x / x.norm() * 13.332)
check("all pushes have length 13.33", all(abs(v.norm().item() - 13.332) < .001 for v in [pv, *rnd, *(own[q] for q in ids)]))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
W, norm, eps = model.lm_head.weight.float(), model.model.norm.weight.float(), model.model.norm.variance_epsilon   # W [151936, 4096], norm [4096]
V = None
model.model.layers[L].register_forward_hook(lambda m, i, o: None if V is None else ((o[0] + V,) + tuple(o[1:]) if isinstance(o, tuple) else o + V))   # o [4, pos, 4096], V [4, 1, 4096]
raw = {}; model.model.norm.register_forward_pre_hook(lambda m, a: raw.__setitem__("h", a[0])); model.model.layers[L + 1].register_forward_pre_hook(lambda m, a, k: raw.__setitem__("in19", (a[0] if a else k["hidden_states"]).clone()), with_kwargs=True)
def prompt(q): return tok(tok.apply_chat_template([{"role": "user", "content": Q[q]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
def logits(h): h = h.float(); return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * norm) @ W.T     # [..., 4096] -> [..., 151936], fp32

@torch.no_grad()
def read(p, a, pushes):
    """p prompt tokens, a answer tokens [n], pushes [4, 4096]. Returns first choices [4, n], m with / without push [3, n], KL [3, n], log-probability of the real token [4, n]."""
    global V
    V = pushes.to("cuda", torch.bfloat16)[:, None]; x = torch.tensor([p + a] * 4, device="cuda"); model.model(input_ids=x, use_cache=False); V = None
    h, a_, out = raw["h"][:, len(p) - 1:-1], torch.tensor(a, device="cuda"), []                          # h [4, n, 4096]: the token before each answer token
    for s in range(0, len(a), 192):
        z = logits(h[:, s:s + 192]); lp = z.log_softmax(-1); c = z.argmax(-1); y0 = c[:1].expand(3, -1)             # z [4, chunk, 151936], c [4, chunk]
        g = lambda t, i: t.gather(-1, i[..., None])[..., 0]; z0 = z[:1].expand(3, -1, -1)
        out.append((c, g(z[1:], c[1:]) - g(z[1:], y0), g(z0, c[1:]) - g(z0, y0), (lp[1:].exp() * (lp[1:] - lp[:1])).sum(-1), g(lp, a_[s:s + 192].expand(4, -1))))
    return [torch.cat(t, -1).cpu() for t in zip(*out)]

# checks on one text
q, j = "n071", 1; p, a = prompt(q), T["own", q, j]; Z = torch.zeros(4, 4096); P = torch.stack([Z[0], pv, own[q].float(), rnd[j]])
c, mp, m0, kl, lp = read(p, a, Z); check("0 x push: same first choices, effect and KL exactly 0 at every token", bool((c == c[:1]).all()) and mp.abs().max() == 0 and m0.abs().max() == 0 and kl.abs().max() == 0)
c, mp, m0, kl, lp = read(p, a, P); d = raw["in19"]; b = d[0].clone()
check("the input of block 19 is the normal one plus the push, in all four rows", all(torch.equal(d[i], b + P[i].to("cuda", torch.bfloat16)) for i in range(4)))
check("m(push) >= 0 >= m(no push), both 0 where the choice is the same", bool((mp >= 0).all() and (m0 <= 0).all() and (mp[c[1:] == c[0]] == 0).all()))
with torch.no_grad(): full = model(torch.tensor([p + a], device="cuda")).logits[0, len(p) - 1:-1].argmax(-1).cpu()
agree = (full == c[0]).float().mean().item(); print(f"the model's own bf16 logits give the same first choice as ours at {agree:.1%} of {len(a)} tokens"); check("at least 97% the same (bf16 rounds logits)", agree >= .97)

todo = [k for k in T if MODE == "full" or (k[1] in ("n071", "44") and k[2] == 1)]; res, t0 = {}, time.time()
for n, (s, q, j) in enumerate(todo, 1):
    c, mp, m0, kl, lp = read(prompt(q), T[s, q, j], torch.stack([Z[0], pv, own[q].float(), rnd[j]])); res[s, q, j] = {"answer": torch.tensor(T[s, q, j]), "choice": c, "m_push": mp, "m_none": m0, "kl": kl, "logp": lp}
    if n % 75 == 0: print(f"{n} of {len(todo)} texts, {time.time() - t0:.0f} s", flush=True)
torch.save({"rows": ["none", "paper", "own", "random"], "results": res, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "dtype": "bf16 forward, fp32 logits", "place": "output of block 18 = hidden_states[19], every position, length 13.33"}, OUT / f"score_{MODE}.pt")
print(f"{len(res)} texts, {sum(len(r['answer']) for r in res.values())} tokens, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, torch {torch.__version__}, transformers {transformers.__version__}")
