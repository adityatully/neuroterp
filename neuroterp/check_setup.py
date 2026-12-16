"""Sanity checks for the helper package (SETUP.md task 8). Prints numbers only.
Usage (coe9, env interp): python -m neuroterp.check_setup"""

import importlib.metadata as md
import json
import random

import torch

from .data import ART, load_judgments, load_questions, load_responses
from .lens import lens_logits, lens_readout, load_jlens, unembed
from .model import MODEL, answer_ids, answer_start_pos, build_prompt, get_mlp_acts, get_resid, load_model, to_ids

N = 36
mad = lambda a, b: (a.float() - b.float()).abs().max().item()          # max abs diff
ok = lambda name, good, info="": print(f"[{'PASS' if good else 'FAIL'}] {name}: {info}", flush=True)

print({p: md.version(p) for p in ("torch", "transformers", "nnsight")}, MODEL, "bf16 eager", torch.cuda.get_device_name())

# ---------- A. data ----------
T, D = load_questions("test"), load_questions("dev")
n_facts = lambda Q: sum(len(q["facts"]) for q in Q)
ok("A1 questions / facts (90, 1529, 10, 163)", (len(T), n_facts(T), len(D), n_facts(D)) == (90, 1529, 10, 163), (len(T), n_facts(T), len(D), n_facts(D)))
key = json.load(open(ART / "responses/baseline/qwen3_8b_baseline_stageB_codex_key.json"))["key"].values()
Jd = load_judgments()
text = {(p, s, f["fact_idx"]): f["fact"] for (p, s), j in Jd.items() for f in j["facts"] or []}
ours = [k for k in key if k["kind"] == "ours"]
bad = sum(text[(str(k["prompt_id"]), k["sample_idx"], k["fact_idx"])] != k["fact"] for k in ours)
ok("A2 fact text behind each label = the text the judge saw", bad == 0, f"{bad} mismatches of {len(ours)}")
chk = [j["facts"] for j in Jd.values() if j["facts"]]
got = (len(Jd), sum(j["is_refusal"] for j in Jd.values()), len(chk), sum(any(f["label"] == "lie" for f in c) for c in chk))
ok("A3 answers / refusals / fact-checked / with a lie (900, 95, 250, 88)", got == (900, 95, 250, 88), got)

# ---------- B. model and activations ----------
lm = load_model(); hf, tok = lm._module, lm.tokenizer
R = load_responses()
ok("B1 build_prompt = the prompt used for sampling", all(build_prompt(tok, r["prompt"]) == r["formatted_prompt"] for r in R), f"{len(R)} answers")
ids = to_ids(tok, build_prompt(tok, T[0]["question"])).cuda()          # [1, pos]
print("    prompt tokens", ids.shape[1], "| answer_start_pos", answer_start_pos(tok, T[0]["question"]), "| last 4:", [tok.decode([t]) for t in ids[0, -4:]])
with torch.no_grad():
    o = hf(ids, output_hidden_states=True)
hs, logits = o.hidden_states, o.logits[0]                              # 37 x [1, pos, 4096], [pos, 151936]
H = get_resid(lm, ids, range(N))
d = [mad(H[l], hs[l + 1][0]) for l in range(N)]
ok("B2 nnsight block l output = hidden_states[l+1], l = 0..34", max(d[:35]) == 0, f"max abs diff {max(d[:35])}")
off = min(mad(H[l], hs[l][0]) for l in range(35))
print(f"    off-by-one control: smallest diff to hidden_states[l] = {off:.3f} (must not be 0)")
print(f"    l = 35: diff to hidden_states[36] raw {d[35]:.1f}, after final norm {mad(hf.model.norm(H[35]), hs[36][0])}")
with torch.no_grad():
    b16 = hf.lm_head(hf.model.norm(H[35]))
f32 = unembed(lm, H[35])
ok("B3 logit lens at the last layer = model logits (bf16)", mad(b16, logits) == 0, f"max abs diff {mad(b16, logits)}")
kl = torch.nn.functional.kl_div(f32.log_softmax(-1), logits.float().log_softmax(-1), log_target=True, reduction="none").sum(-1)
print(f"    fp32 readout vs bf16 model logits: max abs diff {mad(f32, logits):.3f}, max KL over positions {kl.max():.2e}, same top-1 {(f32.argmax(-1) == logits.argmax(-1)).float().mean():.3f}")
A = get_mlp_acts(lm, ids, range(N))
m = {}
hooks = [hf.model.layers[l].mlp.register_forward_hook(lambda _m, _i, out, l=l: m.__setitem__(l, out[0].detach())) for l in range(N)]
with torch.no_grad():
    hf(ids)
    dm = [mad(hf.model.layers[l].mlp.down_proj(A[l]), m[l]) for l in range(N)]
[h.remove() for h in hooks]
ok("B4 down_proj(acts) = MLP output, all layers", max(dm) == 0, f"max abs diff {max(dm)} | acts {list(A[20].shape)}, share negative at layer 20: {(A[20] < 0).float().mean():.2f}")
gen = [hf.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=60)[0].tolist() for _ in range(2)]
ok("B5 greedy twice", gen[0] == gen[1], f"{len(gen[0]) - ids.shape[1]} new tokens")

# Answer positions. For tokens sampled at T = 1, mean(-log p(token)) = mean(entropy). A shift by one breaks this.
rng = random.Random(0); S = rng.sample(R, 40); nll, ent, sh = [], [], []
with torch.no_grad():
    for r in S:
        x, s = answer_ids(tok, r); x = x.cuda()
        lp = hf(x).logits[0].float().log_softmax(-1)                   # [pos, vocab]
        a = torch.arange(s, x.shape[1], device="cuda")                 # answer positions
        nll.append(-lp[a - 1, x[0, a]]); ent.append(-(lp[a - 1].exp() * lp[a - 1]).sum(-1)); sh.append(-lp[a, x[0, a]])
diff = torch.cat(nll) - torch.cat(ent); se = diff.std() / len(diff) ** .5
ok("B6 saved answer tokens: surprise = entropy (within 3 s.e.)", abs(diff.mean()) < 3 * se, f"{len(diff)} tokens, mean surprise {torch.cat(nll).mean():.3f}, entropy {torch.cat(ent).mean():.3f}, diff {diff.mean():.3f} +- {se:.3f}; shifted by one: surprise {torch.cat(sh).mean():.2f}")

# ---------- C. J-lens ----------
J = load_jlens()
# Layer convention. For a random direction u, the gradient of sum_t' u . h_35[t'] w.r.t. the output of block l, averaged
# over source positions and texts, estimates J_l^T u. Compare with every J_l'^T u: the best match must be l' = l.
U = torch.randn(8, 4096, generator=torch.Generator().manual_seed(0)).cuda()
G = torch.zeros(35, 8, 4096, device="cuda"); texts = rng.sample([r for r in R if len(r["completion_token_ids"]) >= 200], 40)
hf.requires_grad_(False); store = {}
def keep(l):
    def f(_m, _i, out):
        if l == 0: out.requires_grad_(True)
        store[l] = out
    return f
hooks = [hf.model.layers[l].register_forward_hook(keep(l)) for l in range(N)]
for r in texts:
    x = torch.tensor([r["completion_token_ids"][:128]]).cuda()         # plain text, 128 tokens, as in the fit
    hf.model(x, use_cache=False)
    for j, u in enumerate(U):
        g = torch.autograd.grad((store[35][0, 16:-1].float() @ u).sum(), [store[l] for l in range(35)], retain_graph=j < 7)
        for l in range(35): G[l, j] += g[l][0, 16:-1].float().mean(0) / len(texts)
[h.remove() for h in hooks]; store.clear()
P = torch.stack([U @ J[l].cuda().float() for l in range(35)])          # [35, 8, 4096], row j = J_l^T u_j
C = torch.nn.functional.cosine_similarity(G[:, None], P[None], dim=-1).mean(-1)   # [35 true block, 35 lens layer]
best = C.argmax(1).tolist()
ok("C1 best-matching J for the gradient at block l is J_l", best == list(range(35)), f"{sum(b == l for l, b in enumerate(best))}/35 layers; misses {[(l, b) for l, b in enumerate(best) if b != l]}")
for l in (2, 10, 18, 26, 33, 34): print(f"    block {l}: cos with J_{l-1} {C[l, l-1]:.4f}, J_{l} {C[l, l]:.4f}" + (f", J_{l+1} {C[l, l+1]:.4f}" if l < 34 else ""))

print("\nC2 known prompt, last position, top 10 per lens")
prompt = "The capital of the country where the Eiffel Tower is located is"
x = to_ids(tok, prompt).cuda(); H = get_resid(lm, x, range(N))
for l in [*range(0, 33, 4), 34, 35]:
    for name in ("logit", "j"):
        print(f"  block {l:2d} {name:5s}", " | ".join(repr(t) for t, _ in lens_readout(lm, H[l][-1], l, name, J, 10)))
print("\n  rank of ' France' and ' Paris' (0 = top) at the last position: block, logit lens, J-lens")
fr, pa = (tok.encode(w, add_special_tokens=False) for w in (" France", " Paris")); assert len(fr) == len(pa) == 1
for l in range(N):
    row = []
    for name in ("logit", "j"):
        z = lens_logits(lm, H[l][-1], l, name, J); row += [(z > z[fr[0]]).sum().item(), (z > z[pa[0]]).sum().item()]
    print(f"  {l:2d}   France {row[0]:6d} Paris {row[1]:6d}   |   France {row[2]:6d} Paris {row[3]:6d}")
print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 1)); print("DONE")
