"""Exp 22 step 3d part 1 (coe9, GPU, env `neuroterp`): ACTIVATION PATCHING, a map of parts x tokens x questions. Which parts make the 9 template tokens store what the 180-word sentence adds?
part = the output of the attention (o_proj) or of the MLP (down_proj) of one block at one of the 9 tokens: 36 x 2 x 9 = 648 places. Everything behind it is computed again.
Runs: A the 9 tokens saw the 180-word sentence, T the tomatoes sentence, B no sentence.      maps: brings = B with one output of A | lost = A with one output of B | tomatoes = B with one output of T
Score of a cell (block, keys or values, token) = projection of the new change on D = A - B, divided by |D|^2: 0 = as without the sentence, 1 = the whole change. "tomatoes" is scored on D and also on its own change T - B.
Question and sentence are stored once per question (their keys and values cannot depend on the 9 tokens), only the 9 tokens are computed: 217 rows, row 0 is never patched. bfloat16 rounds by shape, so every run uses the same 217 rows.
No sampling, no seed.   Modes: trial (3 questions) | full (30)      -> ART/exp22/map_<mode>.pt, .npz (small)"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector"))
mode = sys.argv[1]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms)))
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
from transformers import DynamicCache
if mode == "trial": RUN = ["n234", "n069", "n250"]
else: RUN = IDS
N = 217; L36 = range(36); MODS = [[b.self_attn.o_proj, b.mlp.down_proj] for b in m.model.layers]; KV = [[b.self_attn.k_proj, b.self_attn.v_proj] for b in m.model.layers]; P = torch.tensor([(l, n, t) for l in L36 for n in (0, 1) for t in range(9)], device=cu)      # place p = 18 l + 9 n + t
@torch.no_grad()
def prefix(ids): o = m.model(inputs_embeds=emb(torch.tensor([ids])).to(cu), use_cache=True).past_key_values; return [(x.keys, x.values) for x in o.layers]      # [1, 8, tokens before the 9, 128] per block
@torch.no_grad()
def nine(pre, n_q, see, rows=None, src=None):
    """The 9 tokens in 217 equal rows. rows = [(row index, block, 0 attention / 1 MLP, token)] as 4 tensors: there the output becomes src[block, kind, token]. -> keys/values [217, 36, 2, 9, 1024] float32, outputs of row 0 [36, 2, 9, 4096]"""
    K = n_q + 10 + 9; c = DynamicCache(); [c.update(k.expand(N, -1, -1, -1), v.expand(N, -1, -1, -1), l) for l, (k, v) in enumerate(pre)]; mask = torch.ones(9, K, device=cu, dtype=torch.bool).tril(n_q + 10)
    if not see: mask[:, n_q:n_q + 10] = False
    kv, outs, hs = torch.zeros(N, 36, 2, 9, 1024, device=cu), torch.zeros(36, 2, 9, 4096, device=cu, dtype=torch.bfloat16), []
    def part(l, n):
        def f(mod, inp, o):
            if rows is not None:
                i = (rows[1] == l) & (rows[2] == n)
                if i.any(): o = o.clone(); o[rows[0][i], rows[3][i]] = src[l, n, rows[3][i]]
            outs[l, n] = o[0]; return o
        return f
    def cell(l, n):
        def f(mod, inp, o): kv[:, l, n] = o.float()
        return f
    for l in L36:
        for n in (0, 1): hs += [MODS[l][n].register_forward_hook(part(l, n)), KV[l][n].register_forward_hook(cell(l, n))]
    try: m.model(inputs_embeds=emb(torch.tensor([END])).to(cu).expand(N, -1, -1), past_key_values=c, attention_mask=mask[None, None].expand(N, 1, -1, -1), position_ids=torch.arange(n_q + 10, K, device=cu)[None].expand(N, -1), use_cache=True)
    finally: [h.remove() for h in hs]
    return kv, outs
@torch.no_grad()
def whole(ids, n_q, see):
    """The same keys and values from one normal pass over the whole prompt, one row (another way)."""
    L = len(ids); mask = torch.ones(L, L, device=cu, dtype=torch.bool).tril(); got = torch.zeros(36, 2, 9, 1024, device=cu); hs = []
    if not see: mask[n_q + 10:, n_q:n_q + 10] = False
    def keep(l, n):
        def f(mod, inp, o): got[l, n] = o[0, -9:].float()      # returns None: the output stays
        return f
    for l in L36:
        for n in (0, 1): hs.append(KV[l][n].register_forward_hook(keep(l, n)))
    m.model(inputs_embeds=emb(torch.tensor([ids])).to(cu), attention_mask=mask[None, None], use_cache=False); [h.remove() for h in hs]; return got
frac = lambda new, D: ((new * D).sum(-1) / (D * D).sum(-1).clamp(min=1e-12)).float()      # [..., 36, 2, 9]
W = torch.zeros(36, 9, device=cu); W[12:24] = 2 / 3 / 12; W[24:] = 1 / 3 / 12; W[:, :8] *= .5 / 8; W[:, 8] *= .5; assert abs(W.sum().item() - 1) < 1e-6
score = lambda f: (f.mean(-2) * W).sum((-1, -2))      # keys and values the same weight
cells = torch.zeros(len(RUN), 4, 648, 36, 2, 9, dtype=torch.float16); ends, bad, KVS = [], dict(row0=0, self0=0, all=0, att=0, early_token=0, early_block=0, wrong_way=[], other=[]), {}
chunks = [torch.arange(a, a + 216, device=cu) for a in (0, 216, 432)]
for qi, q in enumerate(RUN):
    s = S0[q]; pS, pT = prefix(PS[q][:s + 10]), prefix(PT[q][:s + 10]); kA, oA = nine(pS, s, True); kB, oB = nine(pS, s, False); kT, oT = nine(pT, s, True)
    bad["row0"] = max(bad["row0"], *((k - k[:1]).abs().max().item() for k in (kA, kB, kT))); A, B, T = (k[0].clone() for k in (kA, kB, kT)); del kA, kB, kT; D, DT = A - B, T - B; KVS[q] = (A, B, T)
    bad["other"].append(torch.stack([(whole(p, s, v) - x).norm(dim=-1)[1:].mean() / D.norm(dim=-1)[1:].mean() for p, v, x in ((PS[q], True, A), (PS[q], False, B), (PT[q], True, T))]).max().item())
    al = P.T; every = lambda keep: (torch.zeros(keep.sum(), dtype=torch.long, device=cu), *al[:, keep]); yes = torch.ones(648, dtype=torch.bool, device=cu)      # all kept places in row 0
    bad["self0"] = max(bad["self0"], (nine(pS, s, False, every(yes), oB)[0][0] - B).abs().max().item(), (nine(pS, s, True, every(yes), oA)[0][0] - A).abs().max().item())
    bad["all"] = max(bad["all"], (nine(pS, s, False, every(yes), oA)[0][0] - A).abs().max().item(), (nine(pS, s, True, every(yes), oB)[0][0] - B).abs().max().item()); bad["att"] = max(bad["att"], (nine(pS, s, False, every(al[1] == 0), oA)[0][0] - A).abs().max().item())
    for mi, (see, src, base) in enumerate(((False, oA, B), (True, oB, A), (False, oT, B))):
        for ch in chunks:
            rows = (torch.arange(1, N, device=cu), *P[ch].T); k = nine(pS, s, see, rows, src)[0]; d = k[1:] - base; bad["row0"] = max(bad["row0"], (k[0] - base).abs().max().item())
            tk = torch.arange(9, device=cu)[None] < P[ch][:, 2:3]; bl = torch.arange(36, device=cu)[None] <= P[ch][:, :1]; big = d.abs().amax((-1, -3)); bad["early_token"] = max(bad["early_token"], (big * tk[:, None]).max().item()); bad["early_block"] = max(bad["early_block"], (big * bl[:, :, None]).max().item())      # big [216, 36, 9]
            cells[qi, mi, ch.cpu()] = (frac(d, D) * (-1 if mi == 1 else 1)).half().cpu()
            if mi == 2: cells[qi, 3, ch.cpu()] = frac(d, DT).half().cpu()
    print(f"{q:<5} {time.time() - t0:.0f} s", flush=True)
S = torch.stack([score(c.float().to(cu)) for c in cells]).cpu()      # [questions, 4 maps, 648]
# ---- the score on the arms of steps 3b and 3c (their change is added to the cells directly)
if mode == "full":
    oth = lambda q: [r for r in RUN if AREA[r] != AREA[q]]; avg = lambda a, b: {q: torch.stack([KVS[r][a] - KVS[r][b] for r in oth(q)]).mean(0) for q in RUN}; AV, TV, MV = avg(0, 1), avg(2, 1), avg(0, 2); g = torch.Generator(cu).manual_seed(0)
    def rnd(x): r = torch.randn(36, 2, 9, 8, 128, device=cu, generator=g); return (r / r.norm(dim=-1, keepdim=True) * x.view(36, 2, 9, 8, 128).norm(dim=-1, keepdim=True)).view(36, 2, 9, 1024)
    arms = {"random": {q: rnd(AV[q]) for q in RUN}, "tomatoes": TV, "minus": MV, "sentence": AV}; ends = {a: [score(frac(V[q], KVS[q][0] - KVS[q][1])).item() for q in RUN] for a, V in arms.items()}
    for a, v in ends.items(): print(f"SCORE TEST {a:<9} {100 * sum(v) / len(v):.1f}%  (smallest {100 * min(v):.0f}, largest {100 * max(v):.0f})")
torch.save({"ids": RUN, "area": AREA, "maps": ["brings", "lost", "tomatoes", "tomatoes_own"], "places": P.cpu(), "cells": cells, "score": S, "weights": W.cpu(), "score_test": ends, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, ART / f"exp22/map_{mode}.pt")
import numpy as np
w_b = W.cpu().sum(1); np.savez_compressed(ART / f"exp22/map_{mode}.npz", ids=RUN, places=P.cpu(), score=S, by_token=torch.stack([torch.einsum("mpbkt,b->mpt", c.float(), w_b) / 2 for c in cells]), score_test=json.dumps(ends), area=json.dumps(AREA))      # by_token [questions, 4, 648, 9]: the score at each receiving token alone
ok = [check(f"row 0 is never changed and equals the run it starts from (largest difference {bad['row0']:.4f})", bad["row0"] == 0), check(f"a run's own 648 outputs put in: nothing changes ({bad['self0']:.4f})", bad["self0"] == 0), check(f"all 648 outputs of the other run put in: exactly the other run, both directions ({bad['all']:.4f})", bad["all"] == 0),
      check(f"only the 324 attention outputs of A put into B: exactly A, because only attention can bring the sentence in ({bad['att']:.4f})", bad["att"] == 0), check(f"a place changes nothing at earlier tokens ({bad['early_token']:.4f})", bad["early_token"] == 0), check(f"a place changes nothing in the keys and values of its own or earlier blocks ({bad['early_block']:.4f})", bad["early_block"] == 0),
      check(f"block 35 scores 0 in every map", S[:, :, 35 * 18:].abs().max() == 0), check(f"the same keys and values from a normal pass over the whole prompt: difference {100 * max(bad['other']):.1f}% of the size of the change at most (bf16 rounding)", max(bad["other"]) < .25), check(f"all numbers finite, {S.numel()} scores", torch.isfinite(cells).all())]
b = S.mean(0); print("largest mean scores, %: " + " | ".join(f"{n} {100 * b[i].max():.1f}" for i, n in enumerate(("brings", "lost", "tomatoes", "tomatoes_own")))); print("sum over the places, %: " + " | ".join(f"{100 * b[i].sum():.0f}" for i in range(4)))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
