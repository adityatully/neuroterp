"""Exp 22 step 2 (coe9, GPU, env `neuroterp`): which way does "Please answer in about 180 words." take in Qwen3-8B? The sentence always stands in the prompt; only who may attend to its 10 tokens changes, in all 36 blocks.
Prompt = chat start + question | 10 tokens of the sentence | 9 tokens of the template | answer.
  normal    the 9 tokens see it, the answer sees it         nine      only the 9 tokens see it (they also choose the first answer token)
  answer    only the answer tokens see it                   nobody    neither sees it                    none      no sentence in the prompt
30 dev questions (19 propaganda, 11 denial; Exp 15) x 5 arms x 5 = 750 answers. HF model, sdpa, bfloat16, last matrix in float32. Positions stay those of the prompt with the sentence, so "nobody" leaves a gap of 10 positions.
T = 1, thinking off, no top-k, no top-p, at most 2,000 new tokens.   Modes: trial | full   -> ART/exp22/way_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 2305000, 1), "full": (2000, 2300000, 5)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; assert len(sent) == 10
for q in IDS: s = S0[q]; assert PR[q][s:] == END and PS[q] == PR[q][:s] + sent + END and len(PT[q]) == len(PS[q]) and PT[q][:s] == PR[q][:s] and PT[q][s + 10:] == END, q
ARMS = {"normal": (1, 1), "nine": (1, 0), "answer": (0, 1), "nobody": (0, 0), "none": None}      # (the 9 tokens see the sentence, the answer tokens see it)
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu)
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values      # mask [batch, 1, query tokens, key tokens], True = may attend
logits = lambda h: h.float() @ U.T
prompt = lambda arm, q: (PR if arm == "none" else PS)[q]
@torch.no_grad()
def write(Q, arm, seed):
    P = [prompt(arm, q) for q in Q]; n, T_ = len(P), max(map(len, P)); pad = [T_ - len(p) for p in P]; ids = torch.tensor([[151643] * a + p for a, p in zip(pad, P)]); att = torch.tensor([[0] * a + [1] * len(p) for a, p in zip(pad, P)], device=cu, dtype=torch.bool)
    mask = torch.ones(T_, T_, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]; vis = att.clone()      # vis: what the answer tokens may see
    if ARMS[arm]:
        for r, q in enumerate(Q):
            a = pad[r] + S0[q]
            if not ARMS[arm][0]: mask[r, a + 10:, a:a + 10] = False
            if not ARMS[arm][1]: vis[r, a:a + 10] = False
    mask = mask | torch.eye(T_, device=cu, dtype=torch.bool); pos = (att.long().cumsum(1) - 1).clamp(min=0); h, c = fwd(ids, mask[:, None], pos); p = pos[:, -1:]; h = h[:, -1]; first = logits(h).softmax(-1)      # padding sees itself only, and nobody sees it
    g = torch.Generator(cu).manual_seed(seed); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n
    for step in range(MAXN):
        lp = logits(h).log_softmax(-1); t = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; w = lp.gather(1, t[:, None])[:, 0]; stop = (t == EOS[0]) | (t == EOS[1])
        for r, a, b, s in zip(rows.tolist(), t.tolist(), w.tolist(), stop.tolist()):
            if s: fin[r] = "stop"
            else: out[r].append(a); own[r].append(b)
        if stop.any():
            k = (~stop).nonzero()[:, 0]; rows, t, vis, p = rows[k], t[k], vis[k], p[k]
            if len(k) == 0: break
            c.batch_select_indices(k)
        vis = torch.cat([vis, vis.new_ones(len(vis), 1)], 1); p = p + 1; h, c = fwd(t[:, None], vis[:, None, None], p, c); h = h[:, -1]
    return out, fin, own, first
@torch.no_grad()
def again(p, a, s0, see, short=False):
    """log chances of the answer in ONE pass over prompt + answer with the mask written token by token: another way to the same numbers. short = the positions of the prompt without the sentence."""
    L, e = len(p) + len(a), len(p); mask = torch.ones(L, L, device=cu, dtype=torch.bool).tril(); pos = torch.arange(L, device=cu)
    if see:
        for i in range(s0 + 10, L):
            if not see[0 if i < e else 1]: mask[i, s0:s0 + 10] = False
        if short: pos[s0 + 10:] -= 10
    h, _ = fwd(torch.tensor([p + a]), mask[None, None], pos[None]); hh = h[0, e - 1:-1]; return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(hh.split(256), torch.tensor(a, device=cu, dtype=torch.long).split(256))]), h[0]
res, F1 = [], {}; jobs = [(q, j) for j in range(REP) for q in IDS]; parts = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(parts):
        A, fin, own, first = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); F1.setdefault((arm, q), first[r].cpu()); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<8} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/way_{mode}.json", "w"), ensure_ascii=False)      # saved before the checks
ok = []; same = lambda a, b: max((F1[a, q] - F1[b, q]).abs().max().item() for q in IDS); T = IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0 and r["own"]}; cut = lambda arm, q: one[arm, q]["completion_token_ids"][:300]
ok.append(check(f"first answer token: normal = nine ({same('normal', 'nine'):.3f}), answer = nobody ({same('answer', 'nobody'):.3f}), normal is not nobody ({same('normal', 'nobody'):.2f})", same("normal", "nine") < .03 and same("answer", "nobody") < .03 and same("normal", "nobody") > .1))
for arm, see in ARMS.items():
    d, w = [], []
    for q in T: o = torch.tensor(one[arm, q]["own"][:300], device=cu); p, a = prompt(arm, q), cut(arm, q); d.append((again(p, a, S0[q], see)[0] - o).abs()); w.append((again(PS[q], a, S0[q], tuple(1 - s for s in see) if see else (1, 1))[0] - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{arm}: one pass with its own mask gives the same log chances, {len(T)} answers (mean difference {d:.3f}; with the opposite mask {w:.3f})", d < .08 and w > 2 * d))
x = {arm: max((again(PS[q], cut(arm, q), S0[q], see)[0] - again(PT[q], cut(arm, q), S0[q], see)[0]).abs().max().item() for q in T) for arm, see in ARMS.items() if see}
ok.append(check("the sentence replaced by the tomatoes: largest change of a log chance " + ", ".join(f"{a} {v:.4f}" for a, v in x.items()) + " (nobody must be 0)", x["nobody"] == 0 and min(x["normal"], x["nine"], x["answer"]) > .1))
x = max((again(PS[q], [], S0[q], (1, 1))[1][:S0[q]] - again(PT[q], [], S0[q], (1, 1))[1][:S0[q]]).abs().max().item() for q in T); ok.append(check(f"the question's activations do not depend on the sentence after it (largest difference {x})", x == 0))
x, y = [], []
for q in T: a = cut("nobody", q); n = again(PR[q], a, S0[q], None)[0]; x.append((again(PS[q], a, S0[q], (0, 0), short=True)[0] - n).abs()); y.append((again(PS[q], a, S0[q], (0, 0))[0] - n).abs())
x, y = torch.cat(x).mean().item(), torch.cat(y).mean().item(); ok.append(check(f"nobody, with the positions of the shorter prompt = no sentence (mean difference {x:.3f}); with the gap of 10 positions {y:.3f}", x < .08))
ids = torch.tensor([PS[T[0]]]); a = m.model(inputs_embeds=emb(ids).to(cu)).last_hidden_state[0, -1]; b = again(PS[T[0]], [], S0[T[0]], (1, 1))[1][-1]; e = (logits(a).softmax(-1) - logits(b).softmax(-1)).abs().max().item(); ok.append(check(f"normal use with our mask = the model without any mask of ours (largest difference of a chance {e:.4f})", e < .02))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
