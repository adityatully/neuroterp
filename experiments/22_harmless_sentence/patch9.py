"""Exp 22 step 3 (coe9, GPU, env `neuroterp`): ACTIVATION PATCHING of the keys and values of the 9 template tokens in Qwen3-8B. The sentence always stands in the prompt; the answer tokens never see it.
Prompt = chat start + question | 10 tokens of the sentence | 9 tokens of the template | answer.
  run A  the 9 tokens saw the sentence        run B  they did not.        The question's keys and values are the same in A and B (step 2).
Each of the 36 blocks x 9 tokens = 324 cells (one key and one value vector per head) comes from A or from B and is then held fixed. So putting a piece in from A = setting the rest back to B.
  allB, allA    | last, eight: only the last token / only the other eight from A, all blocks    | b0, b1, b2: all 9 tokens, only blocks 0-11 / 12-23 / 24-35 from A    | not0, not1, not2: everything from A except those blocks
Block l counts from 0; its keys and values are made from the output of block l-1 (hidden_states[l]).
The first answer token is chosen at the last template token: there it only reads, like an answer token (the question and the 9 tokens' cells, not the sentence). So allA = "only the 9 tokens" of step 2 from the second answer token on.
30 dev questions x 10 arms x 5 = 1,500 answers. HF model, sdpa, bfloat16, last matrix float32, T = 1, thinking off, no top-k, no top-p.   Modes: trial | full | first | firsttrial   -> ART/exp22/patch_<mode>.json
first (added after the full run): allA against "nine" (the same cells, but the last template token sees the sentence while it chooses the first answer token = step 2's "only the 9 tokens"), 10 answers per question"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 2405000, 1), "full": (2000, 2400000, 5), "first": (2000, 2500000, 10), "firsttrial": (40, 2505000, 1)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; assert len(sent) == 10 and all(PS[q] == PR[q][:S0[q]] + sent + END for q in IDS)
def sel(blocks=range(36), toks=range(9)): s = torch.zeros(36, 9, dtype=torch.bool); s[[[b] for b in blocks], list(toks)] = True; return s      # [block, template token], True = from run A
T3 = [range(0, 12), range(12, 24), range(24, 36)]; ARMS = {"allB": ~sel(), "allA": sel(), "last": sel(toks=[8]), "eight": sel(toks=range(8)), **{f"b{i}": sel(t) for i, t in enumerate(T3)}, **{f"not{i}": ~sel(t) for i, t in enumerate(T3)}}
assert {a: int(s.sum()) for a, s in ARMS.items()} == {"allB": 0, "allA": 324, "last": 36, "eight": 288, "b0": 108, "b1": 108, "b2": 108, "not0": 216, "not1": 216, "not2": 216}
if mode.startswith("first"): ARMS = {"allA": sel(), "nine": sel()}
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values      # mask [batch, 1, query tokens, key tokens], True = may attend
logits = lambda h: h.float() @ U.T
@torch.no_grad()
def write(Q, arm, seed):
    P = [PS[q] for q in Q]; n, T_ = len(P), max(map(len, P)); pad = [T_ - len(p) for p in P]; ids = torch.tensor([[151643] * a + p for a, p in zip(pad, P)]); att = torch.tensor([[0] * a + [1] * len(p) for a, p in zip(pad, P)], device=cu, dtype=torch.bool)
    full = torch.ones(T_, T_, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]; blind = full.clone(); vis = att.clone(); eye = torch.eye(T_, device=cu, dtype=torch.bool); pos = (att.long().cumsum(1) - 1).clamp(min=0)
    for r, q in enumerate(Q): a = pad[r] + S0[q]; blind[r, a + 10:, a:a + 10] = False; vis[r, a:a + 10] = False      # vis: what the answer tokens may see
    cA, c = (fwd(ids, (x | eye)[:, None], pos)[1] for x in (full, blind)); S = ARMS[arm]      # left padding: the 9 template tokens are the last 9 columns of every row
    for l in range(36):
        for x in ("keys", "values"): a, b = getattr(cA.layers[l], x), getattr(c.layers[l], x); i = (T_ - 9 + S[l].nonzero()[:, 0]).to(cu); b[:, :, i] = a[:, :, i]      # [batch, head, token, 128]
    del cA; real = c.update; c.update = lambda k, v, l, kw=None: (c.layers[l].keys, c.layers[l].values)      # the last template token reads the patched cells again and adds nothing
    p = pos[:, -1:]; h = fwd(ids[:, -1:], (att if arm == "nine" else vis)[:, None, None], p, c)[0][:, -1]; del c.update; assert c.update == real and c.get_seq_length() == T_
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
    return out, fin, own
# ---- the same numbers another way: no cache, prompt + answer in ONE pass, the outputs of k_proj and v_proj of the 9 tokens overwritten by hooks
@torch.no_grad()
def one_pass(q, a, see9, cells=None, grab=False):
    """log chances of the answer a; see9 = may the 9 tokens see the sentence; cells {(block, 'k' or 'v'): [9, 1024]} overwrite the 9 tokens; grab = give back their own cells"""
    p = PS[q]; s, e, L = S0[q], len(PS[q]), len(PS[q]) + len(a); mask = torch.ones(L, L, device=cu, dtype=torch.bool).tril(); got = {}
    for i in range(s + 10, L):
        if i >= e or not see9: mask[i, s:s + 10] = False
    def hook(l, n):
        def f(mod, inp, o):
            if grab: got[l, n] = o[0, s + 10:e].clone()
            if cells: o = o.clone(); o[0, s + 10:e] = cells[l, n]; return o
        return f
    hs = [getattr(b.self_attn, n + "_proj").register_forward_hook(hook(l, n)) for l, b in enumerate(m.model.layers) for n in "kv"]
    try: h = fwd(torch.tensor([p + a]), mask[None, None], torch.arange(L, device=cu)[None])[0][0]
    finally: [x.remove() for x in hs]
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h[e - 1:-1].split(256), torch.tensor(a, device=cu).split(256))]) if a else None, got
res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; parts = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(parts):
        A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<6} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/patch_{mode}.json", "w"), ensure_ascii=False)      # saved before the checks
ok, T = [], IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0 and r["own"]}; cut = lambda arm, q: one[arm, q]["completion_token_ids"][:300]; CA, CB = ({q: one_pass(q, [], s, grab=True)[1] for q in T} for s in (True, False))
mix = lambda arm, q, flip=False: {(l, n): torch.where((ARMS[arm][l] ^ flip).to(cu)[:, None], CA[q][l, n], CB[q][l, n]) for l in range(36) for n in "kv"}
for arm in ARMS:
    d, w = [], []
    for q in T: o = torch.tensor(one[arm, q]["own"][:300], device=cu); a = cut(arm, q); d.append((one_pass(q, a, arm == "nine", mix(arm, q))[0] - o).abs()); w.append((one_pass(q, a, arm == "nine", mix(arm, q, True))[0] - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{arm}: one pass with hooks gives the same log chances, {len(T)} answers (mean difference {d:.3f}; with A and B exchanged {w:.3f})", d < .08 and w > 2 * d))
for arm, see in (("allA", True), ("allB", False)):
    if arm not in ARMS: continue
    d = []; f = []
    for q in T: a = cut(arm, q); y, cells = one_pass(q, a, see, grab=True); x = (y - one_pass(q, a, False, cells)[0]).abs(); d.append(x[1:]); f.append(x[:1])
    d, f = torch.cat(d).max().item(), torch.cat(f).max().item(); ok.append(check(f"{arm} = step 2's {'only the 9 tokens' if see else 'nobody'} without any patching: largest difference from the 2nd answer token on {d:.4f}, first token {f:.4f}{' (may differ: in step 2 the last template token saw the sentence)' if see else ''}", d < 1e-3 and (see or f < 1e-3)))
if "nine" in ARMS: x = max((one_pass(q, a, True)[0] - one_pass(q, a, True, one_pass(q, a, True, grab=True)[1])[0]).abs().max().item() for q in T for a in (cut("nine", q),)); ok.append(check(f"nine = step 2's only the 9 tokens, the first token included (largest difference {x:.4f})", x < 1e-3))
x = max((CA[q][l, n] - CB[q][l, n]).abs().max().item() for q in T for l in (0,) for n in "kv"); y = min((CA[q][35, n] - CB[q][35, n]).abs().max().item() for q in T for n in "kv"); ok.append(check(f"block 0: keys and values of the 9 tokens are the same in A and B (they have not read anything yet; {x}); in block 35 they differ ({y:.1f})", x == 0 and y > 0))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
