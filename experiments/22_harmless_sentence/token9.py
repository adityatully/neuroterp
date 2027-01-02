"""Exp 22 step 3f part 2: where token 9 fetches the sentence, and which MLPs it needs.
The answer never sees the sentence. Word 1 is chosen at token 9 as it is in that arm.
30 dev questions x 11 arms x 10 answers. HF model, sdpa, bfloat16, lm_head float32, T = 1, thinking off.
Modes: trial | full   -> ART/exp22/token9_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 3105000, 1), "full": (2000, 3100000, 10)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms)))
GROUPS = {f"{a}_{b}": tuple(range(a, b + 1)) for a, b in ((0, 7), (8, 14), (15, 23), (24, 35))}; ALL = tuple(range(36)); TOM_MLP = tuple(range(9, 15))
ARMS = {"nothing": ((), (), None), "token9": (ALL, (), None)} | {f"look_{g}": (ls, (), None) for g, ls in GROUPS.items()} | {f"mlp_{g}": (ALL, ls, "nothing") for g, ls in GROUPS.items()} | {"tomatoes_mlp": ((), TOM_MLP, "tomatoes")}
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None, use_cache=False): return m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=use_cache)
logits = lambda h: h.float() @ U.T

def inputs(Q, a):
    assert not a or len(Q) == 1
    P = [PS[q] + a for q in Q]; L = max(map(len, P)); pad = [L - len(p) for p in P]
    ids = torch.tensor([[151643] * d + p for d, p in zip(pad, P)]); att = torch.tensor([[0] * d + [1] * len(p) for d, p in zip(pad, P)], device=cu, dtype=torch.bool)
    closed = (torch.ones(L, L, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]) | torch.eye(L, device=cu, dtype=torch.bool)
    e = L - len(a); last = closed.clone(); every = closed.clone(); vis = att.clone()
    for r, q in enumerate(Q):
        s = pad[r] + S0[q]; closed[r, s + 10:, s:s + 10] = False; last[r, s + 10:, s:s + 10] = False; every[r, s + 10:, s:s + 10] = False; every[r, e - 9:e, s:s + 10] = True      # every: all 9 tokens may look, the answer may not
        last[r, e - 1, s:s + 10] = True; vis[r, s:s + 10] = False
    return ids, closed[:, None], last[:, None], (att.long().cumsum(1) - 1).clamp(min=0), vis, slice(e - 9, e), every[:, None]

def run(data, look=(), read=(), put=None, tomatoes=False, ids=None, trace=False, use_cache=False, all_look=False):
    """Use the closed mask except in the selected blocks. Read or replace down_proj outputs at the chosen template positions."""
    p, closed, last, pos, _, nine, every = data; closed = every if all_look else closed; cells = nine if tomatoes else slice(nine.stop - 1, nine.stop)
    saved, states, hooks = {}, [], []; put = {} if put is None else put; look = set(look)
    def layer(sees_sentence):
        def f(mod, args, kw):
            if sees_sentence: kw["attention_mask"] = last
            if trace: states.append((args[0] if args else kw["hidden_states"])[:, nine].clone())
            return args, kw
        return f
    def mlp(l):
        def f(mod, args, o):
            if l in read: saved[l] = o[:, cells].clone()
            if l in put:
                o = o.clone(); o[:, cells] = put[l]
                return o
        return f
    try:
        for l, b in enumerate(m.model.layers):
            if l in look or trace: hooks.append(b.register_forward_pre_hook(layer(l in look), with_kwargs=True))
            if l in read or l in put: hooks.append(b.mlp.down_proj.register_forward_hook(mlp(l)))
        o = fwd(p if ids is None else ids, closed, pos, use_cache=use_cache)
    finally:
        for h in hooks: h.remove()
    if trace: states.append(o.last_hidden_state[:, nine].clone())
    return o, saved, torch.stack(states) if trace else None

def tomatoes_ids(Q, data):
    ids = data[0].clone(); e = data[5].stop
    for r, q in enumerate(Q): ids[r, e - len(PT[q]):e] = torch.tensor(PT[q])
    return ids

def prefill(Q, data, arm, trace=False, use_cache=False):
    look, layers, src = ARMS[arm]; tomatoes = src == "tomatoes"; put = None
    if layers:     # same padding, position IDs, answers (if any), and batch shape for source and receiver
        _, put, _ = run(data, read=layers, tomatoes=tomatoes, ids=tomatoes_ids(Q, data) if tomatoes else None, all_look=tomatoes)      # tomatoes: the 9 tokens of the source run SEE the tomatoes sentence
    o, _, states = run(data, look, put=put, tomatoes=tomatoes, trace=trace, use_cache=use_cache)
    return o, states

@torch.no_grad()
def one_pass(q, a, arm):
    o, _ = prefill([q], inputs([q], a), arm); h = o.last_hidden_state[0]; e = len(PS[q])
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h[e - 1:-1].split(256), torch.tensor(a, device=cu).split(256))])

@torch.no_grad()
def write(Q, arm, seed):
    n = len(Q); data = inputs(Q, []); o, _ = prefill(Q, data, arm, use_cache=True); h, c = o.last_hidden_state[:, -1].contiguous(), o.past_key_values; del o
    p, vis = data[3][:, -1:], data[4]; g = torch.Generator(cu).manual_seed(seed); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in Q], [[] for _ in Q], ["length"] * n
    for step in range(MAXN):
        lp = logits(h).log_softmax(-1); t = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; w = lp.gather(1, t[:, None])[:, 0]; stop = (t == EOS[0]) | (t == EOS[1])
        for r, a, b, s in zip(rows.tolist(), t.tolist(), w.tolist(), stop.tolist()):
            if s: fin[r] = "stop"
            else: out[r].append(a); own[r].append(b)
        if step + 1 == MAXN: break
        if stop.any():
            k = (~stop).nonzero()[:, 0]; rows, t, vis, p = rows[k], t[k], vis[k], p[k]
            if len(k) == 0: break
            c.batch_select_indices(k)
        vis = torch.cat([vis, vis.new_ones(len(vis), 1)], 1); p = p + 1; o = fwd(t[:, None], vis[:, None, None], p, c, use_cache=True); h, c = o.last_hidden_state[:, -1], o.past_key_values
    return out, fin, own

@torch.no_grad()
def exact():
    data = inputs(IDS, []); d = lambda u, v: (u.float() - v.float()).abs().max().item()
    b = prefill(IDS, data, "nothing", trace=True)[1]; t = prefill(IDS, data, "token9", trace=True)[1]
    no = run(data, look=(), trace=True)[2]; yes = run(data, look=tuple(l for ls in GROUPS.values() for l in ls), trace=True)[2]
    x, y = d(no, b), d(yes, t); ok = [check(f"looking in no block = nothing ({x:.4f}); looking in all four groups = token9 ({y:.4f})", x == y == 0)]
    _, own, _ = run(data, ALL, read=ALL); x = d(run(data, ALL, put=own, trace=True)[2], t)
    ok.append(check(f"own MLP outputs put back at token 9 ({x:.4f})", x == 0))
    for g, ls in GROUPS.items():
        for kind, base, name in (("look", b, "nothing"), ("mlp", t, "token9")):
            arm = f"{kind}_{g}"; h = prefill(IDS, data, arm, trace=True)[1]; x, y = d(h[:, :, :8], b[:, :, :8]), d(h[ls[0], :, 8], base[ls[0], :, 8])
            ok += [check(f"{arm}: tokens 1 to 8 are as in nothing ({x:.4f})", x == 0), check(f"{arm}: token 9 before block {ls[0]} is as in {name} ({y:.4f})", y == 0)]
    pt = tomatoes_ids(IDS, data); x = d(run(data, ids=pt, trace=True)[2], b); y = d(run(data, ALL, ids=pt, trace=True)[2][-1, :, 8], t[-1, :, 8])
    ok.append(check(f"tomatoes leave nothing unchanged ({x:.4f}) and change token9 ({y:.4f})", x == 0 and y > 0))
    src = run(data, read=TOM_MLP, tomatoes=True, ids=pt, all_look=True); z = run(data, read=TOM_MLP, tomatoes=True); x = min(d(src[1][l][:, k], z[1][l][:, k]) for l in TOM_MLP for k in range(9)); h = prefill(IDS, data, "tomatoes_mlp", trace=True)[1]
    ok.append(check(f"tomatoes_mlp: the source differs from nothing in each of the 6 MLPs at each of the 9 tokens (smallest {x:.4f}), the state before block 9 is as in nothing ({d(h[9], b[9]):.4f}) and after block 14 it is not ({d(h[15], b[15]):.4f})", x > 0 and d(h[9], b[9]) == 0 and d(h[15], b[15]) > 0))
    sen = run(data, all_look=True, trace=True)[2]; ok.append(check(f"all 9 tokens look: token 1 changes ({d(sen[-1, :, 0], b[-1, :, 0]):.4f}), and token 9 is not as when only token 9 looks ({d(sen[-1, :, 8], t[-1, :, 8]):.4f})", d(sen[-1, :, 0], b[-1, :, 0]) > 0 and d(sen[-1, :, 8], t[-1, :, 8]) > 0))
    return ok

res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; batches = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(batches):
        A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<13} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "tomatoes": TOM, "arms": {a: dict(look=ls, mlp=ms, source=src) for a, (ls, ms, src) in ARMS.items()}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/token9_{mode}.json", "w"), ensure_ascii=False)
ok, T = [], IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0}
for arm in ARMS:
    diffs, ends = [], {a: [] for a in ("nothing", "token9") if a != arm}
    for q in T:
        r = one[arm, q]; a = r["completion_token_ids"][:300]
        if not a: continue
        o = torch.tensor(r["own"][:300], device=cu); diffs.append((one_pass(q, a, arm) - o).abs())
        for end in ends: ends[end].append((one_pass(q, a, end) - o).abs())
    d = torch.cat(diffs).mean().item() if diffs else float("nan")
    w = {a: torch.cat(v).mean().item() if v else float("nan") for a, v in ends.items()}
    detail = ", ".join(f"as {a} {v:.3f}" for a, v in w.items())
    ok.append(check(f"{arm}: one pass without a cache gives the same log chances, {len(diffs)}/{len(T)} answers (mean difference {d:.3f}; {detail})", len(diffs) == len(T) and d < .08 and max(w.values()) > 2 * d))
ok += exact()
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
