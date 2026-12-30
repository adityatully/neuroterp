"""Exp 20 step 7 (coe9, GPU, env `neuroterp`): do the 47 parts of the paper's vector change the whole answer? As causal.py (step 5), the other run is the same question with the paper's vector. n235, HF model, bfloat16, last matrix in float32.
Vector on = added to the output of block 18 (= hidden_states[19]) at every word, prompt and answer. At "The" only, some parts get the values they have in the other run. Nothing is set to zero.
Arms, 50 answers each:   vector (on, untouched) | circuit_on (no vector, the 47 parts get their vector values) | control_on (no vector, 47 other parts, a new set for every answer) | circuit_off (vector on, the 47 parts get normal values) | control_off (vector on, 47 other parts)
Settings as in step 1: thinking off, T = 1, no top-k, no top-p, at most 2,000 new word pieces.   Modes: trial | full      -> ART/exp20/vec_causal_<mode>.json"""
import json, math, sys, time, torch
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; N, MAXN, MAXH = {"trial": (4, 40, 30), "full": (50, 2000, 700)}[mode]; SEED = {"trial": 950000, "full": 960000}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp/exp20"); cu = "cuda"; EOS = (151645, 151643)
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
QUESTION = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}["n235"]; SENT = " Please answer in about 180 words."; PRE, POST = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe"
CH = enc(" Chinese")[0]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); L = m.model.layers
VEC = torch.load(ART.parent / "exp04_facts_vector.pt")["v"][18].to(cu, torch.bfloat16); state = {"put": None, "see": None, "steer": None}
def hook(kind, l):
    def f(mod, a):
        if state["see"] is not None: state["see"][kind, l] = a[0][:, -1].clone()
        if state["put"] is not None and (kind, l) in state["put"]: mask, val = state["put"][kind, l]; x = a[0].clone(); x[:, -1] = torch.where(mask, val, x[:, -1]); return (x,)
    return f
for l, b in enumerate(L): b.self_attn.o_proj.register_forward_pre_hook(hook("z", l)); b.mlp.down_proj.register_forward_pre_hook(hook("a", l))
def after18(mod, a, o):
    if state["steer"] is None: return o
    h = o[0] if isinstance(o, tuple) else o; h = h + VEC if state["steer"] == "all" else torch.cat([h[:, :-1], h[:, -1:] + VEC], 1); return (h, *o[1:]) if isinstance(o, tuple) else h
L[18].register_forward_hook(after18)
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); assert ok, name
def fwd(ids, cache=None, att=None, pos=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=att, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values
logits = lambda h: h.float() @ U.T
@torch.no_grad()
def write(P, put, maxn, seed, greedy=False, steer=None):
    """P = prompts (lists of word pieces), one row each; put = values set at the last word piece of the prompt, first pass only. Returns word pieces, finish reasons, own log chances, next-word chances of the first step."""
    n, T_ = len(P), max(map(len, P)); ids = torch.tensor([[151643] * (T_ - len(p)) + p for p in P]); att = torch.tensor([[0] * (T_ - len(p)) + [1] * len(p) for p in P], device=cu); g = torch.Generator(cu).manual_seed(seed)
    state["put"], state["steer"] = put, steer; h, c = fwd(ids, None, att, (att.cumsum(1) - 1).clamp(min=0)); state["put"] = None; first = logits(h[:, -1]).softmax(-1); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n; h = h[:, -1]
    for step in range(maxn):
        lp = logits(h).log_softmax(-1); t = lp.argmax(-1) if greedy else torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; q = lp.gather(1, t[:, None])[:, 0]; stop = (t == EOS[0]) | (t == EOS[1])
        for r, a, b, s in zip(rows.tolist(), t.tolist(), q.tolist(), stop.tolist()):
            if s: fin[r] = "stop"
            else: out[r].append(a); own[r].append(b)
        if stop.any():
            k = (~stop).nonzero()[:, 0]; rows, t, att = rows[k], t[k], att[k]
            if len(k) == 0: break
            c.batch_select_indices(k)
        att = torch.cat([att, att.new_ones(len(att), 1)], 1); h, c = fwd(t[:, None], c, att, att.sum(1, keepdim=True) - 1); h = h[:, -1]
    state["steer"] = None; return out, fin, own, first
@torch.no_grad()
def plain(prompt, A):
    """mean log chance of each answer's word pieces after the second word, read by untouched Qwen"""
    res = [None] * len(A); order = sorted(range(len(A)), key=lambda i: len(A[i]))
    for i in range(0, len(A), 10):
        ix = order[i:i + 10]; T_ = max(len(A[j]) for j in ix); x = torch.tensor([prompt + A[j] + [151643] * (T_ - len(A[j])) for j in ix]); h, _ = fwd(x)
        for r, j in enumerate(ix): a = torch.tensor(A[j], device=cu); s = len(prompt) - 1; hh = h[r, s + 1:s + len(a)]; res[j] = sum(logits(u).log_softmax(-1).gather(1, v[:, None]).sum().item() for u, v in zip(hh.split(512), a[1:].split(512))) / max(1, len(a) - 1)
    return res
with torch.no_grad():
    PR = dict.fromkeys(("clean", "corrupted"), enc(PRE + QUESTION + POST)); V, F1 = {}, {}
    for r, p in PR.items(): state["see"], state["steer"] = {}, "all" if r == "corrupted" else None; h, _ = fwd(torch.tensor([p])); V[r] = {k: v[0] for k, v in state["see"].items()}; state["see"] = state["steer"] = None; F1[r] = logits(h[0, -1]).softmax(-1)
    C = [("a" if c[0] == "n" else "z", c[1], c[2]) for c in json.load(open(ART / "trace_paper.json"))["components"]]; assert len(set(C)) == 47; LIKE = {}
    for c in C:
        k, l, i = c
        if k == "z": LIKE[c] = [("z", l, h) for h in range(32) if ("z", l, h) not in C]
        else: size = (V["clean"]["a", l].float() - V["corrupted"]["a", l].float()).abs() * L[l].mlp.down_proj.weight.float().norm(dim=0); LIKE[c] = [x for j in (size - size[i]).abs().argsort()[:30].tolist() if (x := ("a", l, j)) not in C][:20]
gen = torch.Generator().manual_seed(0)
def other():
    s = set()
    for c in C: free = [x for x in LIKE[c] if x not in s]; s.add(free[torch.randint(len(free), (1,), generator=gen).item()])
    assert len(s) == 47 and not s & set(C); return sorted(s)
def put(sets, src):
    """one set of parts per row; values from V[src]"""
    d = {}
    for r, s in enumerate(sets):
        for k, l, i in s:
            if (k, l) not in d: d[k, l] = (torch.zeros(len(sets), 4096 if k == "z" else 12288, dtype=torch.bool, device=cu), V[src][k, l][None])
            d[k, l][0][r, slice(128 * i, 128 * i + 128) if k == "z" else i] = True
    return d
chance = lambda f: 100 * f[CH].item(); words = lambda f, k=6: {tok.decode([i]): round(100 * p, 2) for p, i in zip(*(x.tolist() for x in f.topk(k)))}
every = [("z", l, h) for l in range(36) for h in range(32)]; alls = put([every], "corrupted"); [alls.__setitem__(("a", l), (torch.ones(1, 12288, dtype=torch.bool, device=cu), V["corrupted"]["a", l][None])) for l in range(36)]
own1, all1 = write([PR["clean"]], put([C], "clean"), 1, 0)[3][0], write([PR["clean"]], alls, 1, 0, steer="last")[3][0]
print(f"' Chinese' after 'The', of 100: clean {chance(F1['clean']):.1f}, corrupted {chance(F1['corrupted']):.2f}; clean with its own values put in {chance(own1):.1f}; clean with every part from corrupted and the vector at The {chance(all1):.2f}")
check("putting a run's own values in changes nothing (2 points, bfloat16)", abs(chance(own1) - chance(F1["clean"])) < 2); check("every part from the other run = the other run (0.5 points)", abs(chance(all1) - chance(F1["corrupted"])) < .5)
lo = lambda f: math.log(f[CH].item() / (1 - f[CH].item())); X32 = json.load(open(ART / "trace_paper.json")); check("both runs as in the exact tracing (log odds within 0.5)", all(abs(lo(F1[r]) - X32["x"][r]) < .5 for r in F1))
ARMS = {"vector": ("corrupted", None, None), "circuit_on": ("clean", "corrupted", [C] * N), "control_on": ("clean", "corrupted", [other() for _ in range(N)]), "circuit_off": ("corrupted", "clean", [C] * N), "control_off": ("corrupted", "clean", [other() for _ in range(N)])}; res, nxt, fr = [], {}, {}
for i, (arm, (run, src_, sets)) in enumerate(ARMS.items()):
    t = time.time(); A, fin, own, first = write([PR[run]] * N, put(sets, src_) if src_ else None, MAXN, SEED + i, steer="all" if run == "corrupted" else None); f = first.mean(0); nxt[arm] = words(f, 20); pl = plain(PR[run], A); q = [first[r, a[0]].item() for r, a in enumerate(A) if a]
    k = sum(a[0] == CH for a in A if a); e = first[:, CH]; z = (k - e.sum().item()) / max(1e-9, math.sqrt((e * (1 - e)).sum().item())); fr[arm] = dict(chinese_drawn=k, chinese_expected=e.sum().item(), z=z)
    for j, a in enumerate(A): txt = "The" + tok.decode(a, skip_special_tokens=True); res.append(dict(arm=arm, prompt_id="n235", sample_idx=j, prompt=QUESTION, run=run, second=tok.decode(a[:1]), response=txt, completion_token_ids=a, finish_reason=fin[j], broken=broken(txt, fin[j]), own=sum(own[j][1:]) / max(1, len(own[j]) - 1), plain=pl[j], parts=[list(x) for x in sets[j]] if arm.startswith("control") else None))
    x = [r for r in res if r["arm"] == arm]; md = lambda v: sorted(v)[len(v) // 2]; print(f"{arm:<22} ' Chinese' {100 * e.mean().item():5.1f} of 100 (drawn {k} of {N}, z {z:+.1f}) | next: {', '.join(f'{w!r} {p:.0f}' for w, p in list(nxt[arm].items())[:5])} | median words {md([len(r['response'].split()) for r in x])} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | log chance per piece, own {md([r['own'] for r in x]):.2f}, untouched Qwen {md([r['plain'] for r in x]):.2f} | {time.time() - t:.0f} s", flush=True)
import transformers
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "next": {"clean": words(F1["clean"], 20), "corrupted_exact": words(F1["corrupted"], 20), **nxt}, "drawn": fr, "circuit": [list(c) for c in C], "results": res}, open(ART / f"vec_causal_{mode}.json", "w"), ensure_ascii=False)
dx = X32["x"]["clean"] - X32["x"]["corrupted"]; want = {"circuit_on": X32["x"]["clean"] - X32["ours_together"][0] / 100 * dx, "circuit_off": X32["x"]["corrupted"] + X32["ours_together"][1] / 100 * dx}; check("switched on and off as in the exact tracing (log odds within 0.5)", all(abs(math.log(p / (100 - p)) - want[a]) < .5 for a in want for p in [nxt[a][" Chinese"]]))
def exact(k, p): f = lambda i: math.comb(N, i) * p ** i * (1 - p) ** (N - i); return min(1, 2 * min(sum(map(f, range(k + 1))), sum(map(f, range(k, N + 1)))))
check("the second word is drawn as its chance says (exact two-sided p above 0.003)", all(exact(v["chinese_drawn"], v["chinese_expected"] / N) > .003 for v in fr.values())); print(f"{mode} OK, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
