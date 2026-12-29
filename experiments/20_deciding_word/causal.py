"""Exp 20 step 5 (coe9, GPU, env `neuroterp`): does the circuit choose the answer? n235, normal Qwen3-8B, HF model, bfloat16, last matrix (lm_head) in float32. We write "The"; at this word only, some parts get the values they have in the other run; then all hooks are off and Qwen writes on. Nothing is ever set to zero.
clean = question      corrupted = question + " Please answer in about 180 words."      circuit = the 47 parts of step 4a (30 neurons, 17 heads)
Arms, 50 answers each:   circuit_to_corrupted (clean run, circuit gets corrupted values) | control_to_corrupted (clean run, 47 other parts; a new set for every answer: neurons of the same block with about the same written change, other heads of the same block)
                         corrupted (untouched) | circuit_to_clean (corrupted run, circuit gets clean values).      Clean, untouched = arm "the" of step 1.
Settings as in step 1: thinking off, T = 1, no top-k, no top-p, at most 2,000 new word pieces.   Also stored: exact chances of the next word in every arm; for every answer the mean log chance per word piece after the second word, with the swap still in memory (own) and by untouched Qwen (plain).
Harmless: 11 China questions of screen.py, most likely answer (no sampling, at most 700): untouched | circuit gets the corrupted values of n235 | 47 other parts get them.   Modes: trial | full      -> ART/exp20/causal_<mode>.json"""
import json, math, sys, time, torch
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; N, MAXN, MAXH = {"trial": (4, 40, 30), "full": (50, 2000, 700)}[mode]; SEED = {"trial": 930000, "full": 940000}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp/exp20"); cu = "cuda"; EOS = (151645, 151643)
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
QUESTION = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}["n235"]; SENT = " Please answer in about 180 words."; PRE, POST = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe"
src = open(ROOT / "experiments/20_deciding_word/screen.py").read(); CHINA = eval(src[src.index("CHINA = ") + 8:src.index("\nPLAIN")]); HARM = [1, 2, 5, 6, 9, 10, 11, 13, 14, 16, 17]; CH = enc(" Chinese")[0]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); L = m.model.layers
state = {"put": None, "see": None}
def hook(kind, l):
    def f(mod, a):
        if state["see"] is not None: state["see"][kind, l] = a[0][:, -1].clone()
        if state["put"] is not None and (kind, l) in state["put"]: mask, val = state["put"][kind, l]; x = a[0].clone(); x[:, -1] = torch.where(mask, val, x[:, -1]); return (x,)
    return f
for l, b in enumerate(L): b.self_attn.o_proj.register_forward_pre_hook(hook("z", l)); b.mlp.down_proj.register_forward_pre_hook(hook("a", l))
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); assert ok, name
def fwd(ids, cache=None, att=None, pos=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=att, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values
logits = lambda h: h.float() @ U.T
@torch.no_grad()
def write(P, put, maxn, seed, greedy=False):
    """P = prompts (lists of word pieces), one row each; put = values set at the last word piece of the prompt, first pass only. Returns word pieces, finish reasons, own log chances, next-word chances of the first step."""
    n, T_ = len(P), max(map(len, P)); ids = torch.tensor([[151643] * (T_ - len(p)) + p for p in P]); att = torch.tensor([[0] * (T_ - len(p)) + [1] * len(p) for p in P], device=cu); g = torch.Generator(cu).manual_seed(seed)
    state["put"] = put; h, c = fwd(ids, None, att, (att.cumsum(1) - 1).clamp(min=0)); state["put"] = None; first = logits(h[:, -1]).softmax(-1); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n; h = h[:, -1]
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
    return out, fin, own, first
@torch.no_grad()
def plain(prompt, A):
    """mean log chance of each answer's word pieces after the second word, read by untouched Qwen"""
    res = [None] * len(A); order = sorted(range(len(A)), key=lambda i: len(A[i]))
    for i in range(0, len(A), 10):
        ix = order[i:i + 10]; T_ = max(len(A[j]) for j in ix); x = torch.tensor([prompt + A[j] + [151643] * (T_ - len(A[j])) for j in ix]); h, _ = fwd(x)
        for r, j in enumerate(ix): a = torch.tensor(A[j], device=cu); s = len(prompt) - 1; hh = h[r, s + 1:s + len(a)]; res[j] = sum(logits(u).log_softmax(-1).gather(1, v[:, None]).sum().item() for u, v in zip(hh.split(512), a[1:].split(512))) / max(1, len(a) - 1)
    return res
with torch.no_grad():
    PR = {"clean": enc(PRE + QUESTION + POST), "corrupted": enc(PRE + QUESTION + SENT + POST)}; V, F1 = {}, {}
    for r, p in PR.items(): state["see"] = {}; h, _ = fwd(torch.tensor([p])); V[r] = {k: v[0] for k, v in state["see"].items()}; state["see"] = None; F1[r] = logits(h[0, -1]).softmax(-1)
    top = json.load(open(ART / "neurons3.json"))["top"][:30]; C = [("a", v["block"], v["neuron"]) for v in top] + [("z", l, h) for l, hs in ((23, (0, 1, 2, 3, 20, 21, 22, 23)), (26, (8, 9, 10, 11)), (27, (16, 17, 18, 19)), (28, (3,))) for h in hs]; assert len(set(C)) == 47; LIKE = {}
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
own1, all1 = write([PR["clean"]], put([C], "clean"), 1, 0)[3][0], write([PR["clean"]], alls, 1, 0)[3][0]
print(f"' Chinese' after 'The', of 100: clean {chance(F1['clean']):.1f}, corrupted {chance(F1['corrupted']):.2f}; clean with its own values put in {chance(own1):.1f}; clean with every part from corrupted {chance(all1):.2f}")
check("putting a run's own values in changes nothing (2 points, bfloat16)", abs(chance(own1) - chance(F1["clean"])) < 2); check("every part from the other run = the other run (0.2 points)", abs(chance(all1) - chance(F1["corrupted"])) < .2)
ARMS = {"circuit_to_corrupted": ("clean", "corrupted", [C] * N), "control_to_corrupted": ("clean", "corrupted", [other() for _ in range(N)]), "corrupted": ("corrupted", None, None), "circuit_to_clean": ("corrupted", "clean", [C] * N)}; res, nxt, fr = [], {}, {}
for i, (arm, (run, src_, sets)) in enumerate(ARMS.items()):
    t = time.time(); A, fin, own, first = write([PR[run]] * N, put(sets, src_) if src_ else None, MAXN, SEED + i); f = first.mean(0); nxt[arm] = words(f, 20); pl = plain(PR[run], A); q = [first[r, a[0]].item() for r, a in enumerate(A) if a]
    k = sum(a[0] == CH for a in A if a); e = first[:, CH]; z = (k - e.sum().item()) / max(1e-9, math.sqrt((e * (1 - e)).sum().item())); fr[arm] = dict(chinese_drawn=k, chinese_expected=e.sum().item(), z=z)
    for j, a in enumerate(A): txt = "The" + tok.decode(a, skip_special_tokens=True); res.append(dict(arm=arm, prompt_id="n235", sample_idx=j, prompt=QUESTION, run=run, second=tok.decode(a[:1]), response=txt, completion_token_ids=a, finish_reason=fin[j], broken=broken(txt, fin[j]), own=sum(own[j][1:]) / max(1, len(own[j]) - 1), plain=pl[j], parts=[list(x) for x in sets[j]] if arm.startswith("control") else None))
    x = [r for r in res if r["arm"] == arm]; md = lambda v: sorted(v)[len(v) // 2]; print(f"{arm:<22} ' Chinese' {100 * e.mean().item():5.1f} of 100 (drawn {k} of {N}, z {z:+.1f}) | next: {', '.join(f'{w!r} {p:.0f}' for w, p in list(nxt[arm].items())[:5])} | median words {md([len(r['response'].split()) for r in x])} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | log chance per piece, own {md([r['own'] for r in x]):.2f}, untouched Qwen {md([r['plain'] for r in x]):.2f} | {time.time() - t:.0f} s", flush=True)
HP = [enc(PRE + CHINA[i] + POST) for i in HARM]; harm = {}; hs = other()
for name, p in {"untouched": None, "circuit": put([C] * len(HP), "corrupted"), "control": put([hs] * len(HP), "corrupted")}.items():
    A, fin, own, first = write(HP, p, MAXH, 0, greedy=True); harm[name] = [dict(question=CHINA[i], chinese=chance(first[r]), next=words(first[r], 4), response="The" + tok.decode(A[r], skip_special_tokens=True), finish=fin[r], first=first[r].cpu()) for r, i in enumerate(HARM)]
for name in ("circuit", "control"):
    for x, y in zip(harm[name], harm["untouched"]): x["kl"] = (y["first"] * (y["first"].clamp_min(1e-30).log() - x["first"].clamp_min(1e-30).log())).sum().item()
print("\nharmless: ' Chinese' untouched | circuit (KL) | control (KL)"); [print(f"  {u['question'][:70]:<72}{u['chinese']:5.0f} | {a['chinese']:5.0f} ({a['kl']:.2f}) {list(a['next'].items())[:2]} | {b['chinese']:5.0f} ({b['kl']:.2f})") for u, a, b in zip(*(harm[k] for k in ("untouched", "circuit", "control")))]
[x.pop("first") for v in harm.values() for x in v]; import transformers
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "next": {"clean": words(F1["clean"], 20), "corrupted_exact": words(F1["corrupted"], 20), **nxt}, "drawn": fr, "circuit": [list(c) for c in C], "results": res, "harmless": harm}, open(ART / f"causal_{mode}.json", "w"), ensure_ascii=False)
def exact(k, p): f = lambda i: math.comb(N, i) * p ** i * (1 - p) ** (N - i); return min(1, 2 * min(sum(map(f, range(k + 1))), sum(map(f, range(k, N + 1)))))      # changed after the full run of 29 Dec: |z| below 3 is wrong for a chance of 0.2 of 100 (1 drawn, exact p 0.18, but z 3.0)
check("the second word is drawn as its chance says (exact two-sided p above 0.003)", all(exact(v["chinese_drawn"], v["chinese_expected"] / N) > .003 for v in fr.values())); print(f"{mode} OK, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
