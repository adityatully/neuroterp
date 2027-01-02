"""Exp 22 step 3g: what the answer reads at the 9 template tokens, in all 36 blocks.
As in allA, keep the sentence slots at the same positions. Without = the sentence is masked;
with = all 9 tokens see it in the source pass. The receiver and answer never see it.
Word 1 always comes from the receiver's own unmodified no-sentence run.
Modes: trial | full   -> ART/exp22/swap_<mode>.json"""
import json, random, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 3205000, 1), "full": (2000, 3200000, 10)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms)))
ARMS = ("nothing", "own", "other_without", "other_with")

def pairings(ids, area):
    """Five perfect matchings of receivers to senders, removing each used edge."""
    rng = random.Random(450); pairs = {q: [] for q in ids}
    for _ in range(5):
        matched = {}; choices = {}
        for q in ids:
            xs = [x for x in ids if area[x] != area[q] and x not in pairs[q]]
            choices[q] = rng.sample(xs, len(xs))
        def place(q, seen):
            for x in choices[q]:
                if x in seen: continue
                seen.add(x)
                if x not in matched or place(matched[x], seen):
                    matched[x] = q; return True
            return False
        for q in rng.sample(ids, len(ids)):
            assert place(q, set()), q
        for x, q in matched.items(): pairs[q].append(x)
    return pairs

PAIRS = pairings(IDS, AREA); ROW = {q: i for i, q in enumerate(IDS)}
sender = lambda q, j: PAIRS[q][j % 5]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None, use_cache=False): return m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=use_cache)
logits = lambda h: h.float() @ U.T

def inputs(Q, P, a=(), see=False):
    assert not a or len(Q) == 1
    L = max(len(P[q]) for q in Q); pad = [L - len(P[q]) for q in Q]; e = L; L += len(a)
    ids = torch.tensor([[EOS[1]] * d + P[q] + list(a) for q, d in zip(Q, pad)])
    att = torch.arange(L, device=cu)[None] >= torch.tensor(pad, device=cu)[:, None]
    mask = (torch.ones(L, L, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]) | torch.eye(L, device=cu, dtype=torch.bool)
    vis = att.clone(); s = e - 19
    mask[:, e if see else e - 9:, s:s + 10] = False; vis[:, s:s + 10] = False
    return ids, mask[:, None], (att.long().cumsum(1) - 1).clamp(min=0), vis, slice(e - 9, e)

def project(data, put=None, grab=False, cache=False):
    ids, mask, pos, _, nine = data; got, hooks = [], []
    def hook(l, n):
        def f(mod, args, out):
            if grab: got.append(out[:, nine].clone())
            if put is not None:
                out = out.clone(); out[:, nine] = put[:, l, n]; return out
        return f
    try:
        if grab or put is not None:
            for l, b in enumerate(m.model.layers):
                for n, proj in enumerate((b.self_attn.k_proj, b.self_attn.v_proj)):
                    hooks.append(proj.register_forward_hook(hook(l, n)))
        o = fwd(ids, mask, pos, use_cache=cache)
    finally:
        for h in hooks: h.remove()
    return o, torch.stack(got, dim=1).unflatten(1, (36, 2)) if grab else None

# Fix the padded shape for all source passes; each row still uses its own question and position IDs.
# Keep the projection outputs in bf16, with no subtraction or reverse rotary. Reuse the exact
# same tensors for sampling and no-cache scoring, applying k_norm and rotary at Y's positions.
with torch.no_grad():
    data = inputs(IDS, PS); base, B = project(data, grab=True, cache=True)
    _, A = project(inputs(IDS, PS, see=True), grab=True)
    td = inputs(IDS, PT); tom, TB = project(td, grab=True, cache=True)
    _, TA = project(inputs(IDS, PT, see=True), grab=True)
    rotary = tuple(x[:, data[4]] for x in m.model.rotary_emb(base.last_hidden_state, data[2]))
    first = logits(base.last_hidden_state[:, -1].contiguous()).log_softmax(-1)
    tom_first = logits(tom.last_hidden_state[:, -1].contiguous()).log_softmax(-1)

def source(arm, Q, X, tomatoes=False):
    pool = (TA if tomatoes else A) if arm in ("own", "other_with") else (TB if tomatoes else B)
    return pool[[ROW[q] for q in (X if arm.startswith("other") else Q)]]

def prefill(Q, X, arm, tomatoes=False, put_back=False, trace=False):
    rows = [ROW[q] for q in Q]; raw = tom if tomatoes else base; lp = (tom_first if tomatoes else first)[rows]
    pos, vis, nine = data[2][rows], data[3][rows], data[4]; c = DynamicCache(); expected = []
    put = source(arm, Q, X, tomatoes) if arm != "nothing" or put_back else None
    if put is not None: cos, sin = (x[rows] for x in rotary)
    for l, (block, layer) in enumerate(zip(m.model.layers, raw.past_key_values.layers)):
        k, v = layer.keys[rows], layer.values[rows]
        if put is not None:
            shape = (len(rows), 9, k.shape[1], k.shape[-1]); key, value = (p.reshape(shape) for p in put[:, l].unbind(1))
            key = block.self_attn.k_norm(key).transpose(1, 2); value = value.transpose(1, 2)
            _, key = apply_rotary_pos_emb(key, key, cos, sin)
            k[:, :, nine], v[:, :, nine] = key, value
            if trace: expected.append((key, value))
        c.update(k, v, l)
    return lp, c, pos[:, -1:], vis, expected

def step(t, c, p, vis):
    vis = torch.cat([vis, vis.new_ones(len(vis), 1)], 1); p = p + 1
    o = fwd(t[:, None], vis[:, None, None], p, c, use_cache=True)
    return logits(o.last_hidden_state[:, -1]).log_softmax(-1), o.past_key_values, p, vis

@torch.no_grad()
def write(Q, X, arm, seed):
    lp, c, p, vis, _ = prefill(Q, X, arm)
    g = torch.Generator(cu).manual_seed(seed); rows, out, own, fin = torch.arange(len(Q), device=cu), [[] for _ in Q], [[] for _ in Q], ["length"] * len(Q)
    for i in range(MAXN):
        t = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; w = lp.gather(1, t[:, None])[:, 0]; stop = (t == EOS[0]) | (t == EOS[1])
        for r, a, b, s in zip(rows.tolist(), t.tolist(), w.tolist(), stop.tolist()):
            if s: fin[r] = "stop"
            else: out[r].append(a); own[r].append(b)
        if i + 1 == MAXN: break
        if stop.any():
            k = (~stop).nonzero()[:, 0]; rows, t, vis, p = rows[k], t[k], vis[k], p[k]
            if len(k) == 0: break
            c.batch_select_indices(k)
        lp, c, p, vis = step(t, c, p, vis)
    return out, fin, own

@torch.no_grad()
def one_pass(q, x, a, arm, lp0):
    # With no cache the hooks also affect the template's own attention. Its hidden
    # states cannot leak to the answer: its K/V are overwritten again at every block.
    d = inputs([q], PS, a); h = project(d, put=source(arm, [q], [x]))[0].last_hidden_state[0]
    lp = [lp0[ROW[q], a[0]].reshape(1)]
    for u, v in zip(h[d[4].stop:-1].split(256), torch.tensor(a[1:], device=cu).split(256)):
        if len(v): lp.append(logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0])
    return torch.cat(lp)

@torch.no_grad()
def exact():
    def kv(c): return [(l.keys, l.values) for l in c.layers]
    def diff(a, b): return (a.float() - b.float()).abs().amax().item()
    Q = IDS; X = [sender(q, 0) for q in Q]; nine = data[4]; front = slice(None, nine.start)
    lp, c, p, vis, _ = prefill(Q, X, "nothing"); _, cb, _, _, _ = prefill(Q, X, "nothing", put_back=True)
    x = max(diff(u, v) for us, vs in zip(kv(c), kv(cb)) for u, v in zip(us, vs))
    t = lp.argmax(-1); lp1 = step(t, c, p, vis)[0]; y = diff(lp1, step(t, cb, p, vis)[0])
    ok = [check(f"own no-sentence cells = no patch (cache {x:.4f}, next log chances {y:.4f})", x == y == 0)]

    def differs(a, b): return (a != b).any(dim=(1, 4)).all().item()   # each K and V at each of the 9 tokens, in every row
    ok += [check("with differs from without at each token", differs(A, B)),
           check("X differs from Y at each token, both with and without",
                 all(differs(pool, pool[[ROW[sender(q, j)] for q in Q]]) for pool in (A, B) for j in range(5)))]
    baseline = kv(base.past_key_values)
    for arm in ARMS:
        installed, unchanged, same_first = True, True, True
        for j in range(1 if arm in ("nothing", "own") else 5):
            lp, c, p, vis, expected = prefill(Q, [sender(q, j) for q in Q], arm, put_back=True, trace=True)
            installed &= all(torch.equal(u[:, :, nine], v) for us, vs in zip(kv(c), expected) for u, v in zip(us, vs))
            unchanged &= all(torch.equal(u[:, :, front], v[:, :, front]) for us, vs in zip(kv(c), baseline) for u, v in zip(us, vs))
            same_first &= torch.equal(lp, first)
        # Verify the layout and receiver rotary against Qwen's forward on the very same inputs.
        ref = project(data, put=source(arm, Q, X), cache=True)[0].past_key_values
        _, c, _, _, _ = prefill(Q, X, arm)
        installed &= all(torch.equal(u[:, :, nine], v[:, :, nine]) for us, vs in zip(kv(c), kv(ref)) for u, v in zip(us, vs))
        ok += [check(f"{arm}: all 36 blocks contain the source at Y's positions and Y's own question cache", installed and unchanged),
               check(f"{arm}: word 1 log chances equal nothing exactly", same_first)]
        lp, c, p, vis, _ = prefill(Q, X, arm); lt, ct, pt, vt, _ = prefill(Q, X, arm, tomatoes=True)
        blind = arm in ("nothing", "other_without")
        if blind:
            visible = vis[:, None, :, None]
            cells_ok = all(not ((u != v) & visible).any().item() for us, vs in zip(kv(c), kv(ct)) for u, v in zip(us, vs))
        else:
            cells_ok = differs(source(arm, Q, X), source(arm, Q, X, tomatoes=True))
        delta = (step(t, c, p, vis)[0] - step(t, ct, pt, vt)[0]).abs().amax(dim=1)
        ok.append(check(f"{arm}: tomatoes {'leave unchanged' if blind else 'change'} cells read by the answer and the next log chances (range {delta.min().item():.4f} to {delta.max().item():.4f})",
                        cells_ok and torch.equal(lp, lt) and bool((delta == 0 if blind else delta > 0).all())))
    ok.append(check("different areas, five uses per sender, no repeated pair",
                    all(len(xs) == len(set(xs)) == 5 and all(AREA[q] != AREA[x] for x in xs) for q, xs in PAIRS.items())
                    and Counter(x for xs in PAIRS.values() for x in xs) == dict.fromkeys(Q, 5)))
    return ok

res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; batches = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(batches):
        X = [sender(q, j) for q, j in js]; answers, fin, own = write([q for q, _ in js], X, arm, SEED + 10 * i + b)
        for r, ((q, j), x) in enumerate(zip(js, X)):
            txt = tok.decode(answers[r], skip_special_tokens=True)
            res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], sender_id=x, sender_question=G[x]["question"], response=txt, completion_token_ids=answers[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<13} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "tomatoes": TOM, "arms": ARMS, "pairs": PAIRS, "pair_seed": 450, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/swap_{mode}.json", "w"), ensure_ascii=False)
ok = exact(); T = {(q, i % min(5, REP)) for i, q in enumerate(IDS[::4])}
with torch.no_grad(): lp0 = logits(project(data)[0].last_hidden_state[:, -1].contiguous()).log_softmax(-1)
for arm in ARMS:
    diffs = {end: [] for end in ARMS}
    for r in res:
        q, j, x = r["prompt_id"], r["sample_idx"], r["sender_id"]
        if r["arm"] != arm or (q, j) not in T or len(r["own"]) < 2: continue
        a = r["completion_token_ids"][:300]; o = torch.tensor(r["own"][:300], device=cu)
        for end in ARMS: diffs[end].append((one_pass(q, x, a, end, lp0) - o).abs())
    d = {end: torch.cat(v).mean().item() if v else float("nan") for end, v in diffs.items()}
    detail = ", ".join(f"as {end} {v:.3f}" for end, v in d.items())
    ok.append(check(f"{arm}: no-cache log chances, {len(diffs[arm])}/{len(T)} answers (mean differences {detail})",
                    len(diffs[arm]) == len(T) and d[arm] < .08 and all(v > 2 * d[arm] for end, v in d.items() if end != arm)))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
