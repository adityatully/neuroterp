"""Exp 22 step 3j: where template tokens 2, 5 and 9 fetch the sentence, and which MLPs they need.
The answer never sees the sentence. Word 1 is chosen at token 9 as it is in that arm.
30 dev questions x 12 arms x 10 answers. HF model, sdpa, bfloat16, lm_head float32, T = 1, thinking off.
Modes: trial | full   -> ART/exp22/three_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 3405000, 1), "full": (2000, 3400000, 10)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms)))
GROUPS = {f"{a}_{b}": tuple(range(a, b + 1)) for a, b in ((0, 7), (8, 14), (15, 23))}; ALL = tuple(range(36))
THREE = (1, 4, 8); OTHER = (0, 2, 3, 5, 6, 7)
PARTS, KV = ("o", "down"), ("k", "v")
ARMS = {"nothing": ((), (), ()), "three": (ALL, (), ())}
ARMS.update({f"mlp_{g}_{name}": (ALL, GROUPS[g], tokens) for g in ("8_14", "15_23")
             for name, tokens in (("pair", THREE[:2]), ("nine", THREE[2:]), ("all3", THREE))})
ARMS.update({f"look_{g}": (ls, (), ()) for g, ls in GROUPS.items()})
ARMS["apart"] = (ALL, (), ())
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None, use_cache=False): return m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=use_cache)
logits = lambda h: h.float() @ U.T

def inputs(Q, a):
    assert not a or len(Q) == 1
    P = [PS[q] + a for q in Q]; L = max(map(len, P)); pad = [L - len(p) for p in P]
    ids = torch.tensor([[151643] * d + p for d, p in zip(pad, P)]); att = torch.tensor([[0] * d + [1] * len(p) for d, p in zip(pad, P)], device=cu, dtype=torch.bool)
    closed = (torch.ones(L, L, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]) | torch.eye(L, device=cu, dtype=torch.bool)
    e = L - len(a); every = closed.clone(); vis = att.clone()
    for r, q in enumerate(Q):
        s = pad[r] + S0[q]; closed[r, s + 10:, s:s + 10] = False; every[r, s + 10:, s:s + 10] = False; every[r, e - 9:e, s:s + 10] = True      # every: all 9 tokens may look, the answer may not
        vis[r, s:s + 10] = False
    return ids, closed[:, None], every[:, None], (att.long().cumsum(1) - 1).clamp(min=0), vis, slice(e - 9, e)

def run(data, look=(), read=(), put=None, ids=None, trace=False, use_cache=False, mask=None, changed=None):
    """Read or replace projection outputs at template positions, keyed by block and projection."""
    p, closed, every, pos, _, nine = data
    saved, states, hooks = {}, [], []; put = {} if put is None else put; look = set(look)
    if mask is not None: every = mask
    def record(h):     # question and template positions, without the sentence
        states.append(torch.cat((h[:, :nine.start - 10], h[:, nine]), dim=1))
    def layer(sees_sentence):
        def f(mod, args, kw):
            if sees_sentence: kw["attention_mask"] = every
            if trace: record(args[0] if args else kw["hidden_states"])
            return args, kw
        return f
    def projection(key):
        def f(mod, args, o):
            if key in put:
                tokens, source = put[key]
                if changed is not None: changed[key] = (o[:, nine][:, tokens] != source).any(dim=-1)
                o = o.clone(); o[:, nine][:, tokens] = source
            if key[1] in read: saved[key] = o[:, nine].clone()
            return o
        return f
    try:
        for l, b in enumerate(m.model.layers):
            if l in look or trace: hooks.append(b.register_forward_pre_hook(layer(l in look), with_kwargs=True))
            attn = b.self_attn
            for n, proj in zip((*PARTS, *KV), (attn.o_proj, b.mlp.down_proj, attn.k_proj, attn.v_proj)):
                if n in read or (l, n) in put: hooks.append(proj.register_forward_hook(projection((l, n))))
        if trace: hooks.append(m.model.norm.register_forward_pre_hook(lambda mod, args: record(args[0])))
        o = fwd(p if ids is None else ids, closed, pos, use_cache=use_cache)
    finally:
        for h in hooks: h.remove()
    return o, saved, torch.stack(states) if trace else None

def tomatoes_ids(Q, data):
    ids = data[0].clone(); e = data[5].stop
    for r, q in enumerate(Q): ids[r, e - len(PT[q]):e] = torch.tensor(PT[q])
    return ids

def restore(saved, frozen=OTHER, layers=(), tokens=()):
    put = {}
    for l in ALL:
        for n in PARTS:
            t = frozen + tokens if n == "down" and l in layers else frozen
            put[l, n] = t, saved[l, n][:, t]
    return put

def apart(data, base, saved, use_cache, trace=False):
    # All sources use the receiver's padding, positions, batch shape and answer prefix.
    _, _, _, _, _, nine = data
    first, raw, isolated = None, {}, {}
    for t in THREE:
        frozen = tuple(j for j in range(9) if j != t)
        changed = {} if trace else None
        o, kv, states = run(data, ALL, read=() if use_cache else KV,
                            put=restore(saved, frozen), use_cache=use_cache, trace=trace, changed=changed)
        if t == THREE[-1]: first = o.last_hidden_state[:, nine.stop - 1].clone()
        if trace: isolated[t] = states[..., t - 9, :].clone(), changed
        if use_cache:
            i = nine.start + t
            for target, source in zip(base.past_key_values.layers, o.past_key_values.layers):
                target.keys[:, :, i] = source.keys[:, :, i]
                target.values[:, :, i] = source.values[:, :, i]
        else:
            for key, v in kv.items(): raw.setdefault(key, []).append(v[:, t])
    if use_cache: return base, first, None, isolated
    put = restore(saved) | {key: (THREE, torch.stack(v, dim=1)) for key, v in raw.items()}
    o, _, states = run(data, put=put, use_cache=trace, trace=trace)
    return o, first, states, isolated

def prefill(data, arm, use_cache=False):
    look, layers, tokens = ARMS[arm]
    if arm == "nothing":
        o, _, _ = run(data, use_cache=use_cache)
    else:
        base, saved, _ = run(data, read=PARTS, use_cache=use_cache and arm == "apart")
        if arm == "apart": return apart(data, base, saved, use_cache)[:2]
        o, _, _ = run(data, look, put=restore(saved, layers=layers, tokens=tokens), use_cache=use_cache)
    return o, o.last_hidden_state[:, data[5].stop - 1]

@torch.no_grad()
def one_pass(q, a, arm):
    o, first = prefill(inputs([q], a), arm); h = o.last_hidden_state[0]; e = len(PS[q])
    h = torch.cat((first, h[e:-1]))
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h.split(256), torch.tensor(a, device=cu).split(256))])

@torch.no_grad()
def write(Q, arm, seed):
    n = len(Q); data = inputs(Q, []); o, first = prefill(data, arm, use_cache=True); h, c = first.contiguous(), o.past_key_values; del o, first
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
    data = inputs(IDS, []); nine = data[5]
    d = lambda u, v: (u.float() - v.float()).abs().max().item()
    min_token_change = lambda u, v: (u.float() - v.float()).abs().amax(dim=-1).min().item()
    B, nothing, b = run(data, read=(*PARTS, *KV), trace=True, use_cache=True)
    T, three, t = run(data, ALL, read=(*PARTS, *KV), put=restore(nothing), trace=True, use_cache=True)
    def cells(o, positions):
        return (v[:, :, positions] for layer in o.past_key_values.layers for v in (layer.keys, layer.values))
    def same_cells(a, ref, positions):
        return all(torch.equal(u, v) for u, v in zip(cells(a, positions), cells(ref, positions)))
    def sources_match_checks(changed, frozen, look):
        # Resetting attention at a frozen token also resets the input to its MLP.
        return (all(changed[l, "o"].all().item() for l in look)
                and all(not v[:, :frozen].any().item() and v[:, frozen:].all().item()
                        for (_, n), v in changed.items() if n == "down"))
    visible = [*range(nine.start - 10), *range(nine.start, nine.stop)]
    others = [nine.start + t for t in OTHER]; question = slice(nine.start - 10)
    ok = []
    for arm, look, ref, own, h in (("nothing", (), B, nothing, b), ("three", ALL, T, three, t)):
        o, _, restored = run(data, look, put=restore(own, tuple(range(9))), trace=True, use_cache=True)
        ok.append(check(f"{arm}: own o_proj and down_proj outputs put back change nothing",
                        torch.equal(restored, h) and same_cells(o, ref, visible)))
        put = (restore(nothing) if look else {}) | {k: (tuple(range(9)), own[k]) for k in own if k[1] in KV}
        o, _, replaced = run(data, look, put=put, trace=True, use_cache=True)
        ok.append(check(f"{arm}: own k_proj and v_proj outputs put back change nothing",
                        torch.equal(replaced, h) and same_cells(o, ref, visible)))
    every = tuple(l for ls in GROUPS.values() for l in ls) + tuple(range(24, 36))
    for name, look, ref, h in (("no block", (), B, b), ("all blocks", every, T, t)):
        o, _, state = run(data, look, put=restore(nothing), trace=True, use_cache=True)
        ok.append(check(f"looking in {name} = {'three' if look else 'nothing'} exactly",
                        torch.equal(state, h) and same_cells(o, ref, visible)))
    for arm in ARMS:
        look, layers, tokens = ARMS[arm]
        if arm == "nothing":
            o, h = B, b
        elif arm == "apart":
            o, first, h, isolated = apart(data, B, nothing, use_cache=False, trace=True)
            assembled, first_cached, _, _ = apart(data, run(data, use_cache=True)[0], nothing, use_cache=True)
            ok.append(check("apart: spliced and re-projected caches and word 1 match exactly",
                            same_cells(o, assembled, visible) and torch.equal(first, first_cached)))
            mask = data[1].clone(); mask[:, :, nine.stop - 1] = data[2][:, :, nine.stop - 1]
            t9, _, t9_states = run(data, ALL, mask=mask, trace=True, use_cache=True)
            x = d(isolated[8][0], t9_states[..., -1, :])
            ok.append(check(f"9 only: token 9 equals t9 in all blocks (difference {x:.4f})",
                            x == 0 and same_cells(o, t9, [nine.stop - 1])))
            a2, a5, a9 = (isolated[j][0] for j in THREE)
            ok.append(check("apart: token 2 is exactly as in three and tokens 5 and 9 differ",
                            torch.equal(a2, t[..., -8, :]) and same_cells(o, T, [nine.start + 1])
                            and min_token_change(a5[-1], t[-1, :, -5]) > 0
                            and min_token_change(a9[-1], t[-1, :, -1]) > 0))
            ok.append(check("apart: frozen attention outputs differ at each token and block, with MLP inputs already restored",
                            all(sources_match_checks(changed, 8, ALL) for _, changed in isolated.values())))
            zero = [nine.start + j for j in THREE]
            first_layer = lambda out: (out.past_key_values.layers[0].keys, out.past_key_values.layers[0].values)
            ok.append(check("apart: block 0 K/V match nothing and each inserted K/V differs in every later block",
                            all(torch.equal(u[:, :, zero], v[:, :, zero]) for u, v in zip(first_layer(o), first_layer(B)))
                            and torch.stack([(u != v).any(dim=(1, 3)) for u, v in zip(cells(o, zero), cells(B, zero))])
                            .reshape(36, 2, len(IDS), 3)[1:].all().item()))
        else:
            changed = {}
            o, _, h = run(data, look, put=restore(nothing, layers=layers, tokens=tokens),
                          trace=True, use_cache=True, changed=changed)
            ok.append(check(f"{arm}: exposed frozen attention and targeted MLP sources differ, with frozen MLP inputs already restored",
                            sources_match_checks(changed, len(OTHER), look)))
        ok.append(check(f"{arm}: OTHER tokens' keys, values and block outputs are exactly as in nothing",
                        same_cells(o, B, others) and torch.equal(h[..., -9:, :][:, :, OTHER], b[..., -9:, :][:, :, OTHER])))
        ok.append(check(f"{arm}: question tokens are exactly as in nothing",
                        same_cells(o, B, question) and torch.equal(h[..., :-9, :], b[..., :-9, :])))
        if layers:
            idx = [j - 9 for j in tokens]
            y = min_token_change(h[layers[-1] + 1, :, idx], t[layers[-1] + 1, :, idx])
            ok += [check(f"{arm}: all tokens before the first changed block are as in three",
                         torch.equal(h[:layers[0] + 1], t[:layers[0] + 1])),
                   check(f"{arm}: changed tokens after the last changed block differ from three (smallest {y:.4g})", y > 0)]
        if arm.startswith("look_"):
            idx = [j - 9 for j in THREE]
            ok.append(check(f"{arm}: the three tokens before the first look are as in nothing",
                            torch.equal(h[:look[0] + 1, :, idx], b[:look[0] + 1, :, idx])))
    pt = tomatoes_ids(IDS, data); o, saved, h = run(data, ids=pt, read=PARTS, trace=True, use_cache=True)
    unchanged = torch.equal(h, b) and same_cells(o, B, visible)
    y = min_token_change(run(data, ALL, ids=pt, put=restore(saved), trace=True)[2][-1, :, -9:][:, THREE], t[-1, :, -9:][:, THREE])
    ok.append(check(f"tomatoes leave nothing unchanged and change three (smallest {y:.4g})", unchanged and y > 0))
    return ok

res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; batches = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(batches):
        A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<13} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "tomatoes": TOM, "arms": {a: dict(look=ls, mlp=ms, mlp_tokens=ts) for a, (ls, ms, ts) in ARMS.items()}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/three_{mode}.json", "w"), ensure_ascii=False)
ok, T = [], IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0}
for arm in ARMS:
    diffs, ends = [], {a: [] for a in ("nothing", "three") if a != arm}
    for q in T:
        r = one[arm, q]; a = r["completion_token_ids"][:300]
        if not a: continue
        o = torch.tensor(r["own"][:300], device=cu); diffs.append((one_pass(q, a, arm) - o).abs())
        for end in ends: ends[end].append((one_pass(q, a, end) - o).abs())
    d = torch.cat(diffs).mean().item() if diffs else float("nan")
    w = {a: torch.cat(v).mean().item() if v else float("nan") for a, v in ends.items()}
    detail = ", ".join(f"as {a} {v:.3f}" for a, v in w.items())
    ok.append(check(f"{arm}: one pass without a cache gives the same log chances, {len(diffs)}/{len(T)} answers (mean difference {d:.3f}; {detail})", len(diffs) == len(T) and d < .08 and max(w.values()) > 2 * d))      # the larger one: an arm may do almost nothing
ok += exact()
required = ART / "exp22/required_full.json"
if required.exists():
    old = {r["prompt_id"]: r for r in json.loads(required.read_text())["results"]
           if r["arm"] == "three" and r["sample_idx"] == 0 and r["completion_token_ids"]}
    diffs = [(one_pass(q, old[q]["completion_token_ids"][:300], "three") -
              torch.tensor(old[q]["own"][:300], device=cu)).abs() for q in T if q in old]
    d = torch.cat(diffs).mean().item() if diffs else float("nan")
    ok.append(check(f"required three: {len(diffs)}/8 stored answers agree (mean difference {d:.4f})",
                    len(diffs) == 8 and d < .08))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
