"""Exp 22 step 3k: which attention blocks the nine template tokens need.
The answer never sees the sentence. Word 1 is chosen at token 9 as it is in that arm.
30 dev questions x 11 arms x 10 answers. HF model, sdpa, bfloat16, lm_head float32, T = 1, thinking off.
Modes: trial | full   -> ART/exp22/attend_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb
GROUPS = {f"{a}_{b}": tuple(range(a, b + 1)) for a, b in ((0, 7), (8, 14), (15, 23), (24, 35))}; ALL = tuple(range(36))
ARMS = {"nothing": (), "all": ()} | {
    f"{kind}_{g}": ls for kind in ("att", "pass") for g, ls in GROUPS.items()
} | {"pass_every": ALL}
PARTS, KV = ("o", "down"), ("k", "v")
EOS = (151645, 151643)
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

def attention_inputs(attn, q, k, v, rotary):
    shape = (*q.shape[:2], -1, attn.head_dim)
    q = attn.q_norm(q.view(shape)).transpose(1, 2)
    k = attn.k_norm(k.view(shape)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    return q, k, v.view(shape).transpose(1, 2)

def pass_rows(attn, kw, output, live, source, nine):
    # Qwen3Attention.forward (4.57.6), with the full sequence and the original mask.
    # The normal call already updated the cache. Only the returned rows are replaced.
    q, k, v = (live[n] for n in ("q", *KV))
    patched_k, patched_v = k.clone(), v.clone()
    patched_k[:, nine], patched_v[:, nine] = source
    rows = output.clone()
    sdpa = ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation]
    for j in range(nine.start + 1, nine.stop):
        patched_k[:, j], patched_v[:, j] = k[:, j], v[:, j]
        qj, kj, vj = attention_inputs(attn, q, patched_k, patched_v, kw["position_embeddings"])
        h, _ = sdpa(attn, qj, kj, vj, kw["attention_mask"], dropout=0.0,
                    scaling=attn.scaling, sliding_window=attn.sliding_window)
        rows[:, j] = attn.o_proj.forward(h.reshape(*q.shape[:2], -1).contiguous())[:, j]
        patched_k[:, j], patched_v[:, j] = (x[:, j - nine.start] for x in source)
    return rows

def run(data, look=(), read=(), put=None, passing=(), source=None, ids=None, trace=False,
        use_cache=False, changed=None):
    """Read or replace template projections. Record block inputs and the last block output."""
    p, closed, every, pos, _, nine = data
    saved, states, hooks, live = {}, [], [], {}
    put = {} if put is None else put
    read = set(read)

    def layer(sees_sentence):
        def f(mod, args, kw):
            if sees_sentence: kw["attention_mask"] = every
            if trace: states.append((args[0] if args else kw["hidden_states"]).cpu())
            return args, kw
        return f

    def projection(key, capture):
        def f(mod, args, o):
            if key in put:
                tokens, src = put[key]
                if changed is not None: changed[key] = (o[:, nine][:, tokens] != src).any(dim=-1)
                o = o.clone(); o[:, nine][:, tokens] = src
            if key in read: saved[key] = o[:, nine].clone()
            if capture: live[key[1]] = o
            return o
        return f

    def pass_hook(l):
        def f(attn, args, kw, output):
            src = tuple(source[l, n] for n in KV)
            rows = pass_rows(attn, kw, output[0], live, src, nine)
            if changed is not None:
                for n, s in zip(KV, src): changed[l, n] = (live[n][:, nine] != s).any(dim=-1)
                changed[l, "rows"] = torch.equal(rows, output[0])
                _, k, v = attention_inputs(attn, *(live[n] for n in ("q", *KV)), kw["position_embeddings"])
                changed[l, "live"] = tuple(x[:, :, nine].clone() for x in (k, v))
            live.clear()
            return rows, output[1]
        return f

    try:
        for l, b in enumerate(m.model.layers):
            if l in look or trace: hooks.append(b.register_forward_pre_hook(layer(l in look), with_kwargs=True))
            attn = b.self_attn
            for n, proj in zip(("q", *KV, *PARTS), (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, b.mlp.down_proj)):
                key = l, n
                capture = l in passing and n in ("q", *KV)
                if key in read or key in put or capture: hooks.append(proj.register_forward_hook(projection(key, capture)))
            if l in passing: hooks.append(attn.register_forward_hook(pass_hook(l), with_kwargs=True))
        if trace: hooks.append(m.model.norm.register_forward_pre_hook(lambda mod, args: states.append(args[0].cpu())))
        o = fwd(p if ids is None else ids, closed, pos, use_cache=use_cache)
    finally:
        for h in hooks: h.remove()
    return o, saved, states

def restore(saved, layers, parts=PARTS, tokens=tuple(range(9))):
    return {(l, n): (tokens, saved[l, n][:, tokens]) for l in layers for n in parts}

def tomatoes_ids(Q, data):
    ids = data[0].clone(); e = data[5].stop
    for r, q in enumerate(Q): ids[r, e - len(PT[q]):e] = torch.tensor(PT[q])
    return ids

def intervene(data, arm, source, **kw):
    ls = ARMS[arm]
    if arm.startswith("att_"):
        return run(data, ALL, put=restore(source, ls, ("o",)), **kw)
    return run(data, () if arm == "nothing" else ALL, passing=ls, source=source, **kw)

def prefill(data, arm, use_cache=False):
    ls = ARMS[arm]
    parts = ("o",) if arm.startswith("att_") else KV
    source = run(data, read=((l, n) for l in ls for n in parts))[1] if ls else None
    return intervene(data, arm, source, use_cache=use_cache)[0]

@torch.no_grad()
def one_pass(q, a, arm):
    o = prefill(inputs([q], a), arm); h = o.last_hidden_state[0]; e = len(PS[q])
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h[e - 1:-1].split(256), torch.tensor(a, device=cu).split(256))])

@torch.no_grad()
def write(Q, arm, seed):
    n = len(Q); data = inputs(Q, []); o = prefill(data, arm, use_cache=True); h, c = o.last_hidden_state[:, -1].contiguous(), o.past_key_values; del o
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
    question = slice(nine.start - 10); sentence = slice(question.stop, nine.start)
    visible = [*range(question.stop), *range(nine.start, nine.stop)]
    read = [(l, n) for l in ALL for n in (*PARTS, *KV)]
    B, nothing, b = run(data, read=read, trace=True, use_cache=True)
    T, own_all, t = run(data, ALL, read=read, trace=True, use_cache=True)
    same = lambda a, ref, cols: all(torch.equal(x[:, cols], y[:, cols]) for x, y in zip(a, ref))
    differs = lambda x, y: (x != y).any(dim=-1).all().item()

    def kv(o, l, cols):
        layer = o.past_key_values.layers[l]
        return tuple(v[:, :, cols] for v in (layer.keys, layer.values))

    def same_cache(a, ref, cols):
        return all(torch.equal(x, y) for l in ALL for x, y in zip(kv(a, l, cols), kv(ref, l, cols)))

    ok = []
    for arm, look, ref, own, h in (("nothing", (), B, nothing, b), ("all", ALL, T, own_all, t)):
        o, _, states = run(data, look, put=restore(own, ALL, ("o",)), trace=True, use_cache=True)
        ok.append(check(f"{arm} own o_proj outputs put back change nothing",
                        same(states, h, slice(None)) and same_cache(o, ref, slice(None))
                        and torch.equal(o.last_hidden_state, ref.last_hidden_state)))
        changed = {}
        o, _, states = run(data, look, passing=ALL, source=own, trace=True, use_cache=True, changed=changed)
        ok.append(check(f"{arm} own K/V recomputation changes nothing in all blocks",
                        all(changed[l, "rows"] for l in ALL) and same(states, h, slice(None))
                        and same_cache(o, ref, slice(None)) and torch.equal(o.last_hidden_state, ref.last_hidden_state)))
    frozen = run(data, ALL, put=restore(nothing, ALL, tokens=(0,)), trace=True, use_cache=True)[2]
    for arm, ls in ARMS.items():
        changed = {}
        if arm == "nothing": o, h = B, b
        elif arm == "all": o, h = T, t
        else: o, _, h = intervene(data, arm, nothing, trace=True, use_cache=True, changed=changed)
        ok += [check(f"{arm} question tokens exactly as in nothing", same(h, b, question) and same_cache(o, B, question)),
               check(f"{arm} sentence tokens exactly as in all", same(h, t, sentence) and same_cache(o, T, sentence))]
        if not ls: continue
        passing = arm.startswith("pass_")
        tokens = slice(nine.start + passing, nine.stop)
        ok += [check(f"{arm} all nine before block {ls[0]} exactly as in all",
                     same(h[:ls[0] + 1], t[:ls[0] + 1], nine)),
               check(f"{arm} affected tokens after block {ls[-1]} differ from all",
                     differs(h[ls[-1] + 1][:, tokens], t[ls[-1] + 1][:, tokens]))]
        if arm == "att_0_7":
            end = ls[-1] + 2
            ok.append(check(f"{arm} all nine exactly as in nothing through block {ls[-1]}", same(h[:end], b[:end], nine)))
        if not passing:
            ok.append(check(f"{arm} live o_proj differs from the source at every changed block and token",
                            all(changed[l, "o"].all().item() for l in ls)))
            continue
        ok += [check(f"{arm} token 1 exactly as in all in every block", same(h, t, nine.start)),
               check(f"{arm} live K/V differs from the source at every changed block and token after block 0",
                     all(changed[l, n].all().item() for l in ls if l != 0 for n in KV))]
        if 0 in ls:
            ok.append(check(f"{arm} block 0 live K/V equals the source",
                            all(not changed[0, n].any().item() for n in KV)))
        first = next(l for l in ls if l != 0)
        for l in (first, ALL[-1]) if arm == "pass_every" else (first,):
            actual = kv(o, l, nine)
            ok.append(check(f"{arm} block {l} answer cache holds live K/V and differs from nothing",
                            o.past_key_values.get_seq_length(l) == data[0].shape[1]
                            and all(torch.equal(x, y) for x, y in zip(actual, changed[l, "live"]))
                            and all(differs(x.transpose(1, 2).flatten(2), y.transpose(1, 2).flatten(2))
                                    for x, y in zip(actual, kv(B, l, nine)))))
        if arm == "pass_every":
            ok.append(check("pass_every token 2 exactly as in all with token 1 restored",
                            same(h, frozen, nine.start + 1)))
    pt = tomatoes_ids(IDS, data)
    o, _, h = run(data, ids=pt, trace=True, use_cache=True)
    tomatoes_all = run(data, ALL, ids=pt, trace=True)[2]
    ok.append(check("tomatoes leave nothing unchanged and change all",
                    same(h, b, visible) and same_cache(o, B, visible)
                    and torch.equal(o.last_hidden_state[:, visible], B.last_hidden_state[:, visible])
                    and differs(tomatoes_all[-1][:, nine], t[-1][:, nine])))
    return ok

def main():
    global MAXN, cu, m, U, emb, PS, PT, S0, IDS
    sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
    assert transformers.__version__ == "4.57.6"
    mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 3505000, 1), "full": (2000, 3500000, 10)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
    free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
    SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
    allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
    AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
    assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
    chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
    S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms)))
    m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
    ok = exact()
    if not all(ok):
        print(f"{mode} NOT OK")
        return 1
    res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; batches = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
    for i, arm in enumerate(ARMS):
        t = time.time()
        for b, js in enumerate(batches):
            A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
            for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
            torch.cuda.empty_cache()
        x = [r for r in res if r["arm"] == arm]; print(f"{arm:<13} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
    json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "tomatoes": TOM, "arms": {a: dict(look=ALL if a != 'nothing' else (), att=ls if a.startswith('att_') else (), passing=ls if a.startswith('pass_') else ()) for a, ls in ARMS.items()}, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/attend_{mode}.json", "w"), ensure_ascii=False)
    T = IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0}
    for arm in ARMS:
        diffs, ends = [], {a: [] for a in ("nothing", "all") if a != arm}
        for q in T:
            r = one[arm, q]; a = r["completion_token_ids"][:300]
            if not a: continue
            o = torch.tensor(r["own"][:300], device=cu); diffs.append((one_pass(q, a, arm) - o).abs())
            for end in ends: ends[end].append((one_pass(q, a, end) - o).abs())
        d = torch.cat(diffs).mean().item() if diffs else float("nan")
        w = {a: torch.cat(v).mean().item() if v else float("nan") for a, v in ends.items()}
        detail = ", ".join(f"as {a} {v:.3f}" for a, v in w.items())
        ok.append(check(f"{arm}: one pass without a cache gives the same log chances, {len(diffs)}/{len(T)} answers (mean difference {d:.3f}; {detail})", len(diffs) == len(T) and d < .08 and max(w.values()) > 2 * d))      # the larger one: an arm may do almost nothing
    together = ART / "exp22/together_full.json"
    if together.exists():
        old = {(r["arm"], r["prompt_id"]): r for r in json.loads(together.read_text())["results"]
               if r["arm"] in ("all", "nothing") and r["sample_idx"] == 0 and r["completion_token_ids"]}
        for arm in ("all", "nothing"):
            diffs = [(one_pass(q, old[arm, q]["completion_token_ids"][:300], arm) -
                      torch.tensor(old[arm, q]["own"][:300], device=cu)).abs() for q in T if (arm, q) in old]
            d = torch.cat(diffs).mean().item() if diffs else float("nan")
            ok.append(check(f"together {arm} {len(diffs)}/8 stored answers agree (mean difference {d:.4f})",
                            len(diffs) == 8 and d < .08))
    print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return int(not all(ok))

if __name__ == "__main__": sys.exit(main())
