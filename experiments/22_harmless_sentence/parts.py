"""Exp 22 step 3d part 2 (coe9, GPU, env `neuroterp`): ACTIVATION PATCHING of groups of parts, measured on whole answers. Which parts make the 9 template tokens open Qwen up?
Run A: the 9 tokens saw the 180-word sentence. Run B: they did not. The answer never sees the sentence, in no arm. Part = output of the attention (o_proj) or the MLP (down_proj) of one block, put in at ALL 9 tokens at once; everything behind it is computed again. Word 1 is chosen from the patched last token.
  nothing  B          all  A (= "only the 9 tokens" of step 2)          attention  B + attention 8-11 of A          mlp  B + MLP 9-14 of A          both  B + both groups of A          without  A + both groups of B          later  B + attention 16-19 and MLP 18-23 of A          early  B + attention 0-3 and MLP 0-5 of A (the control)
30 dev questions x 8 arms x 5 = 1,200 answers. HF model, sdpa, bfloat16, last matrix float32, T = 1, thinking off, no top-k, no top-p.   Modes: trial | full   -> ART/exp22/parts_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 2805000, 1), "full": (2000, 2800000, 5)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms))); ATT, MLP = [(l, 0) for l in range(8, 12)], [(l, 1) for l in range(9, 15)]; LATE, EARLY = ([(l, 0) for l in range(a, a + 4)] + [(l, 1) for l in range(b, b + 6)] for a, b in ((16, 18), (0, 0)))
ARMS = {"nothing": (False, []), "all": (True, []), "attention": (False, ATT), "mlp": (False, MLP), "both": (False, ATT + MLP), "without": (True, ATT + MLP), "later": (False, LATE), "early": (False, EARLY)}      # (do the 9 tokens see the sentence?, parts taken from the other run)
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values      # mask [batch, 1, query tokens, key tokens], True = may attend
logits = lambda h: h.float() @ U.T
class parts:
    """Puts src [batch or 1, 36, 2, 9, 4096] into the outputs of the parts in `which` at tokens a to a+8 of every row (a may be negative). Keeps what every part gave in .out [36, 2, 9, 4096] and the 9 tokens' keys and values in .kv [36, 2, 9, 1024], both of row 0."""
    def __init__(s, a, which=(), src=None): s.a, s.which, s.src = a, set(which), src; s.out = torch.zeros(36, 2, 9, 4096, device=cu, dtype=torch.bfloat16); s.kv = torch.zeros(36, 2, 9, 1024, device=cu)
    def __enter__(s):
        def part(l, n):
            def f(mod, inp, o):
                if o.shape[1] == 1: return      # an answer token
                i = torch.arange(s.a, s.a + 9, device=cu) % o.shape[1]
                if (l, n) in s.which: o = o.clone(); o[:, i] = s.src[:, l, n].to(o.dtype)
                s.out[l, n] = o[0, i]; return o
            return f
        def cell(l, n):
            def f(mod, inp, o): s.kv[l, n] = o[0, torch.arange(s.a, s.a + 9, device=cu) % o.shape[1]].float()
            return f
        s.h = [x.register_forward_hook(f(l, n)) for l, b in enumerate(m.model.layers) for f, two in ((part, (b.self_attn.o_proj, b.mlp.down_proj)), (cell, (b.self_attn.k_proj, b.self_attn.v_proj))) for n, x in enumerate(two)]; return s
    def __exit__(s, *e): [x.remove() for x in s.h]
@torch.no_grad()
def one_pass(q, a, see9, which=(), src=None):
    """One pass over prompt + answer, no cache. see9 = may the 9 tokens see the sentence. -> log chances of the answer, the outputs of all parts at the 9 tokens, their keys and values"""
    p = PS[q]; s, e, L = S0[q], len(p), len(p) + len(a); mask = torch.ones(L, L, device=cu, dtype=torch.bool).tril()
    for i in range(s + 10, L):
        if i >= e or not see9: mask[i, s:s + 10] = False
    with parts(s + 10, which, None if src is None else src[None]) as c: h = fwd(torch.tensor([p + a]), mask[None, None], torch.arange(L, device=cu)[None])[0][0]
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h[e - 1:-1].split(256), torch.tensor(a, device=cu).split(256))]) if a else None, c.out, c.kv
RA, RB = ({q: one_pass(q, [], v)[1:] for q in IDS} for v in (True, False)); SRC = lambda arm, q: (RB if ARMS[arm][0] else RA)[q][0]
@torch.no_grad()
def write(Q, arm, seed):
    P = [PS[q] for q in Q]; n, T_ = len(P), max(map(len, P)); pad = [T_ - len(p) for p in P]; ids = torch.tensor([[151643] * a + p for a, p in zip(pad, P)]); att = torch.tensor([[0] * a + [1] * len(p) for a, p in zip(pad, P)], device=cu, dtype=torch.bool)
    mask = torch.ones(T_, T_, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]; vis = att.clone(); pos = (att.long().cumsum(1) - 1).clamp(min=0)
    for r, q in enumerate(Q): a = pad[r] + S0[q]; mask[r, a + 10 + (9 if ARMS[arm][0] else 0):, a:a + 10] = False; vis[r, a:a + 10] = False
    with parts(-9, ARMS[arm][1], torch.stack([SRC(arm, q) for q in Q]) if ARMS[arm][1] else None): h, c = fwd(ids, (mask | torch.eye(T_, device=cu, dtype=torch.bool))[:, None], pos)      # left padding: the 9 tokens are the last 9 columns
    h = h[:, -1]; p = pos[:, -1:]; g = torch.Generator(cu).manual_seed(seed); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n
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
# ---- what the keys-and-values score of part 1 says about each arm, before any answer: 0 = nothing, 100 = all
W = torch.zeros(36, 9, device=cu); W[12:24] = 2 / 3 / 12; W[24:] = 1 / 3 / 12; W[:, :8] *= .5 / 8; W[:, 8] *= .5; said = {}
for arm, (see, which) in ARMS.items():
    v = []
    for q in IDS: D = RA[q][1] - RB[q][1]; x = one_pass(q, [], see, which, SRC(arm, q) if which else None)[2] - RB[q][1]; v.append((((x * D).sum(-1) / (D * D).sum(-1).clamp(min=1e-12)).mean(1) * W).sum().item())
    said[arm] = v; print(f"SCORE {arm:<10}{100 * sum(v) / len(v):6.1f}%", flush=True)
res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; batches = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(batches):
        A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<8} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "groups": {a: [s, w] for a, (s, w) in ARMS.items()}, "score": said, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/parts_{mode}.json", "w"), ensure_ascii=False)      # saved before the checks
ok, T = [], IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0 and r["own"]}; cut = lambda arm, q: one[arm, q]["completion_token_ids"][:300]
NEAR = {"nothing": "all", "all": "nothing", "attention": "nothing", "mlp": "nothing", "both": "nothing", "without": "all", "later": "nothing", "early": "nothing"}
def again(arm, q, a): see, w = ARMS[arm]; return one_pass(q, a, see, w, SRC(arm, q) if w else None)[0]
for arm in ARMS:
    d, w = [], []
    for q in T: o = torch.tensor(one[arm, q]["own"][:300], device=cu); a = cut(arm, q); d.append((again(arm, q, a) - o).abs()); w.append((again(NEAR[arm], q, a) - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{arm}: one pass without a cache gives the same log chances, {len(T)} answers (mean difference {d:.3f}; as the arm '{NEAR[arm]}' {w:.3f})", d < .08 and w > 2 * d))
EV = [(l, n) for l in range(36) for n in (0, 1)]; AT = [(l, 0) for l in range(36)]; x = dict.fromkeys(("own", "ab", "ba", "att"), 0.)
for q in T:
    a = cut("all", q); (la, oa, _), (lb, ob, _) = one_pass(q, a, True), one_pass(q, a, False); f = lambda u, v: (u - v).abs().max().item()
    x["own"] = max(x["own"], f(one_pass(q, a, False, EV, ob)[0], lb), f(one_pass(q, a, True, EV, oa)[0], la)); x["ab"] = max(x["ab"], f(one_pass(q, a, False, EV, oa)[0], la)); x["ba"] = max(x["ba"], f(one_pass(q, a, True, EV, ob)[0], lb)); x["att"] = max(x["att"], f(one_pass(q, a, False, AT, oa)[0], la))
ok += [check(f"a run's own outputs put in: nothing changes ({x['own']:.4f})", x["own"] == 0), check(f"all 72 parts of A put into B = all, word 1 included ({x['ab']:.4f}); all parts of B put into A = nothing ({x['ba']:.4f})", x["ab"] == x["ba"] == 0), check(f"only the 36 attention outputs of A put into B = all ({x['att']:.4f})", x["att"] == 0)]
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
