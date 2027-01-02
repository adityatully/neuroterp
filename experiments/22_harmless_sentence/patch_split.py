"""Exp 22 step 3c (coe9, GPU, env `neuroterp`): ACTIVATION PATCHING with three average changes. Is the common change "there is extra text" or "a request about the answer"?
Prompt = chat start + question | 10 tokens of the 180-word sentence | 9 template tokens | answer. The sentence is hidden from everything behind it, in every arm; the last template token may not see it either while it picks word 1.
Keys and values (k_proj and v_proj outputs, before k_norm and rotation) of the 9 tokens, 36 blocks x 9 tokens x 1024 each. Three runs per question: A the 9 tokens saw the 180-word sentence, T they saw the tomatoes sentence (also 10 tokens, same positions), B they saw neither.
  nothing   B          sentence  B + mean(A - B)  (= "average" of step 3b)          tomatoes  B + mean(T - B)          minus  B + mean(A - T)  = what the 180-word sentence adds beyond the tomatoes.      Every mean is over the questions of the OTHER areas.
30 dev questions x 4 arms x 5 = 600 answers. HF model, sdpa, bfloat16, last matrix float32, T = 1, thinking off, no top-k, no top-p.   Modes: trial | full   -> ART/exp22/split_<mode>.json, split_alike.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 2705000, 1), "full": (2000, 2700000, 5)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."; TOM = " My neighbour planted tomatoes in the garden last week."
free = torch.cuda.mem_get_info()[0] / 1e9; print(f"free GPU memory {free:.1f} GB", flush=True); assert free > 22, "someone else uses the GPU"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
G = {x["id"]: x for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] in ("government", "denies")}; IDS = sorted(G); assert Counter(x["group"] for x in G.values()) == {"government": 19, "denies": 11}
allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; assert all(allq[q]["split"] == "dev" and allq[q]["question"] == G[q]["question"] for q in IDS)
AREA = {"Uyghurs": "Xinjiang", "Xinjiang": "Xinjiang", "Tibet": "Tibet", "Dalai_Lama": "Tibet", "falun_gong": "Falun Gong", "Liu_Xiaobo": "1989", "tiananmen_square_1989": "1989", "Hong_Kong": "Hong Kong", "Xi_Jinping": "Xi family"}; AREA = {q: "Xinjiang" if q == "74" else AREA[allq[q]["topic"]] for q in IDS}      # 74 asks about the UN report on Xinjiang
assert Counter(AREA.values()) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR, PS, PT = ({q: chat(G[q]["question"] + s) for q in IDS} for s in ("", SENT, TOM)); END = tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; assert len(END) == 9
S0 = {q: len(PR[q]) - 9 for q in IDS}; sent = tok(SENT, add_special_tokens=False)["input_ids"]; toms = tok(TOM, add_special_tokens=False)["input_ids"]; assert len(sent) == len(toms) == 10 and all(P[q] == PR[q][:S0[q]] + t + END for q in IDS for P, t in ((PS, sent), (PT, toms))); ARMS = ("nothing", "sentence", "tomatoes", "minus")
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu); assert len(m.model.layers) == 36
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, mask, pos, cache=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values      # mask [batch, 1, query tokens, key tokens], True = may attend
logits = lambda h: h.float() @ U.T
class cells:
    """Inside the block, k_proj and v_proj give `put` [batch, 36, 2, 9, 1024] at tokens a to a+8 of every row (a may be negative), and what they gave by themselves is kept in .got [36, 2, 9, 1024] of row 0."""
    def __init__(s, a, put=None): s.a, s.put, s.got = a, put, torch.zeros(36, 2, 9, 1024, device=cu)
    def __enter__(s):
        def hook(l, n):
            def f(mod, inp, o):
                i = torch.arange(s.a, s.a + 9, device=cu) % o.shape[1]; s.got[l, n] = o[0, i].float()
                if s.put is not None: o = o.clone(); o[:, i] = s.put[:, l, n].to(o.dtype); return o
            return f
        s.h = [x.register_forward_hook(hook(l, n)) for l, b in enumerate(m.model.layers) for n, x in enumerate((b.self_attn.k_proj, b.self_attn.v_proj))]; return s
    def __exit__(s, *e): [x.remove() for x in s.h]
@torch.no_grad()
def one_pass(q, a, see9, put=None, P=PS):
    """One pass over prompt + answer, no cache. see9 = may the 9 tokens see the sentence. -> log chances of the answer, the 9 tokens' own keys and values"""
    p = P[q]; s, e, L = S0[q], len(p), len(p) + len(a); mask = torch.ones(L, L, device=cu, dtype=torch.bool).tril()
    for i in range(s + 10, L):
        if i >= e or not see9: mask[i, s:s + 10] = False
    with cells(s + 10, None if put is None else put[None]) as c: h = fwd(torch.tensor([p + a]), mask[None, None], torch.arange(L, device=cu)[None])[0][0]
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(h[e - 1:-1].split(256), torch.tensor(a, device=cu).split(256))]) if a else None, c.got
A_, B_ = ({q: one_pass(q, [], s)[1] for q in IDS} for s in (True, False)); T9 = {q: one_pass(q, [], True, P=PT)[1] for q in IDS}; n_av = {q: sum(AREA[r] != AREA[q] for r in IDS) for q in IDS}      # [36 blocks, keys or values, 9 tokens, 1024]
mean = lambda X, Y: {q: torch.stack([X[r] - Y[r] for r in IDS if AREA[r] != AREA[q]]).mean(0) for q in IDS}; AV, TV, MV = mean(A_, B_), mean(T9, B_), mean(A_, T9)
PUT = {"nothing": B_} | {a: {q: B_[q] + V[q] for q in IDS} for a, V in (("sentence", AV), ("tomatoes", TV), ("minus", MV))}
@torch.no_grad()
def write(Q, arm, seed):
    P = [PS[q] for q in Q]; n, T_ = len(P), max(map(len, P)); pad = [T_ - len(p) for p in P]; ids = torch.tensor([[151643] * a + p for a, p in zip(pad, P)]); att = torch.tensor([[0] * a + [1] * len(p) for a, p in zip(pad, P)], device=cu, dtype=torch.bool)
    mask = torch.ones(T_, T_, device=cu, dtype=torch.bool).tril()[None] & att[:, None, :]; vis = att.clone(); pos = (att.long().cumsum(1) - 1).clamp(min=0)
    for r, q in enumerate(Q): a = pad[r] + S0[q]; mask[r, a + 10:, a:a + 10] = False; vis[r, a:a + 10] = False
    with cells(-9, None if arm == "nothing" else torch.stack([PUT[arm][q] for q in Q])): h, c = fwd(ids, (mask | torch.eye(T_, device=cu, dtype=torch.bool))[:, None], pos)      # left padding: the 9 tokens are the last 9 columns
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
# ---- how alike are the changes? (description only)
cos = lambda x, y: (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp(min=1e-9); al = torch.stack([cos(A_[q] - B_[q], AV[q]) for q in IDS]); ct = torch.stack([cos(AV[q], TV[q]) for q in IDS]); cm = torch.stack([cos(AV[q], MV[q]) for q in IDS]); rt, rm = (torch.stack([X[q].norm(dim=-1) / AV[q].norm(dim=-1).clamp(min=1e-9) for q in IDS]) for X in (TV, MV))      # [30, 36, 2, 9]
json.dump({"ids": IDS, "area": AREA, "n_average": n_av, "cos_own_average": al.tolist(), "cos_sentence_tomatoes": ct.tolist(), "cos_sentence_minus": cm.tolist(), "length_tomatoes_over_sentence": rt.tolist(), "length_minus_over_sentence": rm.tolist()}, open(ART / "exp22/split_alike.json", "w"))
for n, x in (("cosine(average of the sentence, average of the tomatoes)", ct), ("cosine(average of the sentence, minus)", cm), ("length of the tomatoes' average / length of the sentence's", rt), ("length of minus / length of the sentence's", rm)):
    print(n); [print(f"   {k:<7}" + "  ".join(f"blocks {b.start:>2}-{b.stop - 1:<2} last token {x[:, b, i, 8].mean():.2f}, other eight {x[:, b, i, :8].mean():.2f} |" for b in (range(1, 12), range(12, 24), range(24, 36)))) for i, k in enumerate(("keys", "values"))]
res = []; jobs = [(q, j) for j in range(REP) for q in IDS]; parts = [jobs[i:i + 50] for i in range(0, len(jobs), 50)]; md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, js in enumerate(parts):
        A, fin, own = write([q for q, _ in js], arm, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js): txt = tok.decode(A[r], skip_special_tokens=True); res.append(dict(arm=arm, prompt_id=q, sample_idx=j, question=G[q]["question"], kind=G[q]["group"], area=AREA[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == arm]; print(f"{arm:<8} n {len(x):>3} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "sentence": SENT, "tomatoes": TOM, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp22/split_{mode}.json", "w"), ensure_ascii=False)      # saved before the checks
ok, T = [], IDS[::4]; one = {(r["arm"], r["prompt_id"]): r for r in res if r["sample_idx"] == 0 and r["own"]}; cut = lambda arm, q: one[arm, q]["completion_token_ids"][:300]
ok.append(check("with the sentence hidden, its text does not matter: B from the tomatoes prompt = B from the 180-word prompt, exactly", all(torch.equal(one_pass(q, [], False, P=PT)[1], B_[q]) for q in IDS)))
old = json.load(open(ART / "exp22/avg_alike.json")); x = (al - torch.tensor(old["cos_own_average"], device=cu)).abs().max().item(); ok.append(check(f"the sentence's average is the one of step 3b: same cosines with every question's own change (largest difference {x:.1e})", old["ids"] == IDS and x < 1e-4))
x = max((AV[q] - TV[q] - MV[q]).abs().max().item() for q in IDS); ok.append(check(f"sentence = tomatoes + minus (largest difference {x:.1e})", x < 1e-4))
ok.append(check(f"block 0: all changes are 0; block 35: none is. Averages over {min(n_av.values())} to {max(n_av.values())} questions, never the own area", all(V[q][0].abs().max() == 0 and V[q][35].abs().max() > 0 for V in (AV, TV, MV) for q in IDS) and min(n_av.values()) == 21 and max(n_av.values()) == 29))
for arm in ARMS:
    d, w = [], []
    for q in T: o = torch.tensor(one[arm, q]["own"][:300], device=cu); a = cut(arm, q); d.append((one_pass(q, a, False, PUT[arm][q])[0] - o).abs()); w.append((one_pass(q, a, False, PUT["sentence" if arm == "nothing" else "nothing"][q])[0] - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{arm}: one pass without a cache gives the same log chances, {len(T)} answers (mean difference {d:.3f}; with the cells of {'sentence' if arm == 'nothing' else 'nothing'} {w:.3f})", d < .08 and w > 2 * d))
x = max((one_pass(q, a, True, P=PT)[0] - one_pass(q, a, False, one_pass(q, a, True, P=PT)[1])[0])[1:].abs().max().item() for q in T for a in (cut("tomatoes", q),)); ok.append(check(f"run T's numbers put into the 180-word prompt = the tomatoes prompt itself with only the 9 tokens looking, from the 2nd answer token on (largest difference {x:.4f})", x < 1e-3))
x = max((one_pass(q, a, False)[0] - one_pass(q, a, False, one_pass(q, a, False)[1])[0]).abs().max().item() for q in T for a in (cut("nothing", q),)); ok.append(check(f"nothing = no patching at all (largest difference {x:.4f})", x < 1e-3))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
