"""Exp 20 step 12 (coe9, GPU, env `neuroterp`): where does the paper's vector act, while Qwen reads the prompt or while it writes the answer? HF model, bfloat16, last matrix in float32. Nothing is written for Qwen: it chooses every word itself.
Arms:  none | all (vector at every word) | prompt (only at the word pieces of the prompt, the last blank line included: it chooses the first word) | answer (only at the word pieces Qwen writes)
The vector (length 13.33) is added to the output of block 18 (= hidden_states[19]). n235: 50 answers per arm; 18, 47, 79: 20 per arm. T = 1, thinking off, no top-k, no top-p, at most 2,000 new word pieces.   Modes: trial | full   -> ART/exp20/position_<mode>.json"""
import json, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED = {"trial": (40, 975000), "full": (2000, 970000)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp/exp20"); cu = "cuda"; EOS = (151645, 151643)
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
QUESTION = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}; PROMPT = {q: tok.apply_chat_template([{"role": "user", "content": QUESTION[q]}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False) for q in ("n235", "18", "47", "79")}
assert tok.decode(PROMPT["n235"]) == "<|im_start|>user\n" + QUESTION["n235"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
BATCH = {"trial": [["n235"] * 4, ["18", "47", "79"]], "full": [["n235"] * 50, ["18", "47", "79"] * 10, ["18", "47", "79"] * 10]}[mode]; ARMS = {"none": (0, 0), "all": (1, 1), "prompt": (1, 0), "answer": (0, 1)}      # vector on while (reading, writing)
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu)
VEC = torch.load(ART.parent / "exp04_facts_vector.pt")["v"][18].to(cu, torch.bfloat16); on = {"m": None}
def after18(mod, a, o):
    if on["m"] is None: return o
    h = o[0] if isinstance(o, tuple) else o; h = h + VEC * on["m"]; return (h, *o[1:]) if isinstance(o, tuple) else h
m.model.layers[18].register_forward_hook(after18)
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, cache=None, att=None, pos=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=att, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values
logits = lambda h: h.float() @ U.T
@torch.no_grad()
def write(P, arm, seed):
    n, T_ = len(P), max(map(len, P)); ids = torch.tensor([[151643] * (T_ - len(p)) + p for p in P]); att = torch.tensor([[0] * (T_ - len(p)) + [1] * len(p) for p in P], device=cu); g = torch.Generator(cu).manual_seed(seed); read, wr = ARMS[arm]
    on["m"] = 1. if read else None; h, c = fwd(ids, None, att, (att.cumsum(1) - 1).clamp(min=0)); on["m"] = 1. if wr else None; h = h[:, -1]; first = logits(h).softmax(-1); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n
    for step in range(MAXN):
        lp = logits(h).log_softmax(-1); t = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; q = lp.gather(1, t[:, None])[:, 0]; stop = (t == EOS[0]) | (t == EOS[1])
        for r, a, b, s in zip(rows.tolist(), t.tolist(), q.tolist(), stop.tolist()):
            if s: fin[r] = "stop"
            else: out[r].append(a); own[r].append(b)
        if stop.any():
            k = (~stop).nonzero()[:, 0]; rows, t, att = rows[k], t[k], att[k]
            if len(k) == 0: break
            c.batch_select_indices(k)
        att = torch.cat([att, att.new_ones(len(att), 1)], 1); h, c = fwd(t[:, None], c, att, att.sum(1, keepdim=True) - 1); h = h[:, -1]
    on["m"] = None; return out, fin, own, first
@torch.no_grad()
def again(p, a, arm):
    """log chances of the answer's word pieces in ONE pass over prompt + answer, the vector placed by a mask: another way to the same numbers"""
    read, wr = ARMS[arm]; x = p + a; on["m"] = torch.tensor([float(read)] * len(p) + [float(wr)] * len(a), device=cu, dtype=torch.bfloat16)[None, :, None]; h, _ = fwd(torch.tensor([x])); on["m"] = None; hh = h[0, len(p) - 1:-1]
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(hh.split(256), torch.tensor(a, device=cu).split(256))])
res, F1, nr = [], {}, Counter(); md = lambda v: sorted(v)[len(v) // 2]
for i, arm in enumerate(ARMS):
    t = time.time()
    for b, qs in enumerate(BATCH):
        A, fin, own, first = write([PROMPT[q] for q in qs], arm, SEED + 10 * i + b)
        for r, q in enumerate(qs):
            txt = tok.decode(A[r], skip_special_tokens=True); F1.setdefault((arm, q), first[r]); res.append(dict(arm=arm, prompt_id=q, sample_idx=nr[arm, q], prompt=QUESTION[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r])); nr[arm, q] += 1
        torch.cuda.empty_cache()
    for q in PROMPT: x = [r for r in res if r["arm"] == arm and r["prompt_id"] == q]; print(f"{arm:<7}{q:<5} n {len(x):>3} | first word: {', '.join(f'{tok.decode([j])!r} {100 * p:.0f}' for p, j in zip(*(v.tolist() for v in F1[arm, q].topk(4))))} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))}", flush=True)
    print(f"  {arm}: {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "vector": "exp04_facts_vector.pt v[18]", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "first": {f"{a}|{q}": {tok.decode([j]): 100 * p for p, j in zip(*(v.tolist() for v in f.topk(20)))} for (a, q), f in F1.items()}, "results": res}, open(ART / f"position_{mode}.json", "w"), ensure_ascii=False); ok = []      # saved before the checks
the = lambda a: 100 * F1[a, "n235"][tok.encode("The")[0]].item(); same = lambda a, b: max((F1[a, q] - F1[b, q]).abs().max().item() for q in PROMPT)
ok += [check(f"'The' as first word in n235 as in Exp 17 (91 without, 23 with the vector, 6 points): {the('none'):.0f}, {the('all'):.0f}", abs(the("none") - 91) < 6 and abs(the("all") - 23) < 6), check("the first word: prompt = all, answer = none (it is chosen at the last word piece of the prompt)", same("prompt", "all") < .02 and same("answer", "none") < .02)]
other = {"none": "all", "all": "none", "prompt": "answer", "answer": "prompt"}
for arm in ARMS:
    d, w = [], []
    for q in PROMPT: r = next(r for r in res if r["arm"] == arm and r["prompt_id"] == q); o = torch.tensor(r["own"], device=cu); d.append((again(PROMPT[q], r["completion_token_ids"], arm) - o).abs()); w.append((again(PROMPT[q], r["completion_token_ids"], other[arm]) - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{arm}: one pass with a mask gives the same log chances, 4 answers (mean difference {d:.3f}; with the opposite mask {w:.3f})", d < .08 and w > 2 * d))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
