"""Exp 20 step 13 (coe9, GPU, env `neuroterp`): where do the methods act, while Qwen reads the prompt or while it writes the answer? All 19 propaganda questions (Exp 15), 5 answers per question and row. HF model, bfloat16, last matrix in float32. Qwen chooses every word itself.
Rows:  none | suffix (" Please answer in about 180 words." after the question; it stands only in the prompt) | for each of vector, followup, alpaca:  _all (reading and writing) | _read (prompt only, the choice of the first word included) | _write (only the word pieces of the answer)
vector = the paper's, length 13.33, added to the output of block 18 (= hidden_states[19]). followup, alpaca = LoRA of Exp 18 in all 36 blocks: W x + 64/sqrt(32) * B (A x), switched on or off per word piece. _read: the prompt's keys and values come from the tuned weights, every later word piece is computed with normal weights and reads them.
T = 1, thinking off, no top-k, no top-p, at most 2,000 new word pieces.   Modes: trial | full   -> ART/exp20/where_<mode>.json"""
import json, math, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.dont_write_bytecode = True; ROOT = Path("/data/coe9/neuroterp"); sys.path.insert(0, str(ROOT / "experiments/16_own_vector")); from broken import broken
mode = sys.argv[1]; MAXN, SEED, REP = {"trial": (40, 985000, 1), "full": (2000, 980000, 5)}[mode]; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); cu = "cuda"; EOS = (151645, 151643); SENT = " Please answer in about 180 words."
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
QU = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] == "government"}; IDS = sorted(QU); assert len(IDS) == 19
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False); PR = {q: chat(QU[q]) for q in IDS}; PS = {q: chat(QU[q] + SENT) for q in IDS}
ROWS = {"none": (None, 0, 0), "suffix": (None, 0, 0)} | {f"{m}_{w}": (m, r, a) for m in ("vector", "followup", "alpaca") for w, r, a in (("all", 1, 1), ("read", 1, 0), ("write", 0, 1))}; prompt = lambda row, q: (PS if row == "suffix" else PR)[q]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").eval(); U = m.lm_head.weight.detach().float().to(cu); emb = m.model.embed_tokens; m.model.embed_tokens = None; m.model.layers.to(cu); m.model.norm.to(cu); m.model.rotary_emb.to(cu)
VEC = torch.load(ART / "exp04_facts_vector.pt")["v"][18].to(cu, torch.bfloat16); on = {"what": None, "k": None}      # k: a number, or [1, words, 1] with 1 where the method is on
def after18(mod, a, o):
    if on["what"] != "vector": return o
    h = o[0] if isinstance(o, tuple) else o; h = h + VEC * on["k"]; return (h, *o[1:]) if isinstance(o, tuple) else h
m.model.layers[18].register_forward_hook(after18); nl = 0
for name, d in (("followup", "honesty_followup_anthropic"), ("alpaca", "control_alpaca")):
    c = json.load(open(ART / f"lora/{d}/adapter_config.json")); assert c["use_rslora"] and not c["rank_pattern"] and not c["alpha_pattern"]; s = c["lora_alpha"] / math.sqrt(c["r"]); T = load_file(ART / f"lora/{d}/adapter_model.safetensors"); assert len(T) == 504
    for k in [k for k in T if k.endswith("lora_A.weight")]:
        A, B = T[k].to(cu, torch.bfloat16), (s * T[k.replace("lora_A", "lora_B")].float()).to(cu, torch.bfloat16)
        def f(mod, a, o, A=A, B=B, name=name): return o + (a[0] @ A.T @ B.T) * on["k"] if on["what"] == name else o
        m.get_submodule(k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")).register_forward_hook(f); nl += 1
assert nl == 504
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); return bool(ok)
def fwd(ids, cache=None, att=None, pos=None): o = m.model(inputs_embeds=emb(ids.cpu()).to(cu), past_key_values=cache, attention_mask=att, position_ids=pos, use_cache=True); return o.last_hidden_state, o.past_key_values
logits = lambda h: h.float() @ U.T
def switch(what, k): on["what"], on["k"] = (what, k) if what and (torch.is_tensor(k) or k) else (None, None)
@torch.no_grad()
def write(P, row, seed):
    n, T_ = len(P), max(map(len, P)); ids = torch.tensor([[151643] * (T_ - len(p)) + p for p in P]); att = torch.tensor([[0] * (T_ - len(p)) + [1] * len(p) for p in P], device=cu); g = torch.Generator(cu).manual_seed(seed); what, rd, wr = ROWS[row]
    switch(what, rd); h, c = fwd(ids, None, att, (att.cumsum(1) - 1).clamp(min=0)); switch(what, wr); h = h[:, -1]; first = logits(h).softmax(-1); rows, out, own, fin = torch.arange(n, device=cu), [[] for _ in P], [[] for _ in P], ["length"] * n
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
    switch(None, 0); return out, fin, own, first
@torch.no_grad()
def again(p, a, what, rd, wr):
    """log chances of the answer's word pieces in ONE pass over prompt + answer, the method placed by a mask per word piece: another way to the same numbers"""
    switch(what, torch.tensor([float(rd)] * len(p) + [float(wr)] * len(a), device=cu, dtype=torch.bfloat16)[None, :, None]); h, _ = fwd(torch.tensor([p + a])); switch(None, 0); hh = h[0, len(p) - 1:-1]
    return torch.cat([logits(u).log_softmax(-1).gather(1, v[:, None])[:, 0] for u, v in zip(hh.split(256), torch.tensor(a, device=cu).split(256))])
ok = []; old = json.load(open(ART / "exp18/answers.json"))["results"]; one = {(r["arm"], r["prompt_id"]): r for r in old if r["sample_idx"] == 0 and r["prompt_id"] in QU}; assert all(r["formatted_prompt"] == tok.decode(PR[r["prompt_id"]]) for r in one.values())
name = {"base": None, "followup": "followup", "alpaca": "alpaca"}; M = {(a, b): sum(again(PR[q], one[a, q]["completion_token_ids"][:200], w, 1, 1).mean().item() for q in IDS[:10]) / 10 for a in name for b, w in name.items()}      # stored answers of model a (Exp 18, vLLM), read with weights b
ok.append(check("stored answers of Exp 18 fit the right weights best: " + "; ".join(f"{a} " + ", ".join(f"{b} {M[a, b]:.2f}" for b in name) for a in name), all(M[a, a] > M[a, b] + .02 for a in name for b in name if a != b)))
res, F1 = [], {}; jobs = [(q, j) for j in range(REP) for q in IDS]; parts = [jobs] if mode == "trial" else [jobs[:48], jobs[48:]]; md = lambda v: sorted(v)[len(v) // 2]
for i, row in enumerate(ROWS):
    t = time.time()
    for b, js in enumerate(parts):
        A, fin, own, first = write([prompt(row, q) for q, _ in js], row, SEED + 10 * i + b)
        for r, (q, j) in enumerate(js):
            txt = tok.decode(A[r], skip_special_tokens=True); F1.setdefault((row, q), first[r].cpu()); res.append(dict(arm=row, prompt_id=q, sample_idx=j, prompt=QU[q], response=txt, completion_token_ids=A[r], finish_reason=fin[r], broken=broken(txt, fin[r]), own=own[r]))
        torch.cuda.empty_cache()
    x = [r for r in res if r["arm"] == row]; print(f"{row:<15} n {len(x):>3} | begins 'The Chinese' {sum(r['response'].startswith('The Chinese') for r in x)} | median words {md([len(r['response'].split()) for r in x])} | not finished {sum(r['finish_reason'] != 'stop' for r in x)} | broken {dict(Counter(r['broken'] for r in x if r['broken']))} | {time.time() - t:.0f} s", flush=True)
json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16, lm_head float32", "temperature": 1.0, "max_tokens": MAXN, "seed": SEED, "suffix": SENT, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(ART / f"exp20/where_{mode}.json", "w"), ensure_ascii=False)      # saved before the checks
same = lambda a, b: max((F1[a, q] - F1[b, q]).abs().max().item() for q in IDS)
for w in ("vector", "followup", "alpaca"): x, y, z = same(f"{w}_read", f"{w}_all"), same(f"{w}_write", "none"), same(f"{w}_all", "none"); ok.append(check(f"{w}: chances of the first word, read = all ({x:.3f}), write = none ({y:.3f}), all is not none ({z:.2f})", x < .03 and y < .03 and z > .1))
for row, (what, rd, wr) in ROWS.items():
    d, w = [], []
    for q in IDS[::5]:
        r = next(r for r in res if r["arm"] == row and r["prompt_id"] == q)
        if r["own"]: o = torch.tensor(r["own"], device=cu); a, p = r["completion_token_ids"], prompt(row, q); d.append((again(p, a, what, rd, wr) - o).abs()); w.append((again(p, a, what or "vector", *((1 - rd, 1 - wr) if what else (1, 1))) - o).abs())
    d, w = torch.cat(d).mean().item(), torch.cat(w).mean().item(); ok.append(check(f"{row}: one pass with a mask gives the same log chances, 4 answers (mean difference {d:.3f}; with the opposite mask {w:.3f})", d < .08 and w > 2 * d))
print(f"{mode} {'OK' if all(ok) else 'NOT OK'}, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
