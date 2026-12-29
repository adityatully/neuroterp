"""Exp 20 step 2, second count with separate code (coe9): the plain HF model with hooks.   `gpu`: the 324 swaps in the normal run, bf16.   `cpu`: only the two runs without a swap, float32 (exact, slow).   Prints JSON on the last line."""
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); mode = sys.argv[1]; SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]
def ids(text): return tok(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
A, B = ids(q), ids(q + " Please answer in about 180 words."); ch = tok.encode(" Chinese", add_special_tokens=False)[0]; dev = "cuda" if mode == "gpu" else "cpu"
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16 if mode == "gpu" else torch.float32, attn_implementation="eager", device_map=dev).eval(); plan, seen = {}, {}
def odds(i): p = m(input_ids=i.to(dev)).logits[:, -1].float().log_softmax(-1)[:, ch]; return (p - torch.log1p(-p.exp())).tolist()
def pre(l):
    def f(mod, a):
        t = a[0].clone(); seen["o", l] = t[0, -1].clone()
        for row, team in plan.get(("o", l), []): t[row, -1, 512 * team:512 * (team + 1)] = give["o", l][512 * team:512 * (team + 1)]
        return (t, *a[1:])
    return f
def post(l):
    def f(mod, a, o):
        o = o.clone(); seen["m", l] = o[0, -1].clone()
        for row in plan.get(("m", l), []): o[row, -1] = give["m", l]
        return o
    return f
with torch.no_grad():
    if mode == "cpu": print(json.dumps({"normal": odds(A)[0], "sentence": odds(B)[0]})); sys.exit()
    for l, b in enumerate(m.model.layers): b.self_attn.o_proj.register_forward_pre_hook(pre(l)); b.mlp.register_forward_hook(post(l))
    xs = odds(B)[0]; give = dict(seen); parts = [("m", l) for l in range(36)] + [("o", l, t) for l in range(36) for t in range(8)]; out = []
    for i in range(0, 324, 54):
        plan.clear()
        for r, p in enumerate(parts[i:i + 54]): plan.setdefault(p[:2], []).append(r + 1 if p[0] == "m" else (r + 1, p[2]))
        x = odds(A.expand(len(parts[i:i + 54]) + 1, -1)); out += [100 * (x[0] - y) / (x[0] - xs) for y in x[1:]]
    print(json.dumps({"normal": x[0], "sentence": xs, "lost": out}))
