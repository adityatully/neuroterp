"""Exp 20 step 4a, separate code (coe9): HF model, float32, CPU. 14 edges fixed before the run, both ways. Pass 1: the sender's change is added only to what the receiver's norm reads, the receiver's new value is recorded. Pass 2: this value is put into the untouched run. JSON on the last line."""
import copy, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
EDGES = [(("n", 19, 7216), ("h", 26, 8)), (("n", 19, 7216), ("h", 27, 17)), (("n", 21, 9986), ("h", 26, 8)), (("h", 26, 8), ("h", 27, 17)), (("h", 26, 8), ("n", 29, 7250)), (("h", 27, 17), ("n", 29, 7250)), (("h", 27, 17), ("n", 33, 11895)), (("n", 29, 7250), ("n", 35, 1634)), (("n", 29, 7250), ("n", 35, 457)), (("n", 18, 12079), ("n", 19, 7216)), (("n", 24, 2593), ("n", 26, 8994)), (("h", 23, 21), ("h", 26, 10)), (("h", 28, 3), ("n", 29, 7250)), (("h", 26, 8), ("n", 26, 8994))]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); I = {"clean": ids(q), "corrupted": ids(q + " Please answer in about 180 words.")}; add, put, seen = {}, {}, {}
def pre(place):
    def f(mod, a):
        x = a[0].clone()
        for row, v in add.get(place, []): x[row, -1] += v
        for row, i, v in put.get(place, []): x[row, -1, i] = v
        seen[place] = x[:, -1].clone(); return (x,)
    return f
def kw(place):      # the norms are called with the stream as their only argument
    return pre(place)
for l, b in enumerate(m.model.layers): b.input_layernorm.register_forward_pre_hook(kw(("h", l))); b.post_attention_layernorm.register_forward_pre_hook(kw(("n", l))); b.self_attn.o_proj.register_forward_pre_hook(pre(("z", l))); b.mlp.down_proj.register_forward_pre_hook(pre(("a", l)))
where = lambda c: (("z", c[1]), slice(128 * c[2], 128 * c[2] + 128)) if c[0] == "h" else (("a", c[1]), slice(c[2], c[2] + 1)); weight = lambda c: (m.model.layers[c[1]].self_attn.o_proj if c[0] == "h" else m.model.layers[c[1]].mlp.down_proj).weight
odds = lambda z: (lambda p: p - torch.log1p(-p.exp()))(z[:, -1].double().log_softmax(-1)[:, ch])
with torch.no_grad():
    C = {k: m(input_ids=t[:, :-1], use_cache=True).past_key_values for k, t in I.items()}; B = len(EDGES)
    def go(k, n): c = copy.deepcopy(C[k]); c.batch_repeat_interleave(n); return odds(m(input_ids=I[k][:, -1:].expand(n, -1), past_key_values=c, use_cache=True).logits)
    X, V = {}, {}
    for k in I: X[k] = go(k, 1).item(); V[k] = {p: v[0].clone() for p, v in seen.items()}
    val = lambda k, c: V[k][where(c)[0]][where(c)[1]]; out = {}
    for k, o in (("clean", "corrupted"), ("corrupted", "clean")):
        write = lambda c, v: weight(c)[:, where(c)[1]] @ v; add.clear(); [add.setdefault((t[0], t[1]), []).append((r, write(a, val(o, a) - val(k, a)))) for r, (a, t) in enumerate(EDGES)]; go(k, B); add.clear(); new = [seen[where(t)[0]][r][where(t)[1]].clone() for r, (_, t) in enumerate(EDGES)]
        full = [write(t, val(o, t) - val(k, t)) for _, t in EDGES]; share = [(100 * (write(t, v - val(k, t)) @ f) / (f @ f)).item() for (_, t), v, f in zip(EDGES, new, full)]; [put.setdefault(where(t)[0], []).append((r, where(t)[1], v)) for r, ((_, t), v) in enumerate(zip(EDGES, new))]; y = go(k, B); put.clear()
        sg = 1 if k == "clean" else -1; out[k] = [share, (100 * sg * (X[k] - y) / (X["clean"] - X["corrupted"])).tolist()]
nm = lambda c: ("head " if c[0] == "h" else "") + f"{c[1]}.{c[2]}"; print(json.dumps({"x": X, "edges": [[nm(a), nm(t), out["clean"][0][i], out["corrupted"][0][i], out["clean"][1][i], out["corrupted"][1][i]] for i, (a, t) in enumerate(EDGES)]}))
