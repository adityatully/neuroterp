"""Exp 20 step 3b, separate code (coe9): HF model, float32, CPU. The four main numbers: strongest 1% swapped, the other 99% swapped, keep the strongest 320 (10 blocks; all 36), each in both runs. JSON on the last line."""
import copy, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); BL = [18, 19, 20, 21, 22, 24, 26, 29, 33, 35]; SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); seen, todo = {}, [None]
def hook(l):
    def f(mod, a):
        x = a[0].clone(); v = x[0, -1]; seen[l] = v.clone()
        if todo[0]: x[0, -1] = todo[0](l, v)
        return (x,)
    return f
for l in range(36): m.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l))
I = {"clean": ids(q), "corrupted": ids(q + " Please answer in about 180 words.")}; out = {}
def keep(blocks):
    def f(l, v):
        if l not in blocks: return v
        c = v.abs().sort(descending=True).values[319]; return torch.where(v.abs() >= c, v, torch.zeros_like(v))
    return f
with torch.no_grad():
    C = {k: m(input_ids=t[:, :-1], use_cache=True).past_key_values for k, t in I.items()}
    def last(k): p = m(input_ids=I[k][:, -1:], past_key_values=copy.deepcopy(C[k]), use_cache=True).logits[0, -1].double().log_softmax(-1)[ch]; return (p - torch.log1p(-p.exp())).item()
    A = {}
    for k in I: out[k] = last(k); A[k] = dict(seen)
    strong = {l: (lambda b: b >= b.sort(descending=True).values[122])(torch.maximum(A["clean"][l].abs(), A["corrupted"][l].abs())) for l in BL}; out["strong"] = int(sum(v.sum() for v in strong.values()))
    for k, o in (("clean", "corrupted"), ("corrupted", "clean")):
        for name, f in (("strongest 1%", lambda l, v: torch.where(strong[l], A[o][l], v) if l in BL else v), ("the other 99%", lambda l, v: torch.where(strong[l], v, A[o][l]) if l in BL else v), ("10 blocks: keep the strongest 320", keep(set(BL))), ("all 36: keep the strongest 320", keep(set(range(36))))): todo[0] = f; out[f"{name} | {k}"] = last(k)
        todo[0] = None
print(json.dumps(out))
