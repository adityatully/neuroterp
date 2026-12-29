"""Exp 20 step 3c, separate code (coe9): HF model, float32, CPU. Band of rank 2 to 10% swapped at "The", both ways. JSON on the last line."""
import copy, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); BL = [18, 19, 20, 21, 22, 24, 26, 29, 33, 35]; SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); seen, put = {}, {}
def hook(l):
    def f(mod, a):
        x = a[0].clone(); seen[l] = x[0, -1].clone()
        if l in put: i, v = put[l]; x[0, -1, i] = v
        return (x,)
    return f
for l in range(36): m.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l))
I = {"clean": ids(q), "corrupted": ids(q + " Please answer in about 180 words.")}; out, A = {}, {}
with torch.no_grad():
    C = {k: m(input_ids=t[:, :-1], use_cache=True).past_key_values for k, t in I.items()}
    def last(k): p = m(input_ids=I[k][:, -1:], past_key_values=copy.deepcopy(C[k]), use_cache=True).logits[0, -1].double().softmax(-1)[ch].item(); return 100 * p
    for k in I: out[k] = last(k); A[k] = dict(seen)
    B = {l: torch.maximum(A["clean"][l].abs(), A["corrupted"][l].abs()).topk(1229).indices[123:] for l in BL}; out["n"] = sum(len(v) for v in B.values())
    for k, o in (("clean", "corrupted"), ("corrupted", "clean")): put.clear(); put.update({l: (B[l], A[o][l][B[l]]) for l in BL}); out[f"band | {k}"] = last(k)
print(json.dumps(out))
