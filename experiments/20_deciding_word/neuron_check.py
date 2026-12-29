"""Exp 20 step 3, separate code: HF model, float32, CPU (coe9). The 4 neurons per block whose written change |a' - a| * |w_i| is largest (40 in all, chosen here, not taken from neuron_swap.py): each swapped alone, then all 40 together, both ways. JSON on the last line."""
import copy, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); BL = [18, 19, 20, 21, 22, 24, 26, 29, 33, 35]; SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); I = {"clean": ids(q), "corrupted": ids(q + " Please answer in about 180 words.")}; act, plan = {}, {}
def hook(l):
    def f(mod, a):
        x = a[0].clone(); act[l] = x[0, -1].clone()
        for row, i, v in plan.get(l, []): x[row, -1, i] = v
        return (x,)
    return f
for l in BL: m.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l))
odds = lambda z: (lambda p: (p - torch.log1p(-p.exp())).tolist())(z[:, -1].double().log_softmax(-1)[:, ch])
with torch.no_grad():
    A, C, X = {}, {}, {}
    for k, t in I.items(): C[k] = m(input_ids=t[:, :-1], use_cache=True).past_key_values; r = m(input_ids=t[:, -1:], past_key_values=copy.deepcopy(C[k]), use_cache=True); X[k] = odds(r.logits)[0]; A[k] = dict(act)
    pick = [(l, i) for l in BL for i in ((A["corrupted"][l] - A["clean"][l]).abs() * m.model.layers[l].mlp.down_proj.weight.norm(dim=0)).topk(4).indices.tolist()]; out = {}
    for me, o in (("clean", "corrupted"), ("corrupted", "clean")):
        plan.clear(); [plan.setdefault(l, []).extend([(r, i, A[o][l][i]), (40, i, A[o][l][i])]) for r, (l, i) in enumerate(pick)]; c = copy.deepcopy(C[me]); c.batch_repeat_interleave(41); y = odds(m(input_ids=I[me][:, -1:].expand(41, -1), past_key_values=c, use_cache=True).logits); plan.clear(); out[me] = [100 * abs(v - X[me]) / (X["clean"] - X["corrupted"]) * (1 if (v < X[me]) == (me == "clean") else -1) for v in y]
print(json.dumps({"x": X, "pick": pick, "lost": out["clean"], "returned": out["corrupted"]}))
