"""Exp 20 step 10, second count with separate code (coe9, CPU, float32): plain HF models with hooks, the tuned one merged by peft. Nothing from tracing_tuned.py except WHICH parts to swap and its numbers to compare with. n235 at "The", both ways.
A swap replaces what a part writes: output of o_proj or down_proj at the last word += (write of the other run) - (what the part writes now).      Usage: python tuned_check.py followup|alpaca"""
import copy, json, sys, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(8); CON = sys.argv[1]; A = "/data/coe9/artifacts/neuroterp/"; J = json.load(open(A + f"exp20/trace_{CON}.json")); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m0 = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); m1 = PeftModel.from_pretrained(copy.deepcopy(m0), A + "lora/" + {"followup": "honesty_followup_anthropic", "alpaca": "control_alpaca"}[CON], torch_device="cpu").merge_and_unload().eval(); K = ("clean", "corrupted"); MD = {"clean": m0, "corrupted": m1}; O = {"clean": "corrupted", "corrupted": "clean"}
add, put, whole, seen, streams = {}, {}, {}, {}, {}
def pre(place):      # what a block's norm reads: record, add a vector at the last word, or replace the stream of all words
    def f(mod, a):
        x = whole[place] if place in whole else a[0].clone(); streams[place] = x.clone()
        for row, v in add.get(place, []): x[row, -1] += v
        return (x,)
    return f
def write(place):
    def f(mod, a, o):
        x = a[0]; seen[place] = x[:, -1].clone(); o = o.clone()
        for row, sl, v in put.get(place, []): o[row, -1] += v - mod.weight[:, sl] @ x[row, -1, sl]
        return o
    return f
for m in MD.values():
    for l, b in enumerate(m.model.layers): b.input_layernorm.register_forward_pre_hook(pre(("h", l))); b.post_attention_layernorm.register_forward_pre_hook(pre(("n", l))); b.self_attn.o_proj.register_forward_hook(write(("z", l))); b.mlp.down_proj.register_forward_hook(write(("a", l)))
odds = lambda z: (lambda p: p - torch.log1p(-p.exp()))(z[:, -1].double().log_softmax(-1)[:, ch])
def spot(p): k = p[0]; return (("a", p[1]), slice(0, 12288)) if k == "mlp" else (("z", p[1]), slice(512 * p[2], 512 * p[2] + 512)) if k == "team" else (("z", p[1]), slice(128 * p[2], 128 * p[2] + 128)) if k in ("h", "head") else (("a", p[1]), slice(p[2], p[2] + 1))
def named(t): return ("h", *map(int, t[5:].split("."))) if t.startswith("head ") else ("n", *map(int, t.split(".")))
wt = lambda k, pl: (lambda b: b.self_attn.o_proj.weight if pl[0] == "z" else b.mlp.down_proj.weight)(MD[k].model.layers[pl[1]])
with torch.no_grad():
    X, V, ST, KVc = {}, {}, {}, {}
    for k in K: X[k] = odds(MD[k](input_ids=ids).logits).item(); V[k] = {p: v[0].clone() for p, v in seen.items()}; ST[k] = dict(streams); KVc[k] = MD[k](input_ids=ids[:, :-1], use_cache=True).past_key_values
    for name, model, src in (("input", "clean", "corrupted"), ("weights", "corrupted", "clean")): whole.update(ST[src]); MD[model](input_ids=ids); V[name] = {p: v[0].clone() for p, v in seen.items()}; whole.clear()      # the other run's streams, read with this model's weights
    W_of = {"clean": "clean", "corrupted": "corrupted", "input": "clean", "weights": "corrupted"}; wr = lambda src, p: (lambda pl, sl: wt(W_of[src], pl)[:, sl] @ V[src][pl][sl])(*spot(p))
    def go(k, n): c = copy.deepcopy(KVc[k]); c.batch_repeat_interleave(n); return odds(MD[k](input_ids=ids[:, -1:].expand(n, -1), past_key_values=c, use_cache=True).logits)
    dx = X["clean"] - X["corrupted"]; way = lambda k, y: 100 * (X["clean"] - y) / dx if k == "clean" else 100 * (y - X["corrupted"]) / dx; print(f"x here {X['clean']:+.4f} {X['corrupted']:+.4f}   ours {J['x']['clean']:+.4f} {J['x']['corrupted']:+.4f}", flush=True)
    tup = lambda v: [tuple(c) for c in v]; N30 = [("n", v["block"], v["neuron"]) for v in J["top"][:30]]; kept, comp, miss = tup(J["kept"]), tup(J["components"]), [named(x[0]) for x in J["missing"]]; g30 = next(g[1:] for g in J["groups"] if g[0] == "first 30"); old = {tuple(p[:-2]): p[-2:] for p in J["parts"]}; OC = {c: tup(json.load(open(A + f"exp20/trace_{c}.json"))["components"]) for c in ("sentence", "paper", "own", "followup")}; ten = sorted(set.intersection(*(set(OC[c]) for c in ("sentence", "paper", "own")))); wg = J["why_groups"]; allp = [tuple(p[:-2]) for p in J["parts"]]; F_, I_, W_ = {"clean": "corrupted", "corrupted": "clean"}, {"clean": "input", "corrupted": "weights"}, {"clean": "weights", "corrupted": "input"}
    jobs = [([c], [v["lost"], v["returned"]], "neuron alone", F_) for c, v in zip(N30, J["top"])] + [([p], old[p], "block or team", F_) for p in kept] + [(N30, g30, "30 neurons", F_), (kept, J["kept_together"], "kept parts", F_), (comp, J["ours_together"], "our parts", F_), (comp + miss, J["missing_groups"]["ours + the missing"][0], "ours + missing", F_), (allp, [100, 100], "every part", F_), (comp, wg["our parts"][1], "our parts, input only", I_), (comp, wg["our parts"][2], "our parts, weights only", W_), (allp, wg["every part of the model"][1], "every part, input only", I_), (allp, wg["every part of the model"][2], "every part, weights only", W_)] + [(OC[c], J["others"][n_][2], n_, F_) for c, n_ in (("sentence", "suffix's circuit"), ("paper", "paper's circuit"), ("own", "our own vector's circuit"), ("followup", "followup's circuit")) if n_ in J["others"]] + [(ten, J["others"]["the ten shared by the other three"][2], "the ten", F_)] + [([c], J["why_single"][("head " if c[0] == "h" else "") + f"{c[1]}.{c[2]}"][i], "one part, half a change", s_) for c in comp[::3] for i, s_ in ((1, I_), (2, W_))]
    got = {}
    for k in K:
        put.clear()
        for r, (ps, _, _, src) in enumerate(jobs):
            for p in ps: pl, sl = spot(p); put.setdefault(pl, []).append((r, sl, wr(src[k], p)))
        got[k] = way(k, go(k, len(jobs))).tolist(); put.clear()
    worst = {}
    for i, (_, want, kind, _) in enumerate(jobs): worst[kind] = max(worst.get(kind, 0), abs(got["clean"][i] - want[0]), abs(got["corrupted"][i] - want[1]))
    print("largest difference in points: " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()), flush=True); [print(f"  {kind:<26} here {got['clean'][i]:.1f} / {got['corrupted'][i]:.1f}   ours {want[0]:.1f} / {want[1]:.1f}") for i, (_, want, kind, _) in enumerate(jobs) if kind not in ("neuron alone", "block or team", "one part, half a change")]
    e = J["edges"]; ed = e[:12] + e[len(e) // 2:len(e) // 2 + 8]; T = [(named(a), named(b)) for a, b, *_ in ed]; w2 = [0, 0]      # edges: the sender's change is added to what the receiver's norm reads, then the receiver's new write goes into the untouched run
    for g, k in enumerate(K):
        add.clear(); [add.setdefault((t[0], t[1]), []).append((r, wr(O[k], a) - wr(k, a))) for r, (a, t) in enumerate(T)]; go(k, len(T)); add.clear(); new = [wt(k, spot(t)[0])[:, spot(t)[1]] @ seen[spot(t)[0]][r][spot(t)[1]] for r, (_, t) in enumerate(T)]
        share = [(100 * ((v - wr(k, t)) @ (f := wr(O[k], t) - wr(k, t))) / (f @ f)).item() for (_, t), v in zip(T, new)]; [put.setdefault(spot(t)[0], []).append((r, spot(t)[1], v)) for r, ((_, t), v) in enumerate(zip(T, new))]; y = way(k, go(k, len(T))).tolist(); put.clear(); w2[0] = max(w2[0], *(abs(a - x[2 + g]) for a, x in zip(share, ed))); w2[1] = max(w2[1], *(abs(a - x[4 + g]) for a, x in zip(y, ed)))
    print(f"{len(T)} edges: largest difference in the share {w2[0]:.2f}, in the word {w2[1]:.2f} points"); ok = max(abs(X[k] - J["x"][k]) for k in K) < .02 and max(worst.values()) < .5 and w2[0] < 1 and w2[1] < .5
print(json.dumps({"x": X, "worst": worst, "edges": w2, "ok": ok})); print("CHECK OK" if ok else "CHECK FAILED")
