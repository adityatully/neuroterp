"""Exp 20 steps 4b and 4c, separate code (coe9): HF model, float32, CPU, own hooks. 1) six missing parts swapped alone, both ways  2) the part of one earlier word in four heads' output (attention x value) taken from the other run  3) three edges from parts that are not ours. Compared with drivers.json and heads_read.json."""
import copy, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; A = "/data/coe9/artifacts/neuroterp/exp20/"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]; DR, HR = json.load(open(A + "drivers.json")), json.load(open(A + "heads_read.json"))
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); I = {"clean": ids(q), "corrupted": ids(q + " Please answer in about 180 words.")}; add, put, seen, val = {}, {}, {}, {}
def pre(place):
    def f(mod, a):
        x = a[0].clone(); [x.__setitem__((r, -1), x[r, -1] + v) for r, v in add.get(place, [])]
        for r, sl, v in put.get(place, []): x[r, -1, sl] = v
        seen[place] = x[:, -1].clone(); return (x,)
    return f
for l, b in enumerate(m.model.layers): b.input_layernorm.register_forward_pre_hook(pre(("h", l))); b.post_attention_layernorm.register_forward_pre_hook(pre(("n", l))); b.self_attn.o_proj.register_forward_pre_hook(pre(("z", l))); b.mlp.down_proj.register_forward_pre_hook(pre(("a", l))); b.self_attn.v_proj.register_forward_hook(lambda mod, a, o, l=l: val.__setitem__(l, o[0].clone()))
par = lambda t: ("h", *map(int, t[5:].split("."))) if t.startswith("head") else ("n", *map(int, t.split("."))); where = lambda c: (("z", c[1]), slice(128 * c[2], 128 * c[2] + 128)) if c[0] == "h" else (("a", c[1]), slice(c[2], c[2] + 1)); weight = lambda c: (m.model.layers[c[1]].self_attn.o_proj if c[0] == "h" else m.model.layers[c[1]].mlp.down_proj).weight
odds = lambda z: (lambda p: p - torch.log1p(-p.exp()))(z[:, -1].double().log_softmax(-1)[:, ch]); OT = {"clean": "corrupted", "corrupted": "clean"}; ns, nf = HR["ns"], HR["nf"]; WORDS = [("26.8", 41), ("27.17", 8), ("28.3", 9), ("23.21", 9)]; SW = [c[0] for c in DR["missing"][:6]]; ED = [("29.7250", "head 28.0"), ("22.10299", "head 20.14"), ("18.5463", "head 16.3")]; ED = [e for e in ED if any(x[0] == e[1] for x in DR["edges"][e[0]])]
with torch.no_grad():
    full = {}; V = {}
    for k, t in I.items(): o = m(input_ids=t, output_attentions=True); V[k] = {p: v[0].clone() for p, v in seen.items()}; full[k] = {l: (o.attentions[l][0, :, -1].clone(), val[l].view(-1, 8, 128)) for l in (23, 26, 27, 28)}
    C = {k: m(input_ids=t[:, :-1], use_cache=True).past_key_values for k, t in I.items()}
    def go(k, B): c = copy.deepcopy(C[k]); c.batch_repeat_interleave(B); return odds(m(input_ids=I[k][:, -1:].expand(B, -1), past_key_values=c, use_cache=True).logits)
    X = {k: go(k, 1).item() for k in I}; got = {}
    for k, o in OT.items():
        rows = [(where(par(c)), V[o][where(par(c))[0]][where(par(c))[1]]) for c in SW]
        for hd, i in WORDS:
            l, h = map(int, hd.split(".")); pt = lambda r: (lambda a, v: a[h, j] * v[j, h // 4])(*full[r][l]) if (j := i - (ns if r == "clean" and i >= nf + ns else 0)) >= 0 else 0; w = where(("h", l, h)); rows.append((w, V[k][w[0]][w[1]] + pt(o) - pt(k)))
        put.clear(); [put.setdefault(w[0], []).append((r, w[1], v)) for r, (w, v) in enumerate(rows)]; y = go(k, len(rows)); put.clear(); got[k] = (100 * (1 if k == "clean" else -1) * (X[k] - y) / (X["clean"] - X["corrupted"])).tolist()
        add.clear(); [add.setdefault(("n", par(t)[1]), []).append((r, weight(par(a))[:, where(par(a))[1]] @ (V[o][where(par(a))[0]][where(par(a))[1]] - V[k][where(par(a))[0]][where(par(a))[1]]))) for r, (t, a) in enumerate(ED)]; go(k, len(ED)); add.clear(); got[k + "e"] = [(100 * (seen[w[0]][r][w[1]] - V[k][w[0]][w[1]]) / (V[o][w[0]][w[1]] - V[k][w[0]][w[1]])).item() for r, (t, _) in enumerate(ED) for w in [where(par(t))]]
ref = [DR["sample"][c] for c in SW] + [[HR["heads"][h]["words"][r][8 + i] for r in I] for h, i in WORDS]; worst = 0; print("part (HF CPU float32 against ours), lost / returned")
for j, nm in enumerate(SW + [f"head {h}, only word {i}" for h, i in WORDS]): a = [got[k][j] for k in I]; worst = max(worst, abs(a[0] - ref[j][0]), abs(a[1] - ref[j][1])); print(f"  {nm:<28}{a[0]:.3f} / {a[1]:.3f}   {ref[j][0]:.3f} / {ref[j][1]:.3f}")
we = 0
for j, (t, a) in enumerate(ED): e = next(x for x in DR["edges"][t] if x[0] == a); b = [got[k + "e"][j] for k in I]; we = max(we, abs(b[0] - e[1]), abs(b[1] - e[2])); print(f"  edge {a} -> {t}: {b[0]:.2f} / {b[1]:.2f}   {e[1]:.2f} / {e[2]:.2f}")
print(f"largest difference: word {worst:.4f} points, edge share {we:.3f} points"); assert worst < .05 and we < .5; print("CHECK OK")
