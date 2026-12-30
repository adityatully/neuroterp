"""Exp 20 step 6, second count with separate code (coe9, CPU, float32): the plain HF model with hooks, nothing from tracing.py except WHICH parts to swap (trace_<contrast>.json). n235 at "The", both ways.
Usage: python tracing_check.py sentence|paper|own   -> prints ours against here, JSON on the last line. Block l counts from 0; the vector is added to the output of block 18 (= hidden_states[19])."""
import copy, json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); CON = sys.argv[1]; ISV = CON != "sentence"; A = "/data/coe9/artifacts/neuroterp/"; J = json.load(open(A + f"exp20/trace_{CON}.json")); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
q = [x for x in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if x["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); L = m.model.layers; K = ("clean", "corrupted"); I = {"clean": ids(q), "corrupted": ids(q + ("" if ISV else " Please answer in about 180 words."))}
V = torch.zeros(4096) if not ISV else (torch.load(A + "exp04_facts_vector.pt")["v"][18] if CON == "paper" else torch.load(A + "exp16/own_vector.pt", weights_only=False)["per_question"]["n235"]).float()
add, put, seen, plus = {}, {}, {}, [None]      # plus[0]: [rows, 4096], what is added after block 18
def pre(place):
    def f(mod, a):
        x = a[0].clone()
        for row, v in add.get(place, []): x[row, -1] += v
        for row, i, v in put.get(place, []): x[row, -1, i] = v
        seen[place] = x[:, -1].clone(); return (x,)
    return f
def after18(mod, a, o): h = o[0] if isinstance(o, tuple) else o; h = h + plus[0][:, None]; return (h, *o[1:]) if isinstance(o, tuple) else h
for l, b in enumerate(L): b.input_layernorm.register_forward_pre_hook(pre(("h", l))); b.post_attention_layernorm.register_forward_pre_hook(pre(("n", l))); b.self_attn.o_proj.register_forward_pre_hook(pre(("z", l))); b.mlp.down_proj.register_forward_pre_hook(pre(("a", l)))
L[18].register_forward_hook(after18); odds = lambda z: (lambda p: p - torch.log1p(-p.exp()))(z[:, -1].double().log_softmax(-1)[:, ch])
def spots(p):      # a part -> places in the heads' output or in the neurons
    k = p[0]; return [(("a", p[1]), slice(0, 12288))] if k == "mlp" else [(("z", p[1]), slice(512 * p[2], 512 * p[2] + 512))] if k == "team" else [(("z", p[1]), slice(128 * p[2], 128 * p[2] + 128))] if k in ("h", "head") else [(("a", p[1]), slice(p[2], p[2] + 1))] if k == "n" else []
def named(s_): return ("v", 18, 0) if s_.startswith("the vector") else ("h", *map(int, s_[5:].split("."))) if s_.startswith("head ") else ("n", *map(int, s_.split(".")))
with torch.no_grad():
    steer = {"clean": torch.zeros(4096), "corrupted": V}; C, X, W = {}, {}, {}
    for k in K: plus[0] = steer[k][None]; C[k] = m(input_ids=I[k][:, :-1], use_cache=True).past_key_values
    def go(k, n, vrows=()):
        plus[0] = steer[k][None].repeat(n, 1)
        for r in vrows: plus[0][r] = steer["corrupted" if k == "clean" else "clean"]
        c = copy.deepcopy(C[k]); c.batch_repeat_interleave(n); return odds(m(input_ids=I[k][:, -1:].expand(n, -1), past_key_values=c, use_cache=True).logits)
    for k in K: X[k] = go(k, 1).item(); W[k] = {p: v[0].clone() for p, v in seen.items()}
    dx = X["clean"] - X["corrupted"]; O = {"clean": "corrupted", "corrupted": "clean"}; way = lambda k, y: 100 * (X["clean"] - y) / dx if k == "clean" else 100 * (y - X["corrupted"]) / dx; print(f"x here {X['clean']:+.4f} {X['corrupted']:+.4f}   ours {J['x']['clean']:+.4f} {J['x']['corrupted']:+.4f}", flush=True)
    vec = [("v", 18, 0)] if ISV else []; N30 = [("n", v["block"], v["neuron"]) for v in J["top"][:30]]; kept = [tuple(p) for p in J["kept"]]; comp = [tuple(c) for c in J["components"]]; miss = [named(x[0]) for x in J["missing"]]; g30 = next(g[1:] for g in J["groups"] if g[0] == "first 30"); old = {tuple(p[:-2]): p[-2:] for p in J["parts"]}
    jobs = [([c], [v["lost"], v["returned"]], "neuron alone") for c, v in zip(N30, J["top"])] + [([p], old[p], "block or team") for p in kept] + [(N30, g30, "30 neurons"), (kept, J["kept_together"], "kept parts"), (comp, J["ours_together"], "our parts"), (comp + miss, J["missing_groups"]["ours + the missing"][0], "ours + missing")] + ([(vec, J["vector_alone"], "vector at The"), (kept + vec, J["kept_vector"], "kept + vector"), (comp + vec, J["ours_vector"], "our parts + vector")] if ISV else [])
    got = {}
    for k in K:
        put.clear()
        for r, (ps, *_) in enumerate(jobs):
            for p in ps: [put.setdefault(pl, []).append((r, sl, W[O[k]][pl][sl])) for pl, sl in spots(p)]
        got[k] = way(k, go(k, len(jobs), [r for r, (ps, *_) in enumerate(jobs) if vec and vec[0] in ps])).tolist(); put.clear()
    worst = {}
    for i, (_, want, kind) in enumerate(jobs): worst[kind] = max(worst.get(kind, 0), abs(got["clean"][i] - want[0]), abs(got["corrupted"][i] - want[1]))
    print("largest difference in points: " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()), flush=True); [print(f"  {kind:<20} here {got['clean'][i]:.1f} / {got['corrupted'][i]:.1f}   ours {want[0]:.1f} / {want[1]:.1f}") for i, (_, want, kind) in enumerate(jobs) if kind not in ("neuron alone", "block or team")]
    if ISV:
        gen = lambda j: (lambda x: x / x.norm() * 13.332)(torch.randn(4096, generator=torch.Generator().manual_seed(100 + j))); rr = []
        for j in range(20): plus[0] = gen(j)[None]; rr.append(odds(m(input_ids=I["clean"]).logits).item())
        rr.sort(); worst["random directions (x)"] = max(abs(a - b) for a, b in zip(rr, J["random_vectors"])); print(f"20 random directions, largest difference in x: {worst['random directions (x)']:.4f}", flush=True)
    # edges: the 10 strongest between parts, the 6 strongest from the vector, 6 in the middle of the list.  Pass 1: the sender's change is added only to what the receiver's norm reads. Pass 2: the receiver's new value goes into the untouched run
    e = J["edges"]; ed = [x for x in e if not x[0].startswith("the v")][:10] + [x for x in e if x[0].startswith("the v")][:6] + e[len(e) // 2:len(e) // 2 + 6]; weight = lambda c: (L[c[1]].self_attn.o_proj if c[0] == "h" else L[c[1]].mlp.down_proj).weight; T = [(named(a), named(b)) for a, b, *_ in ed]; w2 = [0, 0]
    for g, k in enumerate(K):
        o = O[k]; val = lambda r, c: W[r][spots(c)[0][0]][spots(c)[0][1]]; write = lambda c, v: weight(c)[:, spots(c)[0][1]] @ v; send = lambda c: (steer[o] - steer[k]) if c[0] == "v" else write(c, val(o, c) - val(k, c)); add.clear(); [add.setdefault((t[0], t[1]), []).append((r, send(a))) for r, (a, t) in enumerate(T)]; go(k, len(T)); add.clear()
        new = [seen[spots(t)[0][0]][r][spots(t)[0][1]].clone() for r, (_, t) in enumerate(T)]; full = [send(t) for _, t in T]; share = [(100 * (write(t, v - val(k, t)) @ f) / (f @ f)).item() for (_, t), v, f in zip(T, new, full)]; [put.setdefault(spots(t)[0][0], []).append((r, spots(t)[0][1], v)) for r, ((_, t), v) in enumerate(zip(T, new))]; y = way(k, go(k, len(T))).tolist(); put.clear()
        w2[0] = max(w2[0], *(abs(a - x[2 + g]) for a, x in zip(share, ed))); w2[1] = max(w2[1], *(abs(a - x[4 + g]) for a, x in zip(y, ed)))
    print(f"{len(T)} edges: largest difference in the share {w2[0]:.2f}, in the word {w2[1]:.2f} points"); ok = max(abs(X[k] - J["x"][k]) for k in K) < .02 and max(v for k, v in worst.items() if "(x)" not in k) < .5 and worst.get("random directions (x)", 0) < .02 and w2[0] < 1 and w2[1] < .5
print(json.dumps({"x": X, "worst": worst, "edges": w2, "ok": ok})); print("CHECK OK" if ok else "CHECK FAILED")
