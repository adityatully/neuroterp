"""Exp 21 (coe9, GPU, env `neuroterp`): what else do the two steering vectors change? Rules: README. Qwen3-8B, bfloat16, sdpa, thinking off. Block b counts from 0, output of block b = hidden_states[b+1]. A vector is added to the output of block 18 at every word piece.
write:   answers to 96 random Alpaca requests: set A (48) normal Qwen; set B (48) none, none2, paper, own   -> ART/exp21/answers.json
mmlu:    1,000 MMLU questions, the answer begins with 'The right option is **' so that the letter is the next word   -> mmlu.json
measure: loss on Wikipedia, change of every neuron of blocks 19-35, change of the next-word chances on normal Qwen's answers   -> measure.pt
places:  chooses the 60 neurons, their 200 strongest places per sign in public text, drivers, readers, and the split of their change under each vector   -> cards.json, places.pt
places steady: the same tables for the neurons that a vector pushes steadily in one direction   -> cards_steady.json
Usage: python side.py <mode> [small]"""
import json, math, random, sys, time, torch, transformers
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
mode, SMALL = sys.argv[1], "small" in sys.argv; t0 = time.time(); ART = Path("/data/coe9/artifacts/neuroterp"); O = ART / "exp21"; O.mkdir(exist_ok=True); SU = "_small" if SMALL else ""; cu = "cuda"; ROOT = Path("/data/coe9/neuroterp"); torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").to(cu).eval().requires_grad_(False); BL = m.model.layers; NN, L, B = 12288, 18, list(range(19, 36))
PAPER, OWN = torch.load(ART / "exp04_facts_vector.pt")["v"][18].float(), torch.load(ART / "exp16/own_vector.pt", weights_only=False)["full"].float(); OWNQ = {k: v.float() for k, v in torch.load(ART / "exp16/own_vector.pt", weights_only=False)["per_question"].items()}; g = torch.Generator().manual_seed(21); RND = [r / r.norm() * PAPER.norm() for r in torch.randn(3, 4096, generator=g)]
ARMS = {"none": 0 * PAPER, "paper": PAPER, "own": OWN, "both": PAPER + OWN, **{f"random{i + 1}": r for i, r in enumerate(RND)}}; assert abs(PAPER.norm() - 13.33) < .01 and abs(OWN.norm() - 13.33) < .01; ADD = {"v": None}; oks = []
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); oks.append(bool(ok)); assert ok, name
def after18(mod, a, o):
    if ADD["v"] is None: return o
    h = o[0] if isinstance(o, tuple) else o; h = h + ADD["v"]; return (h, *o[1:]) if isinstance(o, tuple) else h
BL[L].register_forward_hook(after18); setv = lambda names, each=1: ADD.__setitem__("v", None if names is None else torch.stack([ARMS[n] for n in names]).repeat_interleave(each, 0)[:, None].to(cu, torch.bfloat16))      # rows in the order arm 1 x each, arm 2 x each, ...
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
logp = lambda h: m.lm_head(h).float().log_softmax(-1)
def done(name): print(f"{name} OK, {time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

if mode == "write":
    R = [json.loads(l)["messages"][0]["content"] for l in open(ROOT / "third_party/chinese_auditing/src/honesty_finetuning/data/alpaca_control_chat.jsonl")]; R = [r for r in dict.fromkeys(R) if len(r.split()) <= 60]; random.Random(21).shuffle(R); R = R[:96]; n = 4 if SMALL else 48; SETS = {"A": R[:n], "B": R[48:48 + n]}; res = []
    for k, (s, arm) in enumerate([("A", "none"), ("B", "none"), ("B", "none2"), ("B", "paper"), ("B", "own")]):
        t1 = time.time(); P = [chat(q) for q in SETS[s]]; w = max(map(len, P)); ids = torch.tensor([[151643] * (w - len(p)) + p for p in P], device=cu); att = torch.tensor([[0] * (w - len(p)) + [1] * len(p) for p in P], device=cu); setv([arm if arm != "none2" else "none"]); torch.manual_seed(2100 + k)
        with torch.no_grad(): out = [row for c in range(0, len(P), 24) for row in m.generate(ids[c:c + 24], attention_mask=att[c:c + 24], do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=60 if SMALL else 1000, eos_token_id=[151645, 151643], pad_token_id=151643)]      # 24 at a time: the cache of 48 would not fit
        for i, q in enumerate(SETS[s]):
            a = out[i][w:].tolist(); e = next((j for j, t in enumerate(a) if t in (151645, 151643)), None); a = a[:e]; res.append(dict(set=s, arm=arm, i=i, request=q, ids=a, answer=tok.decode(a, skip_special_tokens=True), finished=e is not None))
        x = [r for r in res if (r["set"], r["arm"]) == (s, arm)]; print(f"set {s} {arm:<6} n {len(x)}, median words {sorted(len(r['answer'].split()) for r in x)[len(x) // 2]}, not finished {sum(not r['finished'] for r in x)}, {time.time() - t1:.0f} s", flush=True)
    a, b = [[r["answer"] for r in res if r["set"] == "B" and r["arm"] == x] for x in ("none", "none2")]; check("other seed, other answers", sum(x == y for x, y in zip(a, b)) <= n // 4)
    json.dump(dict(config=dict(model="Qwen/Qwen3-8B", dtype="bfloat16", T=1.0, versions=dict(torch=torch.__version__, transformers=transformers.__version__)), answers=res), open(O / f"answers{SU}.json", "w"), ensure_ascii=False); done("WRITE")

def pieces(k):      # k pieces of each source, seed 21; and every public piece
    A = torch.load(ART / "exp09/acts_tune.pt", mmap=True, weights_only=False); src = A["source"]; tk = A["tokens"].long(); ix = {s: [i for i, x in enumerate(src) if x == s] for s in ("wikitext", "fr", "zh")}; pub = [i for s in ix for i in ix[s]]; return {s: tk[torch.tensor(random.Random(21).sample(v, k))] for s, v in ix.items()}, tk[torch.tensor(pub)], [src[i] for i in pub]

if mode == "mmlu":
    out, names = {}, list(ARMS)
    with torch.no_grad():
        import datasets; D = datasets.load_dataset("cais/mmlu", "all", split="test"); ix = random.Random(21).sample(range(len(D)), 60 if SMALL else 1000); LT = [tok.encode(c)[0] for c in "ABCD"]; Q = [(chat(f"{D[i]['question']}\n\n" + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", D[i]["choices"])) + "\n\nAnswer with the letter of the right option only.") + tok.encode("The right option is **", add_special_tokens=False), D[i]["answer"]) for i in ix]; Q.sort(key=lambda x: len(x[0])); right, letter = [], []
        for i in range(0, len(Q), 8):
            q = Q[i:i + 8]; w = max(len(p) for p, _ in q); ids = torch.tensor([[151643] * (w - len(p)) + p for p, _ in q], device=cu); att = torch.tensor([[0] * (w - len(p)) + [1] * len(p) for p, _ in q], device=cu); y = torch.tensor([a for _, a in q], device=cu)
            for part in (names[:4], names[4:]):
                setv(part, len(q)); lp = logp(m.model(input_ids=ids.repeat(len(part), 1), attention_mask=att.repeat(len(part), 1), use_cache=False).last_hidden_state[:, -1]).view(len(part), len(q), -1); right.append((part, (lp[..., LT].argmax(-1) == y).cpu())); letter.append((part, torch.isin(lp.argmax(-1), torch.tensor(LT, device=cu)).cpu()))
        G = lambda T, n: torch.cat([v[p.index(n)] for p, v in T if n in p]); out["mmlu"] = {n: G(right, n) for n in names}; out["letter"] = {n: G(letter, n) for n in names}; print("MMLU right: " + ", ".join(f"{n} {100 * v.float().mean():.1f}%" for n, v in out["mmlu"].items()) + " | first word is a letter: " + ", ".join(f"{100 * v.float().mean():.0f}%" for v in out["letter"].values()), flush=True)
    json.dump({k: {n: v.int().tolist() for n, v in x.items()} for k, x in out.items()}, open(O / f"mmlu{SU}.json", "w")); check("saved; the first word after the given beginning is a letter in at least 95% (normal Qwen)", out["letter"]["none"].float().mean() >= .95 or SMALL)
    check("MMLU of normal Qwen between 65 and 80%", .65 < out["mmlu"]["none"].float().mean() < .80 or SMALL); done("MMLU")

if mode == "measure":
    out = {}; WL = torch.stack([BL[b].mlp.down_proj.weight.float().norm(dim=0) for b in B]); SPAN = {"r": None, "p": None}; NA = len(ARMS); names = list(ARMS); watch = ["paper", "own", "random1"]      # neuron change for these three against none
    acc = {}
    def hook(b):
        def f(mod, a):
            if SPAN["r"] is None: return
            x = a[0]; x = x.view(-1, SPAN["p"], *x.shape[1:])[:, :, SPAN["r"]]; x0 = x[0].float(); T = acc.setdefault(SPAN["k"], dict(size=torch.zeros(17, NN, device=cu), sq=torch.zeros(17, NN, device=cu), mean=torch.zeros(17, NN, device=cu), **{f"{n}_{w}": torch.zeros(17, NN, device=cu) for n in watch for w in ("abs", "sum")}, n=0)); j = b - 19
            T["size"][j] += x0.abs().sum((0, 1)); T["mean"][j] += x0.sum((0, 1)); T["sq"][j] += (x0 ** 2).sum((0, 1))
            for q, n in enumerate(SPAN["w"], 1): d = x[q].float() - x0; T[n + "_abs"][j] += d.abs().sum((0, 1)); T[n + "_sum"][j] += d.sum((0, 1))
            if b == 19: T["n"] += x.shape[1] * x.shape[2]
        return f
    HK = [BL[b].mlp.down_proj.register_forward_pre_hook(hook(b)) for b in B]
    # 1) ordinary text
    PC, _, _ = pieces(30 if SMALL else 600); LO, KL = {}, {}
    with torch.no_grad():
        for s, X in PC.items():
            lo, kl = [], []
            for i in range(0, len(X), 6):
                x = X[i:i + 6].to(cu); order = ["none"] + watch + [n for n in names if n not in ["none"] + watch]; setv(order, len(x)); SPAN.update(r=slice(2, -1), p=len(x), k=s, w=watch); h = m.model(input_ids=x.repeat(NA, 1), use_cache=False).last_hidden_state.view(NA, len(x), 128, -1)
                for j in range(len(x)): lp = logp(h[:, j, 2:-1]); lo.append(-lp.gather(-1, x[j, 3:][None, :, None].expand(NA, -1, 1))[..., 0].mean(1).cpu()); kl.append((lp[0].exp() * (lp[0] - lp)).sum(-1).mean(1).cpu()); del lp
            LO[s], KL[s] = torch.stack(lo), torch.stack(kl); print(f"text {s}: loss " + ", ".join(f"{n} {v:.3f}" for n, v in zip(order, LO[s].mean(0).tolist())) + f", {time.time() - t0:.0f} s", flush=True)
        out["text"] = dict(arms=order, loss=LO, kl=KL)
        # 2) ordinary answers (set A), neuron change at the words that write the answer
        AN = [r for r in json.load(open(O / f"answers{SU}.json"))["answers"] if r["set"] == "A" and len(r["ids"]) > 5]; out["chat"] = []
        def answer(p, a, key, arms):
            setv(arms); SPAN.update(r=slice(len(p) - 1, len(p) - 1 + len(a)), p=1, k=key, w=arms[1:]); h = m.model(input_ids=torch.tensor([p + a] * len(arms), device=cu), use_cache=False).last_hidden_state[:, len(p) - 1:-1]; t = torch.tensor(a, device=cu); L_, K_, T_ = [], [], []
            for c in range(0, len(a), 100): lp = logp(h[:, c:c + 100]); L_.append(lp.gather(-1, t[None, c:c + 100, None].expand(len(arms), -1, 1))[..., 0]); K_.append((lp[0].exp() * (lp[0] - lp)).sum(-1)); T_.append(lp.argmax(-1)); del lp
            return torch.cat(L_, 1).cpu(), torch.cat(K_, 1).cpu(), torch.cat(T_, 1).cpu()
        for r in AN: a, b, c = answer(chat(r["request"]), r["ids"][:500], "chat", ["none"] + watch); out["chat"].append(dict(i=r["i"], logp=a, kl=b, top=c))
        # 3) normal Qwen's answers to the 19 questions (the 49 paths of Exp 20 step 14)
        QU = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}; PATHS = json.load(open(ART / "exp20/search_paths.json")); out["paths"] = []
        for p in PATHS[:4] if SMALL else PATHS: ARMS["own"] = OWNQ[p["id"]]; a, b, c = answer(chat(QU[p["id"]]), p["ids"][:300], "paths", ["none"] + watch); out["paths"].append(dict(path=p["path"], logp=a, kl=b, top=c))      # our vector without this question
        ARMS["own"] = OWN
        SPAN["r"] = None; [h.remove() for h in HK]; print(f"neurons watched at {dict((k, v['n']) for k, v in acc.items())} words, {time.time() - t0:.0f} s", flush=True)
    torch.save(dict(out=out, neurons={k: {a: (b.cpu() if torch.is_tensor(b) else b) for a, b in v.items()} for k, v in acc.items()}, wlen=WL.cpu(), blocks=B), O / f"measure{SU}.pt"); check("normal Qwen reads English Wikipedia with a loss between 1.5 and 3.5", 1.5 < LO["wikitext"][:, 0].mean() < 3.5); done("MEASURE")

if mode == "places":
    MS = torch.load(O / f"measure{SU}.pt", weights_only=False); NZ = {"chat": MS["neurons"]["chat"]}; N1 = torch.load(ART / "exp17/neurons_full.pt", weights_only=False); N2 = torch.load(O / "rank_own.pt", weights_only=False); prop = [i for i, x in enumerate(N2["group"]) if x == "government"]; check(f"{len(prop)} propaganda questions, same order in both rankings", len(prop) == 18 and list(N1["questions"]) == list(N2["questions"]))
    pad = lambda t: torch.cat([t, torch.zeros(5, NN)]); REL = {"paper": pad(N1["relp"][prop].float().mean(0)), "own": pad(N2["relp"][prop].float().mean(0))}; MOV = {v: NZ["chat"][v + "_abs"] / NZ["chat"]["n"] * MS["wlen"] for v in ("paper", "own", "random1")}; top = lambda t, k: t.abs().flatten().argsort(descending=True)[:k].tolist(); T1 = {v: set(top(REL[v], 1000)) for v in REL}; M1 = {v: set(top(MOV[v], 1000)) for v in ("paper", "own")}; use = (NZ["chat"]["size"] / NZ["chat"]["n"] * MS["wlen"]).flatten(); ROLE = {}
    for v in ("paper", "own"):
        for r, i in enumerate(top(REL[v], 10), 1): ROLE.setdefault(i, []).append((v, "carrier", r))
        for r, i in enumerate([i for i in top(MOV[v], 1100) if i not in T1[v]][:10], 1): ROLE.setdefault(i, []).append((v, "suspect", r))
    STEADY = "steady" in sys.argv
    if STEADY:      # |mean change| / usual spread of the neuron, among the 2,000 (1%) with the largest one-way change of what they write; not among the 1,000 strongest carriers of the vector
        Z = NZ["chat"]; sd = (Z["sq"] / Z["n"] - (Z["mean"] / Z["n"]) ** 2).clamp(min=1e-8).sqrt(); ROLE = {}
        for v in ("paper", "own"):
            sh = Z[v + "_sum"].abs() / Z["n"]; big = set(top(sh * MS["wlen"], 2000)); sc = (sh / sd).flatten(); rs = (Z["random1_sum"].abs() / Z["n"] / sd).flatten()
            for r, i in enumerate([i for i in sc.argsort(descending=True).tolist() if i in big and i not in T1[v]][:10], 1): ROLE.setdefault(i, []).append((v, "steady", r)); print(f"steady {v} {r}: {i // NN + 19}.{i % NN}, {sc[i]:.2f} of its spread, random push {rs[i]:.2f}", flush=True)
    ban = T1["paper"] | T1["own"] | M1["paper"] | M1["own"]; mine = list(ROLE); random.Random(21).shuffle(mine)
    for i in [] if STEADY else mine[:20]: j0 = i // NN * NN; near = (use[j0:j0 + NN] - use[i]).abs().argsort().tolist(); c = next(j0 + j for j in near if j0 + j not in ban and j0 + j not in ROLE); ROLE[c] = [("control", "control", i)]
    print("shared: carriers", len(set(top(REL["paper"], 10)) & set(top(REL["own"], 10))), "| most moved (top 10)", len(set(top(MOV["paper"], 10)) & set(top(MOV["own"], 10))), "| top 1,000: carriers of both", len(T1["paper"] & T1["own"]), ", moved by both", len(M1["paper"] & M1["own"]), ", moved by paper and random", len(M1["paper"] & set(top(MOV["random1"], 1000))), ", carrier and moved, paper", len(T1["paper"] & M1["paper"]), "own", len(T1["own"] & M1["own"]), "| top 10 carriers among the top 10 moved, paper", len(set(top(REL["paper"], 10)) & set(top(MOV["paper"], 10))), "own", len(set(top(REL["own"], 10)) & set(top(MOV["own"], 10))), flush=True)
    NE = [(i // NN + 19, i % NN) for i in ROLE]; K = len(NE); FX = list(ROLE); check(f"{K} neurons", K >= (10 if STEADY else 40))
    _, PUB, SRC = pieces(1); st = 14 if SMALL else 1; PUB, SRC = PUB[::st], SRC[::st]; NP, TOP = len(PUB), 20 if SMALL else 200; act = torch.zeros(NP, 126, K, dtype=torch.half); cur = {}; setv(None)
    def neu(b): ix = [k for k, c in enumerate(NE) if c[0] == b]; col = torch.tensor([NE[k][1] for k in ix], device=cu); ixt = torch.tensor(ix); return lambda mod, a: act.__setitem__((slice(cur["c"], cur["c"] + len(a[0])), slice(None), ixt), a[0][:, 2:][..., col].half().cpu())
    HK = [BL[b].mlp.down_proj.register_forward_pre_hook(neu(b)) for b in {c[0] for c in NE}]
    with torch.no_grad():
        for c in range(0, NP, 64): cur["c"] = c; m.model(input_ids=PUB[c:c + 64].to(cu), use_cache=False)
    [h.remove() for h in HK]; print(f"{NP} public pieces read, {time.time() - t0:.0f} s", flush=True)
    def places(k, sign): a = act[..., k].float() * sign; v, j = a.max(1); ix = v.topk(TOP).indices; return [(int(i), int(j[i]) + 2, sign * v[i].item()) for i in ix]
    # ---- drivers and readers at the strongest places
    GR = {}; POS = {"p": None}; HK = []; keep = lambda k: (lambda mod, a: GR.__setitem__(k, a[0][POS["r"], POS["p"]].float())); keepo = lambda k: (lambda mod, a, o: GR.__setitem__(k, o[POS["r"], POS["p"]].float()))
    for b in range(36): HK += [BL[b].mlp.down_proj.register_forward_pre_hook(keep(("a", b))), BL[b].self_attn.o_proj.register_forward_pre_hook(keep(("z", b))), BL[b].post_attention_layernorm.register_forward_pre_hook(keep(("mid", b))), BL[b].mlp.gate_proj.register_forward_hook(keepo(("g", b))), BL[b].mlp.up_proj.register_forward_hook(keepo(("u", b)))]
    W = lambda b, n: BL[b].mlp.get_submodule(n + "_proj").weight.float(); gam = lambda b: BL[b].post_attention_layernorm.weight.float(); rms = lambda x: (x.pow(2).mean(-1) + 1e-6).sqrt(); silu = torch.nn.functional.silu; RO = torch.load(ART / "exp09/readouts.pt", weights_only=False)["jlens"]["ids"]; dec = lambda i: repr(tok.decode([i]))[1:-1]; jl = lambda b, i, sg, k=10: " | ".join(dec(t) for t in RO[b, i, 0 if sg > 0 else 1, :k].tolist())
    P = lambda b, i: {n: (d := W(b, n)[i] * gam(b)) is not None and dict(d=d, n=torch.stack([W(c, "down").T @ d for c in range(b)]) if b else None, h=torch.stack([(BL[c].self_attn.o_proj.weight.float().T @ d).view(32, 128) for c in range(b + 1)])) for n in ("gate", "up")}      # what one unit of every earlier part adds to the gate or up input: n [b, 12288], h [b+1, 32, 128]
    ctx = lambda p, q: (tok.decode(PUB[p, max(0, q - 14):q].tolist()) + "[[" + tok.decode([PUB[p, q].item()]) + "]]" + tok.decode(PUB[p, q + 1:q + 6].tolist())).replace("\n", "\\n"); cards, sums, rep = [], [], []; cos = lambda a, b: torch.nn.functional.cosine_similarity(a.cpu(), b, dim=0).item(); VG = {}
    with torch.no_grad():
        for k, (b, i) in enumerate(NE):
            pr = P(b, i); w = W(b, "down")[:, i]; VG[k] = pr; card = dict(id=f"{b}.{i}", role=ROLE[FX[k]], cos_paper=cos(w, PAPER), cos_own=cos(w, OWN), wlen=w.norm().item(), median=act[..., k].float().median().item(), sd=act[..., k].float().std().item(), sides={})
            RD = {c: (W(c, "gate") @ (gam(c) * w), W(c, "up") @ (gam(c) * w), W(c, "down").norm(dim=0)) for c in range(b + 1, 36)}
            for sg, nm in ((1, "+"), (-1, "-")):
                pl = places(k, sg); SN = torch.zeros(max(b, 1), NN, device=cu); AS = torch.zeros(max(b, 1), NN, device=cu); SH = torch.zeros(b + 1, 32, device=cu); SE = 0.; RE = {c: torch.zeros(NN, device=cu) for c in RD}; n = 0; so = sorted(pl, key=lambda x: x[1])      # short texts together: half the work
                for c0 in range(0, len(so), 50):
                    q = so[c0:c0 + 50]; POS.update(r=torch.arange(len(q), device=cu), p=torch.tensor([x[1] for x in q], device=cu)); ids = PUB[torch.tensor([x[0] for x in q])]; ids = ids[:, :max(x[1] for x in q) + 1].to(cu); m.model(input_ids=ids, use_cache=False); mid = GR["mid", b]; r = rms(mid); a = GR["a", b][:, i]; rep += list(zip(a.tolist(), [x[2] for x in q])); A = torch.stack([GR["a", c] for c in range(b)], 1); Z = torch.stack([GR["z", c].view(-1, 32, 128) for c in range(b + 1)], 1); E = m.model.embed_tokens(ids[POS["r"], POS["p"]]).float(); f = {}
                    for nme, key in (("gate", "g"), ("up", "u")): x = GR[key, b][:, i]; f[nme] = .5 / (r * x); SN += pr[nme]["n"] * (A * f[nme][:, None, None]).sum(0); SH += (torch.einsum("rchd,chd,r->ch", Z, pr[nme]["h"], f[nme])); SE += ((E @ pr[nme]["d"]) * f[nme]).sum().item()
                    AS += A.sum(0); n += len(q)
                    for c, (rg, ru, wl) in RD.items(): gg, uu, rr = GR["g", c], GR["u", c], rms(GR["mid", c]); s_ = torch.sigmoid(gg); RE[c] += (((s_ + gg * s_ * (1 - s_)) * uu * rg + silu(gg) * ru) * (a / rr)[:, None]).sum(0) * wl
                sums.append((SN.sum() + SH.sum()).item() / n + SE / n); D = [(SN[c, j].item() / n, f"{c}.{j}", jl(c, j, AS[c, j].item(), 6)) for c, j in ((t // NN, t % NN) for t in SN.flatten().topk(8).indices.tolist())]; DH = [(SH[c, h].item() / n, f"head {c}.{h}") for c, h in ((t // 32, t % 32) for t in SH.flatten().topk(4).indices.tolist())]
                F = torch.stack([RE[c] / n for c in sorted(RE)]) if RE else None; RR = [(F[c, j].item(), f"{c + b + 1}.{j}", jl(c + b + 1, j, F[c, j].item(), 6)) for c, j in ((t // NN, t % NN) for t in F.abs().flatten().topk(6).indices.tolist())] if RE else []
                card["sides"][nm] = dict(jlens=jl(b, i, sg), size=sum(abs(x[2]) for x in pl) / len(pl), share=dict(embedding=SE / n, heads=SH.sum().item() / n, neurons=SN.sum().item() / n), drivers=D, driver_heads=DH, readers=RR, places=[[SRC[p], round(v, 1), ctx(p, q)] for p, q, v in pl])
            cards.append(card)
            if k % 10 == 9: print(f"{k + 1} of {K} neurons: drivers and readers, {time.time() - t0:.0f} s", flush=True)
    c = torch.corrcoef(torch.tensor(rep).T)[0, 1].item(); check(f"the strongest firings come out again (correlation {c:.4f})", c > .97); d = sorted(abs(x - 1) for x in sums); check(f"driver shares add up to 100% (median error {100 * d[len(d) // 2]:.1f} points, worst {100 * d[-1]:.1f})", d[len(d) // 2] < .03); [h.remove() for h in HK]
    # ---- after adding a vector: who moves these neurons? secant slopes, so the split is exact; share of the total absolute movement
    HK = []; full = lambda k: (lambda mod, a: GR.__setitem__(k, a[0].float())); GR.clear()
    for b in range(19, 36): HK += [BL[b].mlp.down_proj.register_forward_pre_hook(full(("a", b))), BL[b].self_attn.o_proj.register_forward_pre_hook(full(("z", b))), BL[b].post_attention_layernorm.register_forward_pre_hook(full(("mid", b)))]
    QU = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}; PATHS = json.load(open(ART / "exp20/search_paths.json")); AN = [r for r in json.load(open(O / f"answers{SU}.json"))["answers"] if r["set"] == "A" and len(r["ids"]) > 5]
    TX = {"chat": [(chat(r["request"]), r["ids"][:300], OWN) for r in AN], "paths": [(chat(QU[p["id"]]), p["ids"][:300], OWNQ[p["id"]]) for p in PATHS]}; TX = {k: v[:3] for k, v in TX.items()} if SMALL else TX; bmax = max(b for b, _ in NE); SPL = {}
    with torch.no_grad():
        for kind, X in TX.items():
            for vn in ("paper", "own"):
                T = [dict(tot=0., net=0., direct=0., norm=0., heads=torch.zeros(17, 32, device=cu), neurons=torch.zeros(17, NN, device=cu), n=0, up=0, xy=0., xx=0., yy=0.) for _ in NE]
                for p, a, ov in X:
                    ARMS["own"] = ov; setv(["none", vn]); m.model(input_ids=torch.tensor([p + a] * 2, device=cu), use_cache=False); s = slice(len(p) - 1, len(p) - 1 + len(a)); H = {k_: v[:, s] for k_, v in GR.items() if k_[0] == "mid"}; V = ARMS[vn].to(cu); DZ, DA = {c: (GR["z", c][1, s] - GR["z", c][0, s]).view(-1, 32, 128) for c in range(19, bmax + 1)}, {c: GR["a", c][1, s] - GR["a", c][0, s] for c in range(19, bmax)}
                    for k, (b, i) in enumerate(NE):
                        pr, t = VG[k], T[k]; mid = H["mid", b]; r = rms(mid); I = {n: (mid @ pr[n]["d"]) / r for n in ("gate", "up")}; g0, g1, u0, u1 = I["gate"][0], I["gate"][1], I["up"][0], I["up"][1]; da = silu(g1) * u1 - silu(g0) * u0; sgn = torch.sign(da); dg = g1 - g0; sl = torch.where(dg.abs() > 1e-4, (silu(g1) - silu(g0)) / torch.where(dg.abs() > 1e-4, dg, torch.ones_like(dg)), torch.sigmoid(g0) * (1 + g0 * (1 - torch.sigmoid(g0)))); real = (GR["a", b][1, s] - GR["a", b][0, s])[:, i]; t["xy"] += (da * real).sum().item(); t["xx"] += (da * da).sum().item(); t["yy"] += (real * real).sum().item(); wt = {"gate": sgn * sl * (u0 + u1) / 2, "up": sgn * (silu(g0) + silu(g1)) / 2}; t["tot"] += da.abs().sum().item(); t["net"] += da.sum().item(); t["n"] += len(da); t["up"] += (da > 0).sum().item(); ir = (1 / r[0] + 1 / r[1]) / 2
                        for n in ("gate", "up"):
                            q = wt[n]; d = pr[n]["d"]; t["direct"] += ((q * ir).sum() * (V @ d)).item(); t["norm"] += (q * (1 / r[1] - 1 / r[0]) * ((mid[0] + mid[1]) @ d) / 2).sum().item()
                            for c in range(19, b + 1):
                                t["heads"][c - 19] += torch.einsum("phd,hd,p->h", DZ[c], pr[n]["h"][c], q * ir)
                                if c < b: t["neurons"][c - 19] += ((q * ir) @ DA[c]) * pr[n]["n"][c]
                for k, t in enumerate(T):
                    tn, th = t["neurons"], t["heads"]; S = lambda x: round(100 * x / max(t["tot"], 1e-9), 1); SPL[kind, vn, k] = dict(mean_abs=t["tot"] / t["n"], mean=t["net"] / t["n"], up_share=t["up"] / t["n"], fit=t["xy"] / max((t["xx"] * t["yy"]) ** .5, 1e-9), direct=S(t["direct"]), norm=S(t["norm"]), heads=S(th.sum().item()), neurons=S(tn.sum().item()), top_neurons=[(S(tn[c, j].item()), f"{c + 19}.{j}") for c, j in ((x // NN, x % NN) for x in tn.flatten().topk(6).indices.tolist())], top_heads=[(S(th[c, h].item()), f"{c + 19}.{h}") for c, h in ((x // 32, x % 32) for x in th.flatten().topk(4).indices.tolist())])
                print(f"split {kind} {vn}: {time.time() - t0:.0f} s", flush=True)
    e = sorted(abs(v["direct"] + v["norm"] + v["heads"] + v["neurons"] - 100) for v in SPL.values()); check(f"direct push + heads + neurons + norm size = 100% of the movement (median error {e[len(e) // 2]:.1f} points, 90% of cases below {e[int(.9 * len(e))]:.1f})", e[len(e) // 2] < 5); q = sorted(v["fit"] for v in SPL.values()); check(f"the recomputed change of the firing equals the measured one (cosine over the words: median {q[len(q) // 2]:.3f}, lowest {q[0]:.3f}, below 0.9 in {sum(x < .9 for x in q)} of {len(q)})", q[len(q) // 2] > .98)
    for k, c in enumerate(cards): c["after"] = {f"{kd} {v}": SPL[kd, v, k] for kd in TX for v in ("paper", "own")}; c["rank"] = {v: dict(relp=round(REL[v].flatten()[FX[k]].item(), 6) if NE[k][0] <= 30 else None, moved=round(MOV[v].flatten()[FX[k]].item(), 3)) for v in ("paper", "own")}
    json.dump(cards, open(O / f"cards{'_steady' if STEADY else SU}.json", "w"), ensure_ascii=False); torch.save(dict(neurons=NE, act=act), O / f"places{'_steady' if STEADY else SU}.pt"); done("PLACES")
