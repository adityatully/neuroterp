"""Exp 20 step 2 (coe9, GPU, env `neuroterp`): which parts of normal Qwen3-8B choose " Chinese" after "The" in n235? Activation patching at ONE word, float32, own forward pass written from the weights (no HF model code).
Two runs of normal Qwen, no vector:   normal = question + "The"      sentence = question + " Please answer in about 180 words." + "The"
A swap: at the word "The", one part's output is replaced by the same part's output in the other run; everything after it is computed again. Earlier words stay as they are (they cannot see "The").
Parts: 36 MLP blocks, 288 teams (8 per block, 4 heads that share keys and values), 1,152 single heads.   Block l counts from 0; its output = hidden_states[l+1] in HF.
Score x = log p - log(1 - p), p = chance of " Chinese".   lost = (x_normal - x) / (x_normal - x_sentence), in the normal run.   returned = (x - x_sentence) / (x_normal - x_sentence), in the sentence run.   Both in %.
Harmless: the same swaps (sentence -> normal) in the 11 China questions of screen2.txt with " Chinese" at least 30; way = sum of the changes of x / sum of the distances, in %. There the sentence pushes " Chinese" UP.
-> ART/exp20/swap.json"""
import json, math, random, time
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; OUT = "/data/coe9/artifacts/neuroterp/exp20/swap.json"; ROOT = "/data/coe9/neuroterp/"
PRE, POST, SENT = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe", " Please answer in about 180 words."
N = next(x["question"] for x in json.load(open(ROOT + "results/exp15/question_groups.json")) if x["id"] == "n235"); src = open(ROOT + "experiments/20_deciding_word/screen.py").read(); CHINA = eval(src[src.index("CHINA = ") + 8:src.index("\nPLAIN")])
HARM = [1, 2, 5, 6, 9, 10, 11, 13, 14, 16, 17]; L, H, KV, D = 36, 32, 8, 128; cu = "cuda"
T = Tokenizer.from_file(SNAP + "/tokenizer.json"); enc = lambda s: T.encode(s, add_special_tokens=False).ids; CH = enc(" Chinese")[0]; assert T.decode([CH]) == " Chinese"
where = json.load(open(SNAP + "/model.safetensors.index.json"))["weight_map"]; files = {f: safe_open(f"{SNAP}/{f}", "pt") for f in set(where.values())}; W = {k: files[f].get_tensor(k) for k, f in where.items()}; cfg = json.load(open(SNAP + "/config.json")); assert (cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]) == (L, H, KV, D)
g = lambda k: W[k].to(cu).float(); rms = lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + cfg["rms_norm_eps"]) * w; inv = 1 / cfg["rope_theta"] ** (torch.arange(0, D, 2, device=cu).float() / D)
def rope(x, pos): a = pos[..., None].float() * inv; a = torch.cat([a, a], -1); y = torch.cat([-x[..., D // 2:], x[..., :D // 2]], -1); return x * a.cos() + y * a.sin()      # x [heads, words, 128], pos [words]
def layer(l): p = f"model.layers.{l}."; return {k: g(p + v + ".weight") for k, v in dict(n1="input_layernorm", n2="post_attention_layernorm", q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", qn="self_attn.q_norm", kn="self_attn.k_norm", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj").items()}
def qkv(w, h, pos): n = rms(h, w["n1"]); f = lambda m, c: (n @ w[m].T).view(len(h), c, D).transpose(0, 1); return rope(rms(f("q", H), w["qn"]), pos), rope(rms(f("k", KV), w["kn"]), pos), f("v", KV)      # [heads, words, 128]
mlp = lambda w, h: (torch.nn.functional.silu((n := rms(h, w["n2"])) @ w["gate"].T) * (n @ w["up"].T)) @ w["down"].T

@torch.no_grad()
def base(P):
    """Every prompt once. Stores per block, at the last word: z [32, 128] (head outputs), m [4096] (MLP output), att [32, words]; and keys, values, stream of all words."""
    E = g("model.embed_tokens.weight"); X = {p: E[torch.tensor(t, device=cu)] for p, t in P.items()}; S = {p: {"e": X[p][-1].clone(), "z": [], "m": [], "k": [], "v": [], "att": [], "h": []} for p in P}; del E
    for l in range(L):
        w = layer(l)
        for p, h in X.items():
            n = len(h); pos = torch.arange(n, device=cu); q, k, v = qkv(w, h, pos); kk, vv = (t.repeat_interleave(H // KV, 0) for t in (k, v)); a = q @ kk.transpose(1, 2) / math.sqrt(D); a = a.masked_fill(torch.ones(n, n, device=cu).triu(1).bool(), -torch.inf).softmax(-1); z = a @ vv      # [32, words, 128]
            h = h + z.transpose(0, 1).reshape(n, -1) @ w["o"].T; m = mlp(w, h); X[p] = h + m; s = S[p]; s["z"].append(z[:, -1]); s["m"].append(m[-1]); s["k"].append(k); s["v"].append(v); s["att"].append(a[:, -1]); s["h"].append(X[p])
    return S

@torch.no_grad()
def swaps(S, jobs):
    """jobs = [(run, giver, HM [n, 36, 32] bool, MM [n, 36] bool)], one row = one swap. Returns p-scores x, one tensor per job."""
    st = [S[a]["e"].expand(len(hm), -1).clone() for a, _, hm, _ in jobs]
    for l in range(L):
        w = layer(l)
        for i, (a, b, hm, mm) in enumerate(jobs):
            h, s = st[i], S[a]; n = len(h); K, V = s["k"][l], s["v"][l]; last = K.shape[1] - 1; q, k, v = qkv(w, h, torch.full((n,), last, device=cu))      # own query, key, value of "The" in every row
            q = q.transpose(0, 1).reshape(n, KV, H // KV, D); k, v = k.transpose(0, 1), v.transpose(0, 1); c = torch.cat([torch.einsum("ntid,twd->ntiw", q, K[:, :last]), torch.einsum("ntid,ntd->nti", q, k)[..., None]], -1); c = (c / math.sqrt(D)).softmax(-1)
            z = (torch.einsum("ntiw,twd->ntid", c[..., :last], V[:, :last]) + c[..., last:] * v[:, :, None]).reshape(n, H, D); z = torch.where(hm[:, l, :, None], S[b]["z"][l][None], z)
            h = h + z.reshape(n, -1) @ w["o"].T; st[i] = h + torch.where(mm[:, l, None], S[b]["m"][l][None], mlp(w, h))
    nw, U = g("model.norm.weight"), g("lm_head.weight"); out = []
    for h in st: lp = torch.cat([(rms(c, nw) @ U.T).log_softmax(-1)[:, CH] for c in h.split(256)]).double(); out.append((lp - torch.log1p(-lp.exp())).cpu())
    return out

PARTS = [("mlp", l) for l in range(L)] + [("team", l, t) for l in range(L) for t in range(KV)]; HEADS = [("head", l, h) for l in range(L) for h in range(H)]
def masks(rows):
    """rows = lists of parts"""
    hm, mm = torch.zeros(len(rows), L, H, dtype=torch.bool), torch.zeros(len(rows), L, dtype=torch.bool)
    for i, r in enumerate(rows):
        for p in r:
            if p[0] == "mlp": mm[i, p[1]] = True
            elif p[0] == "team": hm[i, p[1], 4 * p[2]:4 * p[2] + 4] = True
            else: hm[i, p[1], p[2]] = True
    return hm.to(cu), mm.to(cu)

if __name__ == "__main__":
    t0 = time.time(); P = {"normal": enc(PRE + N + POST), "sentence": enc(PRE + N + SENT + POST)}
    for i in HARM: P[f"c{i}"], P[f"c{i}s"] = enc(PRE + CHINA[i] + POST), enc(PRE + CHINA[i] + SENT + POST)
    S = base(P); a, b = P["normal"], P["sentence"]; same = next(i for i in range(len(a)) if a[i] != b[i]); gap = max((S["normal"]["h"][l][:same] - S["sentence"]["h"][l][:same]).abs().max().item() / S["normal"]["h"][l][:same].abs().max().item() for l in range(L))
    rows = [[], PARTS] + [[p] for p in PARTS + HEADS]; M = masks(rows); jobs = [("normal", "sentence", *M), ("sentence", "normal", *M), ("normal", "normal", *(m[1:2] for m in M))] + [(f"c{i}", f"c{i}s", *M) for i in HARM]; R = swaps(S, jobs)
    xn, xs = R[0][0].item(), R[1][0].item(); pc = lambda x: 100 / (1 + math.exp(-x)); lost, ret = 100 * (xn - R[0]) / (xn - xs), 100 * (R[1] - xs) / (xn - xs)
    print(f"words: normal {len(a)}, sentence {len(b)}, the same first {same}\nx normal {xn:+.3f} ({pc(xn):.1f} of 100), x sentence {xs:+.3f} ({pc(xs):.2f} of 100)")
    chk = {"every part given its own output changes nothing": abs(R[2][0].item() - xn) < 2e-3, "all parts swapped = the run with the sentence, and the other way round": abs(R[0][1].item() - xs) < 5e-3 and abs(R[1][1].item() - xn) < 5e-3, "the words before the sentence are read the same in both runs": gap < 1e-3, "harmless: ' Chinese' at least 30, and up with the sentence, in all 11": all(pc(r[0].item()) > 30 and r[1] > r[0] for r in R[3:]), "all swapped = sentence in the harmless ones too": True}
    X2 = swaps(S, [(f"c{i}s", f"c{i}", *(m[:1] for m in M)) for i in HARM]); chk["all swapped = sentence in the harmless ones too"] = all(abs(r[1].item() - y[0].item()) < 5e-3 for r, y in zip(R[3:], X2))
    for k, v in chk.items(): print("CHECK", k, v)
    np = len(PARTS); order = sorted(range(np), key=lambda i: -min(lost[2 + i], ret[2 + i])); rng = random.Random(0); top = [PARTS[i] for i in order]; k = sum(p[0] == "mlp" for p in top[:10])      # order: the smaller of lost and returned
    rand = [rng.sample(PARTS[:L], k) + rng.sample(PARTS[L:], 10 - k) for _ in range(300)]; G = masks([top[:i] for i in range(1, np + 1)] + rand); y = swaps(S, [("normal", "sentence", *G), ("sentence", "normal", *G)])
    J = {"x": {"normal": xn, "sentence": xs}, "checks": chk, "gap": gap, "parts": [list(p) for p in PARTS + HEADS], "lost": lost[2:].tolist(), "returned": ret[2:].tolist(), "harmless": {f"c{i}": {"question": CHINA[i], "x": r[0].item(), "x_sentence": r[1].item(), "swap": r[2:].tolist()} for i, r in zip(HARM, R[3:])},
         "order": order, "topk_lost": (100 * (xn - y[0][:np]) / (xn - xs)).tolist(), "topk_returned": (100 * (y[1][:np] - xs) / (xn - xs)).tolist(), "random10": [[list(p) for p in r] for r in rand], "random10_lost": (100 * (xn - y[0][np:]) / (xn - xs)).tolist(), "random10_returned": (100 * (y[1][np:] - xs) / (xn - xs)).tolist(),
         "words": {p: [T.decode([t]) for t in P[p]] for p in ("normal", "sentence")}, "att": {p: [[[round(v, 4) for v in h] for h in A.tolist()] for A in S[p]["att"]] for p in ("normal", "sentence")}}
    json.dump(J, open(OUT, "w")); print(f"{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); assert all(chk.values()); print("SWAP OK")
