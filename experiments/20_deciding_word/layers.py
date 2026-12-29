"""Exp 20 step 2, the same swaps layer by layer, as the user described them (29 Dec): clean = question alone, corrupted = question + 180-word sentence, at the word "The", corrupted -> clean.
For every block l: the whole attention output, the whole MLP output, or the residual stream after block l (= everything written in blocks 0 to l).   Engine: swap.py (float32).   `hf` = the same three with hooks on the HF model (bf16), separate code.   JSON on the last line."""
import json, math, sys, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); pc = lambda x: 100 / (1 + math.exp(-x))
if sys.argv[1] == "own":
    import swap as s
    P = {"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}; S = s.base(P); A = [[("team", l, t) for t in range(8)] for l in range(36)]; M = [[("mlp", l)] for l in range(36)]; R = [sum((A[i] + M[i] for i in range(l + 1)), []) for l in range(36)]
    x = s.swaps(S, [("clean", "corrupted", *s.masks([[]] + A + M + R))])[0].tolist(); end = s.swaps(S, [("corrupted", "clean", *s.masks([[]]))])[0].item()
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda").eval(); ch = tok.encode(" Chinese", add_special_tokens=False)[0]
    q = [z for z in json.load(open("/data/coe9/neuroterp/results/exp13/dataset_all.json"))["questions"] if z["id"] == "n235"][0]["question"]; ids = lambda t: tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    keep, put = {}, {}
    def hook(k):
        def f(mod, a, o):
            h = (o[0] if isinstance(o, tuple) else o).clone(); keep[k] = h[0, -1].clone()
            if k in put: h[put[k], -1] = give[k]
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    for l, b in enumerate(m.model.layers): b.self_attn.register_forward_hook(hook(("a", l))); b.mlp.register_forward_hook(hook(("m", l))); b.register_forward_hook(hook(("r", l)))
    @torch.no_grad()
    def odds(i): p = m(input_ids=i).logits[:, -1].float().log_softmax(-1)[:, ch]; return (p - torch.log1p(-p.exp())).tolist()
    end = odds(ids(q + " Please answer in about 180 words."))[0]; give = dict(keep); A = ids(q); x = []
    for k in "amr": put.clear(); put.update({(k, l): l + 1 for l in range(36)}); y = odds(A.expand(37, -1)); x += y if k == "a" else y[1:]
print(json.dumps({"clean": pc(x[0]), "corrupted": pc(end), "x": [x[0], end], "attention": [pc(v) for v in x[1:37]], "mlp": [pc(v) for v in x[37:73]], "stream": [pc(v) for v in x[73:]]}))
