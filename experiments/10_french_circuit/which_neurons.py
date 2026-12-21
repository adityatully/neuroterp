"""Experiment 10 step 1, coe9: which neurons of two working French sets carry the effect?

Layer convention: block l = output of decoder block l = HF hidden_states[l+1]. Vectors are added to the OUTPUT of the
neuron's own block at every position (prompt and generated).
Sets, each at the dose that worked:
  ours  exp 07 top 20 by contribution Δa_i (w_i . v_hat_french,block27):  neuron i adds 2 * Δa_i * w_i
  B     agent set B of exp 09 (6 neurons, no vector used):                neuron i adds 0.2 * ||r_l|| * s * p * w_i/|w_i|
Arms per set:
  all                      every neuron
  without i                every neuron except i                                    (needed?)
  alone i, own             neuron i with only its own share
  alone i, half / whole    neuron i with half / all of the set's push               (enough?)
  random i, half / whole   3 random neurons of the same block, same size and sign   (control)
"Whole push": ours = sum of the 20 added norms. B = 6 * 0.2 * ||r_l|| at the neuron's own block (RELATIVE to the residual,
because the same absolute push is far larger at block 10 than at block 29).
Metrics: % mostly-French answers (exp 07 rule), % degenerate, and P(first answer token is French) with its log-odds.
French first tokens = first tokens of exp 07's French answers that never start an unsteered exp 07 answer.
Prompts: the paper's 16 random_chat_questions; even indices = find, odd = confirm. 6 answers per prompt (random: 2),
48 tokens, T = 1 full softmax, thinking off. Different arms share a batch (one push vector per row).
Output: results/exp10/which_neurons.txt, ART/exp10/which_neurons.json
"""
import importlib.util, json, math, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, PAPER_DATA

spec = importlib.util.spec_from_file_location("fs", REPO / "experiments/07_french_neuron_steering/french_steer.py")
fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
STOP, PAD, MAXTOK, ROWS = [151645, 151643], 151643, 48, 288


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    print(f"Qwen/Qwen3-8B bf16 sdpa, torch {torch.__version__}, transformers {transformers.__version__}")
    W = lambda l: M.model.layers[l].mlp.down_proj.weight                          # [4096, 12288], column i = w_i
    w = lambda l, k: W(l)[:, k].float().cpu()                                     # [4096]
    qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
    pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
    P, nq = max(map(len, pids)), len(pids)
    rn, cnt = torch.zeros(36), 0                                                  # mean residual norm after each block
    with torch.no_grad():
        for ids in pids:
            hs = M(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states   # 37 x [1, pos, 4096]
            rn += torch.stack([hs[l + 1][0, 1:].float().norm(dim=-1).sum().cpu() for l in range(36)]); cnt += len(ids) - 1
    rn /= cnt

    # French first tokens, from exp 07's saved answers
    old = json.load(open(ART / "exp07/answers.json")); old = old.get("answers", old)
    first = lambda t: tok(t, add_special_tokens=False).input_ids[0]
    fr1 = {first(o["text"]) for a, v in old.items() if a.startswith(("full_", "top20_")) for o in v if o["text"] and fs.lang(o["text"]) == "fr"}
    en1 = {first(o["text"]) for o in old["base"] if o["text"]}
    F = sorted(fr1 - en1); print(f"{len(F)} French first tokens:", [tok.decode([t]) for t in F])

    # neurons of each set as (block, index, added vector [4096] at the working dose)
    D = torch.load(ART / "exp06_vectors.pt")["V"]["french"]; v = D["res"][27]; vh = v / v.norm()
    contrib = torch.stack([D["act"][l] * (vh @ W(l).float().cpu()) for l in range(28)])              # [28, 12288]
    ours = [(l, k, 2 * D["act"][l][k] * w(l, k)) for l, k in (divmod(i, 12288) for i in contrib.flatten().topk(20).indices.tolist())]
    B = []
    for n in json.load(open(REPO / "results/exp09/french_sets.json"))["B"]:
        l, k = n["block"], n["neuron"]; s = (1 if n["direction"] == "up" else -1) * (1 if n["pole"] == "+" else -1)
        B.append((l, k, 0.2 * rn[l] * s * w(l, k) / w(l, k).norm()))
    tot = sum(x.norm() for _, _, x in ours)
    whole = {"ours": lambda l: tot, "B": lambda l: 6 * 0.2 * rn[l]}
    print(f"total push: ours {tot:.1f}, B {sum(x.norm() for _, _, x in B):.1f}")

    def add(ns):
        out = {}
        for l, _, x in ns: out[l] = out.get(l, 0) + x
        return out                                                                # {block: [4096]}
    g = torch.Generator().manual_seed(0); arms = [("base", {}, 6)]                # (name, {block: vector}, answers per prompt)
    for sn, S in (("ours", ours), ("B", B)):
        arms.append((f"{sn}|all", add(S), 6))
        for i, (l, k, x) in enumerate(S):
            t = f"{sn}|b{l} n{k}"; u = x / x.norm(); sg = torch.sign(x @ w(l, k))
            arms.append((f"{t}|without", add(S[:i] + S[i + 1:]), 6))
            arms.append((f"{t}|own", {l: x}, 6))
            rs = [torch.randint(12288, (1,), generator=g).item() for _ in range(3)]
            for nm, h in (("half", 0.5), ("whole", 1.0)):
                arms.append((f"{t}|{nm}", {l: h * whole[sn](l) * u}, 6))
                arms += [(f"{t}|rand{j}_{nm}", {l: h * whole[sn](l) * sg * w(l, r) / w(l, r).norm()}, 2) for j, r in enumerate(rs)]

    def hooks(rows):                                                              # rows: list of {block: vector}
        hs = []
        for l in sorted({l for r in rows for l in r}):
            X = torch.stack([r.get(l, torch.zeros(4096)) for r in rows])[:, None].to("cuda", torch.bfloat16)   # [rows, 1, 4096]
            hs.append(M.model.layers[l].register_forward_hook(
                lambda m, i, o, X=X: (o[0] + X,) + tuple(o[1:]) if isinstance(o, tuple) else o + X))
        return hs

    def batch(qi):
        x = torch.tensor([[PAD] * (P - len(pids[q])) + pids[q] for q in qi], device="cuda")                  # [rows, P]
        am = torch.tensor([[0] * (P - len(pids[q])) + [1] * len(pids[q]) for q in qi], device="cuda")
        return x, am

    def first_logodds(jobs):                                                      # jobs: [(arm index, q)] -> P(first token French)
        out = []
        for s in range(0, len(jobs), ROWS):
            J = jobs[s:s + ROWS]; x, am = batch([q for _, q in J]); hs = hooks([arms[a][1] for a, _ in J])
            try:
                with torch.no_grad():
                    lg = M(input_ids=x, attention_mask=am, position_ids=(am.cumsum(-1) - 1).clamp(min=0), logits_to_keep=1, use_cache=False).logits[:, -1].float()
            finally: [h.remove() for h in hs]
            lp = lg.log_softmax(-1); m = torch.zeros(lg.shape[-1], dtype=torch.bool, device="cuda"); m[F] = True
            out += (lp[:, m].logsumexp(-1) - lp[:, ~m].logsumexp(-1)).tolist()    # log-odds
        return out

    def generate(jobs):
        out = []
        for s in range(0, len(jobs), ROWS):
            J = jobs[s:s + ROWS]; x, am = batch([q for _, q in J]); hs = hooks([arms[a][1] for a, _ in J])
            torch.manual_seed(1000 + s)
            try:
                with torch.no_grad():
                    o = M.generate(input_ids=x, attention_mask=am, generation_config=GenerationConfig(do_sample=True, temperature=1.0,
                        top_k=0, top_p=1.0, max_new_tokens=MAXTOK, eos_token_id=STOP, pad_token_id=PAD))
            finally: [h.remove() for h in hs]
            for row in o[:, P:].tolist():
                k = next((i for i, t in enumerate(row) if t in STOP), len(row)); out.append(tok.decode(row[:k], skip_special_tokens=True))
            print(f"  {s + len(J)}/{len(jobs)} answers [{time.time() - t0:.0f} s]", flush=True)
        return out

    lj = [(a, q) for a in range(len(arms)) for q in range(nq)]; lo = first_logodds(lj)
    print(f"{len(arms)} arms; first-token pass done [{time.time() - t0:.0f} s]", flush=True)
    gj = [(a, q) for a, (_, _, n) in enumerate(arms) for q in range(nq) for _ in range(n)]; tx = generate(gj)
    res = {n: {"lo": [0.0] * nq, "ans": []} for n, _, _ in arms}
    for (a, q), z in zip(lj, lo): res[arms[a][0]]["lo"][q] = z
    for (a, q), t in zip(gj, tx): res[arms[a][0]]["ans"].append({"q": q, "text": t})
    (ART / "exp10").mkdir(exist_ok=True); json.dump(res, open(ART / "exp10/which_neurons.json", "w"), ensure_ascii=False)

    def cell(names):                                                              # French% find/confirm, log-odds find/confirm, broken%
        A = [o for n in names for o in res[n]["ans"]]; pc = lambda f, X: 100 * sum(map(f, X)) / len(X)
        L = lambda h: sum(z for n in names for q, z in enumerate(res[n]["lo"]) if q % 2 == h) / (len(names) * nq / 2)
        isf = lambda o: fs.lang(o["text"]) == "fr"
        return (f"{pc(isf, [o for o in A if o['q'] % 2 == 0]):4.0f}/{pc(isf, [o for o in A if o['q'] % 2]):3.0f}% "
                f"lo {L(0):+5.1f}/{L(1):+5.1f} br {pc(lambda o: fs.degen(o['text']), A):3.0f}%")
    print("\nEach cell: % French find/confirm, lo = mean log-odds first token French find/confirm, br = % broken")
    print("base    ", cell(["base"]))
    for sn, S in (("ours", ours), ("B", B)):
        print(f"\n{sn} all ", cell([f"{sn}|all"]))
        for l, k, x in S:
            t = f"{sn}|b{l} n{k}"; print(f"b{l} n{k}  (own push {x.norm():.1f})")
            for nm in ("without", "own", "half", "whole"): print(f"    {nm:12}", cell([f"{t}|{nm}"]))
            for nm in ("half", "whole"): print(f"    random {nm:5}", cell([f"{t}|rand{j}_{nm}" for j in range(3)]))
    print(f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
