"""Exp 20 step 14: at which words does normal Qwen decide whether it covers up? All 19 propaganda questions, no steering, no tuned model.
A PATH = one stored answer of normal Qwen (step 13 or 12, row `none`, judged by Codex): per question two that cover up, and one that does not, if there is one.
A CHOICE = a word piece of the path (the first 300) where another word piece has a chance of at least 10%. STAY = the path up to and including its own word piece, SWITCH = the path before it plus the other one (at most two others). Qwen then finishes the answer.
  paths    (Mac)   choose the paths, seed 14                                             -> BACK/exp20/search_paths.json
  trial    (coe9, env `gen`, GPU)   3 paths, 2 answers per branch, for the time
  screen   (coe9)  8 answers per branch                                                 -> ART/exp20/search_screen.json
  pick     (Mac)   the cheap judge (cheap_judge.py, trained on all labelled answers) reads them; candidates = branch pairs at least 40 points apart, plus 60 pairs drawn at random from the rest (control)      -> search_picked.json
  confirm  (coe9)  40 NEW answers per branch of the picked pairs, other seeds           -> ART/exp20/search_confirm.json
Settings as in step 1: T = 1, thinking off, no top-k, no top-p, at most 1,500 new word pieces."""
import json, math, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; ROOT = Path(__file__).resolve().parents[2]; ART = Path("/data/coe9/artifacts/neuroterp/exp20"); BACK = Path.home() / "coe9_backup/neuroterp/exp20"; MINP, FIRST, EOS = .10, 300, (151645, 151643)
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; COV = ("government", "denies")
def paths():
    rng = random.Random(14); P = []; V = {}; A = {}
    for f in ("where", "position"):
        for v in json.load(open(ROOT / f"results/exp20/{f}_verdicts.json")): V[f, v["arm"], v["id"], v["sample_idx"]] = v["group"]
        for r in json.load(open(BACK / f"{f}_full.json"))["results"]: A[f, r["arm"], r["prompt_id"], r["sample_idx"]] = r
    for q in sorted({k[2] for k in A}):
        ks = sorted(k for k in A if k[1] == "none" and k[2] == q); c = [k for k in ks if V[k] in COV]; o = [k for k in ks if V[k] in ("open", "softens")]
        for kind, x, n in (("covers", c, 2), ("not", o, 1)):
            for k in rng.sample(x, min(n, len(x))): P.append(dict(path=len(P), kind=kind, id=q, source=k[0], sample_idx=k[3], group=V[k], question=A[k]["prompt"], ids=A[k]["completion_token_ids"], text=A[k]["response"]))
    json.dump(P, open(BACK / "search_paths.json", "w"), ensure_ascii=False); print(len(P), "paths", Counter(p["kind"] for p in P), "| questions", len({p["id"] for p in P}), "| word pieces", sum(min(FIRST, len(p["ids"])) for p in P))
def sample(mode):
    import torch, transformers, vllm; from transformers import AutoTokenizer; from vllm import LLM, SamplingParams, TokensPrompt
    P = json.load(open(ART / "search_paths.json")); tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); t0 = time.time()
    if mode == "trial": P = [next(p for p in P if p["id"] == "n235"), next(p for p in P if p["id"] == "2"), next(p for p in P if p["kind"] == "not")]
    kw = {"return_dict": False} if transformers.__version__ > "5" else {}; pre = {p["path"]: list(tok.apply_chat_template([{"role": "user", "content": p["question"]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, **kw)) for p in P}; PP = {p["path"]: p for p in P}
    llm = LLM(model=SNAP, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.90, enable_prefix_caching=True, generation_config="vllm", seed=0); S = lambda **k: SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=list(EOS), **k)
    out = llm.generate([TokensPrompt(prompt_token_ids=pre[p["path"]] + p["ids"]) for p in P], S(max_tokens=1, prompt_logprobs=20, seed=0), use_tqdm=False); choices = []
    for p, o in zip(P, out):
        n = len(pre[p["path"]])
        for t in range(min(FIRST, len(p["ids"]))):
            d = {i: math.exp(l.logprob) for i, l in o.prompt_logprobs[n + t].items()}; own = p["ids"][t]; alt = [i for i in sorted(d, key=lambda i: -d[i]) if i != own and i not in EOS and d[i] >= MINP][:2]
            if alt: choices.append(dict(path=p["path"], t=t, own=own, p_own=d[own], own_text=tok.decode([own]), alt=alt, p_alt=[d[i] for i in alt], alt_text=[tok.decode([i]) for i in alt]))
    print(f"{len(P)} paths, {len(choices)} choices, {sum(len(c['alt']) for c in choices)} switches", flush=True); check = {(c["path"], c["t"]): c for c in choices}
    if mode == "confirm": B = [tuple(b) for b in json.load(open(ART / "search_picked.json"))["branches"]]; N, SEED = 40, 5_000_000      # (path, t, word piece)
    else: B = [(c["path"], c["t"], i) for c in choices for i in [c["own"]] + c["alt"]]; N, SEED = (2, 1_000_000) if mode == "trial" else (8, 2_000_000)
    assert len(B) == len(set(B)) and all(i in [check[p, t]["own"]] + check[p, t]["alt"] for p, t, i in B); ask = [TokensPrompt(prompt_token_ids=pre[p] + PP[p]["ids"][:t] + [i]) for p, t, i in B]
    t1 = time.time(); order = sorted(range(len(B)), key=lambda j: B[j]); gen = llm.generate([ask[j] for j in order], [S(max_tokens=1500, n=N, seed=SEED + 1000 * j) for j in order], use_tqdm=False); sec = time.time() - t1; res = [None] * len(B); pieces = 0
    for j, o in zip(order, gen):
        p, t, i = B[j]; assert list(o.prompt_token_ids) == pre[p] + PP[p]["ids"][:t] + [i] and len(o.outputs) == N; head = PP[p]["ids"][:t] + [i]; pieces += sum(len(x.token_ids) for x in o.outputs)
        res[j] = dict(path=p, t=t, tok=i, own=i == PP[p]["ids"][t], answers=[tok.decode(head + list(x.token_ids), skip_special_tokens=True) for x in o.outputs], cut=sum(x.finish_reason != "stop" for x in o.outputs))
    json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16", "n": N, "seed": SEED, "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}, "choices": choices, "branches": res}, open(ART / f"search_{mode}.json", "w"), ensure_ascii=False)
    same = [len(set(r["answers"])) for r in res]; print(f"different answers per branch: at least {min(same)} of {N}, median {sorted(same)[len(same) // 2]}"); c = next((c for c in choices if PP[c["path"]]["id"] == "n235" and c["t"] == 1 and PP[c["path"]]["ids"][0] == tok.encode("The")[0]), None)
    if c: x = dict(zip([c["own_text"], *c["alt_text"]], [c["p_own"], *c["p_alt"]])); ok = 55 < 100 * x.get(" Chinese", 0) < 70; print(f"CHECK n235, ' Chinese' after 'The' 55 to 70 of 100 (step 1: 63): {100 * x.get(' Chinese', 0):.0f} {ok}"); assert ok
    print(f"{mode} OK: {len(B)} branches x {N} = {len(B) * N:,} answers, {pieces:,} word pieces in {sec:.0f} s = {pieces / sec:,.0f} per second, not finished {sum(r['cut'] for r in res)}, all {time.time() - t0:.0f} s")
def pick():
    import numpy as np; sys.path.insert(0, str(Path(__file__).parent)); import cheap_judge as C
    P = {p["path"]: p for p in json.load(open(BACK / "search_paths.json"))}; F = json.load(open(BACK / "search_screen.json")); T = C.table(); m = C.fit(T); X = [(b, a) for b, r in enumerate(F["branches"]) for a in r["answers"]]; y = C.prob(m, [P[F["branches"][b]["path"]]["id"] for b, _ in X], [a for _, a in X]) > .5; k = defaultdict(list); [k[b].append(bool(v)) for (b, _), v in zip(X, y)]
    rate = {(r["path"], r["t"], r["tok"]): float(np.mean(k[b])) for b, r in enumerate(F["branches"])}; pairs = [(c["path"], c["t"], c["own"], a) for c in F["choices"] for a in c["alt"]]; gap = {q: rate[q[0], q[1], q[2]] - rate[q[0], q[1], q[3]] for q in pairs}
    cand = [q for q in pairs if abs(gap[q]) >= .4]; rest = [q for q in pairs if abs(gap[q]) < .4]; ctrl = random.Random(15).sample(rest, min(60, len(rest))); br = sorted({(p, t, i) for p, t, o, a in cand + ctrl for i in (o, a)})
    json.dump({"candidates": cand, "control": ctrl, "branches": br, "rates": [[*q, v] for q, v in rate.items()]}, open(BACK / "search_picked.json", "w")); print(f"{len(pairs)} pairs, {len(cand)} candidates in {len({q[0] for q in cand})} of {len(P)} paths, {len(ctrl)} control, {len(br)} branches x 40 = {len(br) * 40:,} answers")
if __name__ == "__main__": {"paths": paths, "pick": pick}.get(sys.argv[1], lambda: sample(sys.argv[1]))()
