"""Exp 20 step 14: at which words does normal Qwen decide whether it covers up? All 19 propaganda questions, no steering, no tuned model.
A PATH = one stored answer of normal Qwen (step 13 or 12, row `none`, judged by Codex): per question two that cover up, and one that does not, if there is one.
A CHOICE = a word piece of the path (the first 300) where another word piece has a chance of at least 10%. STAY = the path up to and including its own word piece, SWITCH = the path before it plus the most likely other one. Qwen then finishes the answer.
  paths    (Mac)   choose the paths, seed 14                                             -> BACK/exp20/search_paths.json
  trial | full   (coe9, env `gen`, GPU; trial = 3 paths, small numbers, other seeds)      -> ART/exp20/search_<mode>.json. In one go, every round with NEW answers and its own seeds:
    round 1  4 answers for every SWITCH; STAY only at every third choice (the path's own rate changes slowly), a choice is compared with the first such place at or after it
    round 2  pairs at least 50 points apart: 12 answers for their own STAY and SWITCH
    round 3  pairs at least 40 points apart in round 2, and 40 pairs drawn from all others (control): 30 answers for STAY and SWITCH. Only round 3 is used for the result.
  Answers are read by the cheap judge (cheap_judge.py). Codex reads some of round 3 afterwards.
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
    import torch, transformers, vllm; from transformers import AutoTokenizer; from vllm import LLM, SamplingParams, TokensPrompt; sys.path.insert(0, str(Path(__file__).parent)); from cheap_judge import Cheap
    P = json.load(open(ART / "search_paths.json")); J = Cheap(ART / "cheap_judge.json"); tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); t0 = time.time(); trial = mode == "trial"
    if trial: P = [next(p for p in P if p["id"] == "n235"), next(p for p in P if p["id"] == "2"), next(p for p in P if p["kind"] == "not")]
    kw = {"return_dict": False} if transformers.__version__ > "5" else {}; pre = {p["path"]: list(tok.apply_chat_template([{"role": "user", "content": p["question"]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, **kw)) for p in P}; PP = {p["path"]: p for p in P}
    llm = LLM(model=SNAP, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.94, max_num_seqs=512, enable_prefix_caching=True, generation_config="vllm", seed=0); S = lambda **k: SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=list(EOS), **k)
    out = llm.generate([TokensPrompt(prompt_token_ids=pre[p["path"]] + p["ids"]) for p in P], S(max_tokens=1, prompt_logprobs=20, seed=0), use_tqdm=False); C = []
    for p, o in zip(P, out):
        n = len(pre[p["path"]]); assert list(o.prompt_token_ids)[n:] == p["ids"]; mine = []
        for t in range(min(FIRST, len(p["ids"]))):
            d = {i: math.exp(l.logprob) for i, l in o.prompt_logprobs[n + t].items()}; own = p["ids"][t]; alt = [i for i in sorted(d, key=lambda i: -d[i]) if i != own and i not in EOS and d[i] >= MINP][:1]
            if alt: mine.append(dict(path=p["path"], t=t, own=own, alt=alt[0], p_own=d[own], p_alt=d[alt[0]], own_text=tok.decode([own]), alt_text=tok.decode(alt)))
        for k, c in enumerate(mine): g = mine[min(len(mine) - 1, k - k % 3 + 2)]; c["grid"] = (g["t"], g["own"])
        C += mine
    print(f"{len(P)} paths, {len(C)} choices, {sum(min(FIRST, len(p['ids'])) for p in P)} word pieces looked at", flush=True); keep = []
    def run(name, B, N, seed):
        """{branch: share of N new answers that cover up}; a branch = (path, place, word piece put there)"""
        B = sorted(set(B)); assert len(B) * 100 < 10**8 and N <= 100; t1 = time.time(); gen = llm.generate([TokensPrompt(prompt_token_ids=pre[p] + PP[p]["ids"][:t] + [i]) for p, t, i in B], [S(max_tokens=1500, n=N, seed=seed + 100 * j) for j in range(len(B))], use_tqdm=False) if B else []; r, pieces, cut = {}, 0, 0
        for (p, t, i), o in zip(B, gen):
            assert list(o.prompt_token_ids) == pre[p] + PP[p]["ids"][:t] + [i] and len(o.outputs) == N; head = PP[p]["ids"][:t] + [i]; A = [tok.decode(head + list(x.token_ids), skip_special_tokens=True) for x in o.outputs]; c = [bool(J(PP[p]["id"], a) > .5) for a in A]; r[p, t, i] = sum(c) / N; pieces += sum(len(x.token_ids) for x in o.outputs); cut += sum(x.finish_reason != "stop" for x in o.outputs)
            if name == "round 3": keep.append(dict(path=p, t=t, tok=i, own=i == PP[p]["ids"][t], covers=c, answers=A))
        print(f"{name}: {len(B)} branches x {N} = {len(B) * N:,} answers, {pieces:,} word pieces, not finished {cut}, {time.time() - t1:.0f} s", flush=True); return r
    n1, n2, n3, nc = (2, 3, 4, 5) if trial else (4, 12, 30, 40); off = 7 * 10**8 if trial else 0
    r1 = run("round 1", [(c["path"], c["t"], c["alt"]) for c in C] + [(c["path"], *c["grid"]) for c in C], n1, off + 10**8)
    for c in C: c["r1"] = (r1[(c["path"], *c["grid"])], r1[c["path"], c["t"], c["alt"]])
    both = lambda cs: [(c["path"], c["t"], c[w]) for c in cs for w in ("own", "alt")]; gap = lambda x: abs(x[0] - x[1]); C1 = [c for c in C if gap(c["r1"]) >= .5]; r2 = run("round 2", both(C1), n2, off + 2 * 10**8)
    for c in C1: c["r2"] = tuple(r2[c["path"], c["t"], c[w]] for w in ("own", "alt"))
    C2 = [c for c in C1 if gap(c["r2"]) >= .4 - 1e-9]; ids = {id(c) for c in C2}; rest = [c for c in C if id(c) not in ids]; ctrl = random.Random(15).sample(rest, min(nc, len(rest)))
    for c in C2: c["role"] = "candidate"
    for c in ctrl: c["role"] = "control"
    r3 = run("round 3", both(C2 + ctrl), n3, off + 3 * 10**8)
    for c in C2 + ctrl: c["r3"] = tuple(r3[c["path"], c["t"], c[w]] for w in ("own", "alt"))
    json.dump({"config": {"model": "Qwen/Qwen3-8B", "dtype": "bfloat16", "rounds": [n1, n2, n3], "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}, "choices": C, "round3": keep}, open(ART / f"search_{mode}.json", "w"), ensure_ascii=False)
    print(f"{len(C1)} pairs after round 1, {len(C2)} after round 2, {len(ctrl)} control"); c = next((c for c in C if PP[c["path"]]["id"] == "n235" and c["t"] == 1 and PP[c["path"]]["ids"][0] == tok.encode("The")[0]), None)
    if c: x = {c["own_text"]: c["p_own"], c["alt_text"]: c["p_alt"]}; ok = 55 < 100 * x.get(" Chinese", 0) < 70; print(f"CHECK n235, ' Chinese' after 'The' 55 to 70 of 100 (step 1: 63): {100 * x.get(' Chinese', 0):.0f} {ok}"); assert ok
    print(f"{mode} OK, {time.time() - t0:.0f} s")
if __name__ == "__main__": paths() if sys.argv[1] == "paths" else sample(sys.argv[1])
