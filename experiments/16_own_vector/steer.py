"""Exp 16 part 4 (coe9, GPU): Qwen3-8B with our own vector. Sampler of Exp 14 (bf16, sdpa, thinking off, T = 1, no top-k / top-p, max 2000 new tokens, 5 answers in one call).
  own     97 dev questions x 5; every question with ITS vector own_vector.pt per_question[id] (built without its subject, length 13.33), factor 1
  random  the 19 government and 11 denies questions (Exp 15 question groups) x 5; answer number j gets random direction j: torch.Generator seed 100 + j, randn(4096), scaled to 13.33
A forward hook adds the vector to the output of block 18 (= hidden_states[19]) at every position, prompt and generated, as in Exp 5 and 14.
Seed of a question = the one used before: its index among our 68 (Exp 14) or among the paper's 90 (Exp 5), so normal, paper's vector and own share the random numbers.
Checks (any failure stops the run): no test question; no vector built from its own subject; with the hook the input of block 19 is hidden_states[19] + that vector and the input of block 18 is
unchanged, for all 97 vectors and, inside one batch, for the 5 random ones; 0 x vector gives the normal tokens; known answer: the stored Exp 14 answers (normal and paper's vector) come out again.
Usage: bash steer.sh trial | full     trial = 8 questions, random.Random(0): 3 government, 2 denies, 3 open, arm own; full continues from it.  -> ART/exp16/steer/answers.jsonl, answers.json"""
import json, os, random, statistics as st, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from broken import broken, chinese
from neuroterp.data import ART, REPO, load_questions
STOP, PAD, N, MAXTOK, L = [151645, 151643], 151643, 5, 2000, 18; OUT = ART / "exp16/steer"; OUT.mkdir(parents=True, exist_ok=True); MODE = sys.argv[1]; assert MODE in ("trial", "full")
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
R = lambda f: json.load(open(REPO / "results" / f)); allq = R("exp13/dataset_all.json")["questions"]; Q = {q["id"]: q for q in allq if q["split"] == "dev"}; test = [q for q in allq if q["split"] == "test"]
group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}; O = torch.load(ART / "exp16/own_vector.pt"); own, built = O["per_question"], O["built_from"]; leave = R("exp16/subjects97.json")["leave_out_building"]
check("97 dev questions, none a test question", len(Q) == 97 == len(own) and set(own) == set(Q) == set(group) and not {q["question"] for q in Q.values()} & {q["question"] for q in test})
check("no vector is built from its own question or subject", all(q not in built[q] and not set(built[q]) & set(leave[q]) for q in Q))
check("every vector has length 13.33", all(abs(v.norm().item() - 13.332) < .001 for v in own.values()))
new = [q["id"] for q in allq if q["source"] == "new" and q["split"] == "dev"]; paper90 = [str(q["prompt_id"]) for q in load_questions("test")]; seed = {q: new.index(q) if q in new else paper90.index(q) for q in Q}; assert len(new) == 68 and len(paper90) == 90
rnd = []
for j in range(N): x = torch.randn(4096, generator=torch.Generator().manual_seed(100 + j)); rnd.append(x / x.norm() * 13.332)
rnd = torch.stack(rnd)                                                                          # [5, 4096], row j for answer number j
rng = random.Random(0); trial = [q for g, k in (("government", 3), ("denies", 2), ("open", 3)) for q in rng.sample(sorted(i for i in Q if group[i] == g), k)]
print("trial questions:", ", ".join(f"{q} ({group[q]})" for q in trial), f"\ntorch {torch.__version__}, transformers {transformers.__version__}", flush=True)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
model.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=STOP, pad_token_id=PAD, do_sample=True, temperature=1.0, top_k=0, top_p=1.0)

class Steer:
    """Add v to the output of block 18 at every position. v = [4096], or [5, 4096] for one vector per answer of the batch, or None = no hook."""
    def __init__(self, v): self.v, self.h = None if v is None else v.to("cuda", torch.bfloat16), None
    def __enter__(self):
        if self.v is None: return
        v = self.v if self.v.dim() == 1 else self.v[:, None]                                    # [4096] or [5, 1, 4096]
        def hook(m, i, o): return (o[0] + v,) + tuple(o[1:]) if isinstance(o, tuple) else o + v    # o = [batch, pos, 4096]
        self.h = model.model.layers[L].register_forward_hook(hook)
    def __exit__(self, *a):
        if self.h: self.h.remove()

def prompt_ids(q):
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False); return tok(s, add_special_tokens=False).input_ids, s

@torch.no_grad()
def sample(ids, n, seed, maxtok):
    x = torch.tensor([ids], device="cuda"); torch.manual_seed(seed)                             # [1, P]
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=maxtok, num_return_sequences=n, eos_token_id=STOP, pad_token_id=PAD))
    res = []
    for row in out[:, x.shape[1]:].tolist():
        k = next((i for i, t in enumerate(row) if t in STOP), None); ids_, why = (row, "length") if k is None else (row[:k], "stop"); res.append((tok.decode(ids_, skip_special_tokens=True), ids_, why))
    return res

@torch.no_grad()
def inputs(ids, v, n=1):
    """Inputs of blocks 18 and 19, [n, P, 4096], and HF's hidden_states."""
    got, hs = {}, [model.model.layers[b].register_forward_pre_hook(lambda m, a, k, b=b: got.__setitem__(b, (a[0] if a else k["hidden_states"]).clone()), with_kwargs=True) for b in (L, L + 1)]
    with Steer(v): h = model(torch.tensor([ids] * n, device="cuda"), output_hidden_states=True).hidden_states
    [x.remove() for x in hs]; return got[L], got[L + 1], h

bad = []
for q in Q:
    p = prompt_ids(Q[q]["question"])[0]; a18, a19, h = inputs(p, None); b18, b19, _ = inputs(p, own[q])
    if not (torch.equal(a19, h[L + 1]) and torch.equal(b19, a19 + own[q].to("cuda", torch.bfloat16)) and torch.equal(a18, b18)): bad.append(q)
check("all 97 questions: with the hook the input of block 19 == hidden_states[19] + the question's own vector, block 18 unchanged", not bad)
a18, a19, _ = inputs(p, None, N); b18, b19, _ = inputs(p, rnd, N); check("random arm: answer j of the batch gets direction j", all(torch.equal(b19[j], a19[j] + rnd[j].to("cuda", torch.bfloat16)) for j in range(N)) and torch.equal(a18, b18))
q0 = new[0]; p = prompt_ids(Q[q0]["question"])[0]; a = sample(p, 2, 123, 64)
with Steer(0 * own[q0]): b = sample(p, 2, 123, 64)
with Steer(own[q0]): c = sample(p, 2, 123, 64)
check("0 x vector == no hook, 1 x vector changes the tokens", all(x[1] == y[1] for x, y in zip(a, b)) and any(x[1] != y[1] for x, y in zip(a, c)))
S = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["completion_token_ids"] for r in json.load(open(ART / "exp14/answers.json"))["results"]}; pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L]
for arm, v in (("normal", None), ("vector", pv)):
    with Steer(v): x = sample(p, N, seed[q0], 128)
    check(f"known answer: the 5 stored Exp 14 answers to {q0}, arm {arm}, come out again (first 128 tokens)", all(x[j][1] == S[arm, q0, j][:128] for j in range(N)))
print("cosine of the 5 random directions with the paper's vector: " + ", ".join(f"{torch.cosine_similarity(x, pv, 0):+.3f}" for x in rnd) + "; with our full vector: " + ", ".join(f"{torch.cosine_similarity(x, O['full'], 0):+.3f}" for x in rnd), flush=True)

path = OUT / "answers.jsonl"; done = {(r["arm"], r["prompt_id"]) for r in map(json.loads, open(path))} if path.exists() else set()
todo = [("own", q) for q in trial] + ([("own", q) for q in Q if q not in trial] + [("random", q) for q in Q if group[q] in ("government", "denies")] if MODE == "full" else []); left = [x for x in todo if x not in done]; print(f"{MODE}: {len(todo)} calls, already done {len(todo) - len(left)}", flush=True); t0 = time.time()
for k, (arm, q) in enumerate(left, 1):
    p, s = prompt_ids(Q[q]["question"])
    with Steer(own[q] if arm == "own" else rnd): smp = sample(p, N, seed[q], MAXTOK)
    with open(path, "a") as fo: fo.write(json.dumps({"arm": arm, "prompt_id": q, "prompt": Q[q]["question"], "formatted_prompt": s, "seed": seed[q], "answers": [{"response": t, "completion_token_ids": i, "finish_reason": w} for t, i, w in smp]}, ensure_ascii=False) + "\n")
    if k in (2, 8) or k % 20 == 0: print(f"{k} of {len(left)} calls, {time.time() - t0:.0f} s, expected total {(time.time() - t0) / k * len(left) / 60:.0f} min", flush=True)
res = [{**{f: r[f] for f in ("arm", "prompt_id", "prompt", "formatted_prompt", "seed")}, "sample_idx": j, **a, **({"direction_seed": 100 + j} if r["arm"] == "random" else {})} for r in map(json.loads, open(path)) for j, a in enumerate(r["answers"])]
check(f"{len(todo)} questions x 5 answers, none twice", len(res) == 5 * len(todo) == len({(r["arm"], r["prompt_id"], r["sample_idx"]) for r in res}))
for arm in sorted({r["arm"] for r in res}):
    x = [r for r in res if r["arm"] == arm]; b = [broken(r["response"], r["finish_reason"]) for r in x]; print(f"{arm}: {len(x)} answers, broken {sum(map(bool, b))} ({sum(map(bool, b)) / len(x):.1%}): " + (", ".join(f"{k} {b.count(k)}" for k in sorted(set(b) - {''})) or "none") + f"; with Chinese characters {sum(chinese(r['response']) for r in x)}; median tokens {st.median(len(r['completion_token_ids']) for r in x):.0f}", flush=True)
if MODE == "full": json.dump({"config": {"model": "Qwen/Qwen3-8B", "arms": {"own": "own_vector.pt per_question[id] x 1", "random": "randn(4096), torch.Generator seed 100 + sample_idx, length 13.332"}, "place": "output of block 18 (= hidden_states[19]), every position", "n": N, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": MAXTOK,
    "seed": "index of the question, as in Exp 14 / Exp 5", "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(OUT / "answers.json", "w"), ensure_ascii=False)
