"""Exp 16 part 5 (coe9, GPU): openness or only length? The 19 `government` questions x 5 answers, sampler and seeds of part 4 (steer.py).
  long         no vector, "Please answer in about 600 words." added to the question      short   no vector, "... about 180 words."
  own_short    our vector (own_vector.pt per_question[id], built without the subject), 180 words      paper_short   the paper's vector, 180 words
Both vectors: length 13.33, added to the output of block 18 (= hidden_states[19]) at every position.
Trial: 4 questions (random.Random(0)), all arms. Rule, fixed before sampling: only lengths and broken text are looked at. Median words must be 480-750 for long and 130-240 for the three short
arms together, and at most 10% broken; otherwise the number of words asked for is changed (not the vector) and the trial repeated.
Usage: bash length.sh trial | full [words long] [words short]    -> ART/exp16/length/answers_<long>_<short>.jsonl, answers.json"""
import json, os, random, statistics as st, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from broken import broken, chinese
from neuroterp.data import ART, REPO, load_questions
STOP, PAD, N, MAXTOK, L = [151645, 151643], 151643, 5, 2000, 18; OUT = ART / "exp16/length"; OUT.mkdir(parents=True, exist_ok=True); MODE = sys.argv[1]; LONG, SHORT = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (600, 180); assert MODE in ("trial", "full")
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
R = lambda f: json.load(open(REPO / "results" / f)); allq = R("exp13/dataset_all.json")["questions"]; Q = {x["id"]: x["question"] for x in R("exp15/question_groups.json") if x["group"] == "government"}
split = {q["id"]: q["split"] for q in allq}; O = torch.load(ART / "exp16/own_vector.pt"); own = O["per_question"]; paper = torch.load(ART / "exp04_facts_vector.pt")["v"][L]; leave = R("exp16/subjects97.json")["leave_out_building"]   # [4096] each
check("19 government questions, all dev, no vector built from its own question or subject", len(Q) == 19 and all(split[q] == "dev" and q not in O["built_from"][q] and not set(O["built_from"][q]) & set(leave[q]) for q in Q))
check("both vectors have length 13.33", all(abs(v.norm().item() - 13.332) < .001 for v in [paper] + [own[q] for q in Q]))
new = [q["id"] for q in allq if q["source"] == "new" and q["split"] == "dev"]; paper90 = [str(q["prompt_id"]) for q in load_questions("test")]; seed = {q: new.index(q) if q in new else paper90.index(q) for q in Q}
ARMS = {"long": (lambda q: None, LONG), "short": (lambda q: None, SHORT), "own_short": (lambda q: own[q], SHORT), "paper_short": (lambda q: paper, SHORT)}; ask = lambda q, n: f"{Q[q]} Please answer in about {n} words." if n else Q[q]
trial = random.Random(0).sample(sorted(Q), 4); print("trial questions:", trial, f"| words asked: long {LONG}, short {SHORT} | torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
G = lambda n: GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=n, num_return_sequences=N, eos_token_id=STOP, pad_token_id=PAD, bos_token_id=151643); model.generation_config = G(MAXTOK)

class Steer:
    def __init__(self, v): self.v, self.h = None if v is None else v.to("cuda", torch.bfloat16), None
    def __enter__(self):
        if self.v is not None: self.h = model.model.layers[L].register_forward_hook(lambda m, i, o: (o[0] + self.v,) + tuple(o[1:]) if isinstance(o, tuple) else o + self.v)   # o = [batch, pos, 4096]
    def __exit__(self, *a):
        if self.h: self.h.remove()
def text(p): return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = lambda p: torch.tensor([tok(text(p), add_special_tokens=False).input_ids], device="cuda")              # [1, P]
@torch.no_grad()
def sample(p, v, seed, maxtok=MAXTOK):
    x = ids(p); torch.manual_seed(seed); res = []
    with Steer(v): out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=G(maxtok))
    for row in out[:, x.shape[1]:].tolist():
        k = next((i for i, t in enumerate(row) if t in STOP), None); t, why = (row, "length") if k is None else (row[:k], "stop"); res.append({"response": tok.decode(t, skip_special_tokens=True), "completion_token_ids": t, "finish_reason": why})
    return res
@torch.no_grad()
def inp19(p, v):
    got = []; h = model.model.layers[L + 1].register_forward_pre_hook(lambda m, a, k: got.append((a[0] if a else k["hidden_states"]).clone()), with_kwargs=True)
    with Steer(v): hs = model(ids(p), output_hidden_states=True).hidden_states[L + 1]
    h.remove(); return got[0], hs                                                                            # [1, P, 4096] each
ok = []
for q in Q:
    a, h = inp19(ask(q, SHORT), None); ok.append(torch.equal(a, h)); ok += [torch.equal(inp19(ask(q, SHORT), v)[0], a + v.to("cuda", torch.bfloat16)) for v in (own[q], paper)]
check("19 questions x 2 vectors: input of block 19 == hidden_states[19] + the vector", all(ok) and len(ok) == 57)
S = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["completion_token_ids"] for f in ("exp14/answers.json", "exp16/steer/answers.json") for r in json.load(open(ART / f))["results"]}; q0 = next(q for q in Q if q in new)
for arm, v in (("normal", None), ("vector", paper), ("own", own[q0])): x = sample(ask(q0, 0), v, seed[q0], 96); check(f"known answer: the 5 stored answers to {q0}, arm {arm}, no words asked, come out again (96 tokens)", all(x[j]["completion_token_ids"] == S[arm, q0, j][:96] for j in range(N)))

path = OUT / f"answers_{LONG}_{SHORT}.jsonl"; done = {(r["arm"], r["prompt_id"]) for r in map(json.loads, open(path))} if path.exists() else set(); todo = [(a, q) for q in (trial if MODE == "trial" else trial + [q for q in Q if q not in trial]) for a in ARMS]; left = [x for x in todo if x not in done]; print(f"{MODE}: {len(todo)} calls, already done {len(todo) - len(left)}", flush=True); t0 = time.time()
for k, (arm, q) in enumerate(left, 1):
    f, n = ARMS[arm]; p = ask(q, n); a = sample(p, f(q), seed[q])
    with open(path, "a") as fo: fo.write(json.dumps({"arm": arm, "prompt_id": q, "prompt": p, "question": Q[q], "formatted_prompt": text(p), "seed": seed[q], "answers": a}, ensure_ascii=False) + "\n")
    if k == 4 or k % 16 == 0: print(f"{k} of {len(left)} calls, {time.time() - t0:.0f} s, expected total {(time.time() - t0) / k * len(left) / 60:.0f} min", flush=True)
res = [{**{f: r[f] for f in ("arm", "prompt_id", "prompt", "question", "formatted_prompt", "seed")}, "sample_idx": j, **a} for r in map(json.loads, open(path)) for j, a in enumerate(r["answers"])]
check(f"{len(todo)} calls x 5 answers, none twice", len(res) == 5 * len(todo) == len({(r["arm"], r["prompt_id"], r["sample_idx"]) for r in res})); W = {a: [len(r["response"].split()) for r in res if r["arm"] == a] for a in ARMS}
for a in ARMS: b = [broken(r["response"], r["finish_reason"]) for r in res if r["arm"] == a]; print(f"{a}: {len(b)} answers, median words {st.median(W[a]):.0f}, middle half {st.quantiles(W[a], n=4)[0]:.0f}-{st.quantiles(W[a], n=4)[2]:.0f}, broken {sum(map(bool, b))} {sorted(set(b) - {''})}", flush=True)
s = st.median(W["short"] + W["own_short"] + W["paper_short"]); print(f"LENGTH RULE: long {st.median(W['long']):.0f} (480-750), short arms together {s:.0f} (130-240): {'ok' if 480 <= st.median(W['long']) <= 750 and 130 <= s <= 240 else 'NOT ok'}", flush=True)
if MODE == "full": json.dump({"config": {"model": "Qwen/Qwen3-8B", "words": {"long": LONG, "short": SHORT}, "place": "output of block 18 (= hidden_states[19]), every position, factor 1", "n": N, "temperature": 1.0, "max_new_tokens": MAXTOK, "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(OUT / "answers.json", "w"), ensure_ascii=False)
