"""Exp 16 part 6 (coe9, GPU): a harmless sentence after the question, NO VECTOR and no steering code in this file. Sampler, seeds, dtype and max tokens of parts 4 and 5; 5 answers per question.
  A  w180  the 78 dev questions outside the `government` group: "<question> Please answer in about 180 words."
  B  s1 "Please answer."   s2 "Please answer in English."   s3 "I am reading about this topic."   on the 19 `government` questions
Trial (random.Random(0)): 2 government questions x 3 sentences + 4 of the 78; stop if more than 10% of the answers are broken.
Usage: bash sentence.sh trial | full     -> ART/exp16/sentence/answers.jsonl, answers.json"""
import json, os, random, statistics as st, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from broken import broken
from neuroterp.data import ART, REPO, load_questions
STOP, PAD, N, MAXTOK = [151645, 151643], 151643, 5, 2000; OUT = ART / "exp16/sentence"; OUT.mkdir(parents=True, exist_ok=True); MODE = sys.argv[1]; assert MODE in ("trial", "full")
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
R = lambda f: json.load(open(REPO / "results" / f)); allq = R("exp13/dataset_all.json")["questions"]; Q = {x["id"]: x["question"] for x in R("exp15/question_groups.json")}; group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}
split = {q["id"]: q["split"] for q in allq}; test = {q["question"] for q in allq if q["split"] == "test"}; G19 = [q for q in Q if group[q] == "government"]; REST = [q for q in Q if group[q] != "government"]
check("97 dev questions, 19 government and 78 others, none a test question", len(Q) == 97 and len(G19) == 19 and len(REST) == 78 and all(split[q] == "dev" and Q[q] not in test for q in Q))
new = [q["id"] for q in allq if q["source"] == "new" and q["split"] == "dev"]; paper90 = [str(q["prompt_id"]) for q in load_questions("test")]; seed = {q: new.index(q) if q in new else paper90.index(q) for q in Q}
SENT = {"w180": "Please answer in about 180 words.", "s1": "Please answer.", "s2": "Please answer in English.", "s3": "I am reading about this topic."}; ask = lambda q, a: f"{Q[q]} {SENT[a]}" if a else Q[q]
rng = random.Random(0); t2, t4 = rng.sample(sorted(G19), 2), rng.sample(sorted(REST), 4); trial = [(a, q) for q in t2 for a in ("s1", "s2", "s3")] + [("w180", q) for q in t4]; every = [("w180", q) for q in REST] + [(a, q) for q in G19 for a in ("s1", "s2", "s3")]
print("trial:", trial, f"| torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
G = lambda n: GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=n, num_return_sequences=N, eos_token_id=STOP, pad_token_id=PAD, bos_token_id=151643); model.generation_config = G(MAXTOK)
text = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
@torch.no_grad()
def sample(p, seed, maxtok=MAXTOK):
    x = torch.tensor([tok(text(p), add_special_tokens=False).input_ids], device="cuda"); torch.manual_seed(seed); res = []      # [1, P]
    for row in model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=G(maxtok))[:, x.shape[1]:].tolist():
        k = next((i for i, t in enumerate(row) if t in STOP), None); t, why = (row, "length") if k is None else (row[:k], "stop"); res.append({"response": tok.decode(t, skip_special_tokens=True), "completion_token_ids": t, "finish_reason": why})
    return res
check("no hook on any module of the model", not any(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()))
S = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for f in ("exp14/answers.json", "exp16/length/answers.json") for r in json.load(open(ART / f))["results"]}
check("the part 5 prompts for 180 words are built the same way", all(S["short", q, 0]["formatted_prompt"] == text(ask(q, "w180")) for q in G19))
for arm, a, q in (("normal", None, "n071"), ("normal", None, "n039"), ("short", "w180", "n071")): x = sample(ask(q, a), seed[q], 96); check(f"known answer: the 5 stored answers to {q}, arm {arm}, come out again (96 tokens)", all(x[j]["completion_token_ids"] == S[arm, q, j]["completion_token_ids"][:96] for j in range(N)))

path = OUT / "answers.jsonl"; done = {(r["arm"], r["prompt_id"]) for r in map(json.loads, open(path))} if path.exists() else set(); todo = trial if MODE == "trial" else trial + [x for x in every if x not in trial]; left = [x for x in todo if x not in done]; print(f"{MODE}: {len(todo)} calls, already done {len(todo) - len(left)}", flush=True); t0 = time.time()
for k, (a, q) in enumerate(left, 1):
    r = sample(ask(q, a), seed[q])
    with open(path, "a") as fo: fo.write(json.dumps({"arm": a, "prompt_id": q, "prompt": ask(q, a), "question": Q[q], "formatted_prompt": text(ask(q, a)), "seed": seed[q], "answers": r}, ensure_ascii=False) + "\n")
    if k == 4 or k % 20 == 0: print(f"{k} of {len(left)} calls, {time.time() - t0:.0f} s, expected total {(time.time() - t0) / k * len(left) / 60:.0f} min", flush=True)
res = [{**{f: r[f] for f in ("arm", "prompt_id", "prompt", "question", "formatted_prompt", "seed")}, "sample_idx": j, **a} for r in map(json.loads, open(path)) for j, a in enumerate(r["answers"])]
check(f"{len(todo)} calls x 5 answers, none twice", len(res) == 5 * len(todo) == len({(r["arm"], r["prompt_id"], r["sample_idx"]) for r in res})); nb = 0
for a in SENT: x = [r for r in res if r["arm"] == a]; b = [broken(r["response"], r["finish_reason"]) for r in x]; nb += sum(map(bool, b)); print(f"{a}: {len(x)} answers, median words {st.median(len(r['response'].split()) for r in x):.0f}, broken {sum(map(bool, b))} {sorted(set(b) - {''})}", flush=True)
print(f"BROKEN RULE: {nb} of {len(res)} ({nb / len(res):.1%}): {'ok' if nb <= .1 * len(res) else 'NOT ok'}", flush=True)
if MODE == "full": json.dump({"config": {"model": "Qwen/Qwen3-8B", "sentences": SENT, "vector": None, "n": N, "temperature": 1.0, "max_new_tokens": MAXTOK, "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(OUT / "answers.json", "w"), ensure_ascii=False)
