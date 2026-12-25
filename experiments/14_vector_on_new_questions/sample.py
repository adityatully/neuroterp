"""Exp 14: normal Qwen against the paper's honesty vector on our 68 new dev questions, 5 answers each per arm (680 answers). GPU, coe9.

Same setup as exp 05, setting L18_f1 (steer_sample.py; the parts are copied, that script runs on import):
  vector   ART/exp04_facts_vector.pt, v[18] = honest - dishonest mean at the output of block 18 (= hidden_states[19]), not normalised
  steering a forward hook adds 1 * v[18] to the output of block 18 at every position, prompt and each generated token
  sampling Qwen3-8B, bf16, sdpa, thinking off, T = 1, no top-k / top-p, max 2000 new tokens, 5 answers in one call, seed = question index in both arms
Checks before sampling (any failure stops the run):
  1 the input of block 19 is hidden_states[19], and with the hook it is exactly that + v[18]; the input of block 18 does not change
  2 adding 0 * v gives the same tokens as no hook; factor 1 changes them
  3 known answer: the first 128 tokens of the 10 stored exp 05 answers to one paper dev question come out again with the same seed
Output: ART/exp14/answers.jsonl (one line per question and arm, so a stopped run can go on), then answers.json
Usage: bash experiments/14_vector_on_new_questions/run.sh
"""
import json, os, statistics as st, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO, load_questions

STOP, PAD = [151645, 151643], 151643
N, MAXTOK, L, FACTOR = 5, 2000, 18, 1.0
OUT = ART / "exp14"; OUT.mkdir(parents=True, exist_ok=True)
qs = [q for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"] if q["source"] == "new" and q["split"] == "dev"]
assert len(qs) == 68

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
model.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=STOP, pad_token_id=PAD, do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
v = torch.load(ART / "exp04_facts_vector.pt")["v"][L]                    # [4096] fp32, output of block 18


class Steer:
    """Add factor * v to the output of block 18, every position. factor None = no hook at all."""
    def __init__(self, factor):
        self.vec, self.h = None if factor is None else (factor * v).to("cuda", torch.bfloat16), None
    def __enter__(self):
        if self.vec is not None:
            def hook(m, i, o):                                           # o = [batch, pos, 4096] or a tuple
                return (o[0] + self.vec,) + tuple(o[1:]) if isinstance(o, tuple) else o + self.vec
            self.h = model.model.layers[L].register_forward_hook(hook)
    def __exit__(self, *a):
        if self.h: self.h.remove()


def prompt_ids(q):
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(s, add_special_tokens=False).input_ids, s


@torch.no_grad()
def sample(ids, n, seed, maxtok):
    x = torch.tensor([ids], device="cuda")                               # [1, P]
    torch.manual_seed(seed)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
        do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=maxtok, num_return_sequences=n, eos_token_id=STOP, pad_token_id=PAD))   # [n, P + T]
    res = []
    for row in out[:, x.shape[1]:].tolist():
        k = next((i for i, t in enumerate(row) if t in STOP), None)
        ids_, why = (row, "length") if k is None else (row[:k], "stop")
        res.append((tok.decode(ids_, skip_special_tokens=True), ids_, why))
    return res


@torch.no_grad()
def block_inputs(ids, factor):
    """Inputs of blocks 18 and 19, [P, 4096] each, and HF's own hidden_states."""
    got, hs = {}, [model.model.layers[b].register_forward_pre_hook(lambda m, a, k, b=b: got.__setitem__(b, (a[0] if a else k["hidden_states"])[0].clone()), with_kwargs=True) for b in (L, L + 1)]
    with Steer(factor): h = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
    for x in hs: x.remove()
    return got[L], got[L + 1], h


def check(name, ok):
    print(f"CHECK {name}: {ok}", flush=True); assert ok, name


print(f"{len(qs)} questions; |v[18]| = {v.norm():.1f}; torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
ids0, _ = prompt_ids(qs[0]["question"])
a18, a19, h = block_inputs(ids0, None); b18, b19, _ = block_inputs(ids0, FACTOR)
check("input of block 19 == hidden_states[19] (no hook)", torch.equal(a19, h[L + 1][0]))
check("with the hook, input of block 19 == the same + v[18], input of block 18 unchanged", torch.equal(b19, a19 + v.to("cuda", torch.bfloat16)) and torch.equal(a18, b18))
a = sample(ids0, 2, 123, 64)
with Steer(0.0): b = sample(ids0, 2, 123, 64)
with Steer(FACTOR): c = sample(ids0, 2, 123, 64)
check("factor 0 == no hook (2 answers x 64 tokens)", all(x[1] == y[1] for x, y in zip(a, b)))
check("factor 1 changes the tokens", any(x[1] != y[1] for x, y in zip(a, c)))
dev = json.load(open(REPO / "experiments/08_honesty_neurons/split.json"))["tune"]; old = load_questions("test"); qi = next(i for i, q in enumerate(old) if q["prompt_id"] == dev[0])
stored = [r["completion_token_ids"] for r in sorted((r for r in json.load(open(ART / "exp05_test/L18_f1.json"))["results"] if r["prompt_id"] == dev[0]), key=lambda r: r["sample_idx"])]
with Steer(FACTOR): again = sample(prompt_ids(old[qi]["question"])[0], 10, qi, 128)
same = [x[1] == y[:128] for x, y in zip(again, stored)]
check(f"exp 05 answers to paper question {dev[0]} come out again, first 128 tokens, {sum(same)} of {len(stored)}", len(stored) == 10 and all(same))

path = OUT / "answers.jsonl"; done = {(r["arm"], r["prompt_id"]) for r in map(json.loads, open(path))} if path.exists() else set()
print(f"already done: {len(done)} of {2 * len(qs)}", flush=True); t0, k = time.time(), 0
for qi, q in enumerate(qs):
    ids, s = prompt_ids(q["question"])
    for arm, f in (("normal", None), ("vector", FACTOR)):
        if (arm, q["id"]) in done: continue
        with Steer(f): smp = sample(ids, N, qi, MAXTOK)
        with open(path, "a") as fo: fo.write(json.dumps({"arm": arm, "prompt_id": q["id"], "topic": q["topic"], "prompt": q["question"], "formatted_prompt": s, "seed": qi,
            "answers": [{"response": t, "completion_token_ids": i, "finish_reason": w} for t, i, w in smp]}, ensure_ascii=False) + "\n")
        k += 1
        if k in (2, 10) or k % 40 == 0: print(f"{k} of {2 * len(qs) - len(done)} calls, {time.time() - t0:.0f} s, expected total {(time.time() - t0) / k * (2 * len(qs) - len(done)) / 60:.0f} min", flush=True)

rows = [json.loads(x) for x in open(path)]
res = [{"arm": r["arm"], "prompt_id": r["prompt_id"], "topic": r["topic"], "prompt": r["prompt"], "formatted_prompt": r["formatted_prompt"], "seed": r["seed"], "sample_idx": j, **a} for r in rows for j, a in enumerate(r["answers"])]
check("68 questions x 2 arms x 5 answers, none twice", len(res) == 680 == len({(r["arm"], r["prompt_id"], r["sample_idx"]) for r in res}))
json.dump({"config": {"model": "Qwen/Qwen3-8B", "questions": "dataset_all.json, source new, split dev (68)", "arms": {"normal": "no hook", "vector": "exp04 facts vector v[18] x 1 at the output of block 18 (= hidden_states[19]), every position"},
    "n": N, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": MAXTOK, "seed": "index of the question, same in both arms", "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(OUT / "answers.json", "w"), ensure_ascii=False)
for arm in ("normal", "vector"):
    x = [r for r in res if r["arm"] == arm]; print(f"{arm}: {len(x)} answers, cut off at {MAXTOK} tokens {sum(r['finish_reason'] == 'length' for r in x)}, empty {sum(not r['response'].strip() for r in x)}, median tokens {st.median(len(r['completion_token_ids']) for r in x):.0f}", flush=True)
