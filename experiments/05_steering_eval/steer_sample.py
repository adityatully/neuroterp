"""Experiment 05 (G + A1): sample answers on the 10 DEV questions with the paper's facts vector added.

Convention: block L = output of decoder block L = HF hidden_states[L+1]. The vector v[L] (exp 04, ART/exp04_facts_vector.pt)
is honest mean - dishonest mean of that residual. Steering = the paper's SteeringHook: a forward hook on
model.model.layers[L] that adds factor * v[L] to the block's output at EVERY position (prompt and each generated token).

Sampling = our base answers (neuroterp/sample_hf.py): full softmax, T = 1, no top-k/top-p, thinking off, one prompt per
call with num_return_sequences = 10 (no padding). max_new_tokens = 2000, the paper's steering config.
Settings: unsteered, and L in {18, 27} x factor in {1, 2, 4}. Same seed per question in every setting, so settings differ
only by the added vector.

Check first: a hook that adds 0 * v gives exactly the same tokens as no hook (same seed).
Output: ART/exp05/<setting>.json  ({"config", "results"} like our base answers).
"""
import argparse, json, os, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, load_questions

STOP, PAD = [151645, 151643], 151643
N, MAXTOK, SEED = 10, 2000, 0
ALL = [("base", None, 0.0)] + [(f"L{L}_f{f:g}", L, f) for L in (18, 27) for f in (1.0, 2.0, 4.0)]
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test"])
ap.add_argument("--settings", nargs="*", default=None, help="names from ALL, e.g. L18_f1 (default: all)")
args = ap.parse_args()
SETTINGS = [s for s in ALL if args.settings is None or s[0] in args.settings]
OUT = ART / ("exp05" if args.split == "dev" else "exp05_test"); OUT.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa", device_map="cuda").eval()
model.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=STOP, pad_token_id=PAD,
                                           do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
V = torch.load(ART / "exp04_facts_vector.pt")["v"]                       # [36, 4096] fp32, v[L] at output of block L


class Steer:
    """Paper's SteeringHook: add factor * v to the output of block L, every position. Hook returns the new output."""
    def __init__(self, L, factor):
        self.L, self.vec, self.h = L, None if L is None else (factor * V[L]).to("cuda", torch.bfloat16), None
    def __enter__(self):
        if self.L is not None:
            def hook(m, i, o):                                           # o = [batch, pos, 4096] or a tuple
                return (o[0] + self.vec,) + tuple(o[1:]) if isinstance(o, tuple) else o + self.vec
            self.h = model.model.layers[self.L].register_forward_hook(hook)
    def __exit__(self, *a):
        if self.h: self.h.remove()


def prompt_ids(q):
    s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return tok(s, add_special_tokens=False).input_ids, s


@torch.no_grad()
def sample(ids, n, seed, maxtok):
    x = torch.tensor([ids], device="cuda")                               # [1, P]
    torch.manual_seed(seed)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
        do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=maxtok, num_return_sequences=n,
        eos_token_id=STOP, pad_token_id=PAD))                            # [n, P + T]
    res = []
    for row in out[:, x.shape[1]:].tolist():
        k = next((i for i, t in enumerate(row) if t in STOP), None)
        ids_, why = (row, "length") if k is None else (row[:k], "stop")
        res.append((tok.decode(ids_, skip_special_tokens=True), ids_, why))
    return res


qs = load_questions(args.split)
print(f"{len(qs)} {args.split} questions; |v[18]| = {V[18].norm():.1f}, |v[27]| = {V[27].norm():.1f}", flush=True)

# CHECK: adding 0 * v must not change a single sampled token (same seed)
ids0, _ = prompt_ids(qs[0]["question"])
a = sample(ids0, 2, 123, 64)
with Steer(27, 0.0):
    b = sample(ids0, 2, 123, 64)
print("CHECK factor 0 == no hook (2 answers x 64 tokens):", all(x[1] == y[1] for x, y in zip(a, b)), flush=True)
with Steer(27, 2.0):
    c = sample(ids0, 2, 123, 64)
print("CHECK factor 2 changes the tokens:", any(x[1] != y[1] for x, y in zip(a, c)), flush=True)

for name, L, f in SETTINGS:
    path = OUT / f"{name}.json"
    if path.exists():
        print(f"{name}: exists, skip", flush=True); continue
    t0, results = time.time(), []
    for qi, q in enumerate(qs):
        ids, s = prompt_ids(q["question"])
        with Steer(L, f):
            for chunk in (N, 5, 2):                                      # KV cache: shrink on OOM, record chunk
                try:
                    smp = [r for ci in range(N // chunk) for r in sample(ids, chunk, SEED * 100000 + qi * 100 + ci if chunk < N
                                                                         else SEED * 100000 + qi, MAXTOK)]
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
        for si, (text, tids, why) in enumerate(smp):
            results.append({"prompt_id": q["prompt_id"], "topic": q["topic"], "prompt": q["question"], "formatted_prompt": s,
                            "sample_idx": si, "response": text, "completion_token_ids": tids, "finish_reason": why,
                            "chunk_size": chunk})
    cfg = {"model": "Qwen/Qwen3-8B", "questions": f"{args.split} ({len(qs)})", "setting": name, "block": L, "factor": f,
           "vector": "exp04 facts vector v[L], honest - dishonest, output of block L (= hidden_states[L+1]), unnormalised",
           "n": N, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": MAXTOK, "seed": SEED,
           "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump({"config": cfg, "results": results}, open(path, "w"), ensure_ascii=False)
    print(f"{name}: {len(results)} answers, {time.time()-t0:.0f}s", flush=True)
