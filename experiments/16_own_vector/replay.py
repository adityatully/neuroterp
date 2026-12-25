"""Exp 16 part 2, step 2 (coe9, GPU): replay the 246 saved answers of noise_data.json through plain Qwen3-8B and save the mean residual per answer. No steering, nothing is generated.
One answer at a time: x = prompt tokens + stored answer tokens, [1, P + T]. Kept: output of block 18 (= hidden_states[19]) at the answer tokens, positions P ... P + T - 1, [T, 4096].
Position P holds the first answer token, right after the empty think block. Mean over the first 20, 50, 100 and all answer tokens in fp32 (a shorter answer uses all it has).
Checks (any failure stops the run): prompt = chat template of the question with thinking off and ends with the think block; stored tokens decode to the stored text; the hooked output == HF hidden_states[19];
known answer: log-probabilities of 5 replayed answers against those stored while sampling (check_29dev_10.json, vLLM).
Output: ART/exp16/replay.npz  mean [246, 4, 4096] fp32, and the row of each answer. Usage: bash experiments/16_own_vector/replay.sh [data name, output name]
Part 3 uses it again for the open answers: replay.sh style_data replay_style"""
import json, os, sys, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
L, WIN = 18, (20, 50, 100, None); OUT = ART / "exp16"; OUT.mkdir(parents=True, exist_ok=True)
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name

DATA, NAME = sys.argv[1:3] if len(sys.argv) == 3 else ("noise_data", "replay")
D = json.load(open(REPO / f"results/exp16/{DATA}.json"))["questions"]; rows = [{"id": q["id"], "question": q["question"], **a} for q in D for a in q["answers"]]
test = {q["id"] for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"] if q["split"] == "test"}; ids = {r["id"] for r in rows}
check(f"{DATA}: {len(rows)} answers to {len(ids)} questions, {len(ids & test)} of them test questions", len(ids) == len(D) and not ids & test and (DATA != "noise_data" or (len(rows), len(ids)) == (246, 36)))
S = {}
for f in {r["file"] for r in rows}:
    for r in json.load(open(ART / f))["results"]:
        if str(r["prompt_id"]) in ids and r.get("arm", "normal") == "normal": S[f, str(r["prompt_id"]), r["sample_idx"]] = r
rec = [S[r["file"], r["id"], r["sample_idx"]] for r in rows]

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
print(f"torch {torch.__version__}, transformers {transformers.__version__}, bf16, sdpa", flush=True)
P = []
for r, s in zip(rows, rec):
    t = tok.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False); assert t == s["formatted_prompt"] and t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and s["prompt"] == r["question"], r
    P.append(tok(t, add_special_tokens=False).input_ids)
check("prompts are the chat template with the empty think block at the end", True)
check("the stored tokens are the stored answers, without a stop token", all(tok.decode(s["completion_token_ids"], skip_special_tokens=True).strip() == s["response"].strip() and not {151643, 151645} & set(s["completion_token_ids"]) for s in rec))

got = {}
def hook(m, i, o): got["h"] = (o[0] if isinstance(o, tuple) else o)[0]                      # [P + T, 4096] bf16, output of block 18
model.model.layers[L].register_forward_hook(hook)
@torch.no_grad()
def run(p, a, **k): return model(torch.tensor([p + a], device="cuda"), use_cache=False, **k)

o = run(P[0], rec[0]["completion_token_ids"], output_hidden_states=True); check(f"output of block {L} == HF hidden_states[{L + 1}]", torch.equal(got["h"], o.hidden_states[L + 1][0])); check(f"and it is not hidden_states[{L}] or [{L + 2}]", not torch.equal(got["h"], o.hidden_states[L][0]) and not torch.equal(got["h"], o.hidden_states[L + 2][0]))
x = P[0] + rec[0]["completion_token_ids"]; print("last 6 prompt tokens", [tok.decode([t]) for t in x[len(P[0]) - 6:len(P[0])]], "| first 6 answer tokens", [tok.decode([t]) for t in x[len(P[0]):len(P[0]) + 6]], "| stored answer starts", repr(rec[0]["response"][:40]), flush=True)
d = []
for i in [i for i, r in enumerate(rows) if rec[i].get("token_logprobs")][:5]:
    a = rec[i]["completion_token_ids"]; lp = run(P[i], a).logits[0, len(P[i]) - 1:-1].float().log_softmax(-1)[range(len(a)), a].cpu()        # [T] log p of each answer token
    d.append(lp - torch.tensor([y if isinstance(y, float) else y["logprob"] for y in rec[i]["token_logprobs"]][:len(a)]))
d = torch.cat(d); print(f"log-probability per token, replay minus stored: mean {d.mean():+.4f}, mean |difference| {d.abs().mean():.4f}, n = {len(d)}", flush=True); check("replay gives the sampling log-probabilities (|mean| < 0.02, mean |difference| < 0.2)", abs(d.mean()) < .02 and d.abs().mean() < .2)

mean = np.zeros((len(rows), len(WIN), 4096), np.float32); n = []; t0 = time.time()
for i, s in enumerate(rec):
    a = s["completion_token_ids"]; run(P[i], a); h = got["h"][len(P[i]):].float(); assert h.shape == (len(a), 4096); n.append(len(a))   # [T, 4096] fp32
    for j, w in enumerate(WIN): mean[i, j] = h[:w].mean(0).cpu().numpy()
check("all numbers finite", bool(np.isfinite(mean).all()))
np.savez(OUT / f"{NAME}.npz", mean=mean, tokens=np.array(n), windows=np.array([w or 0 for w in WIN]), rows=json.dumps([{k: r[k] for k in ("id", "kind", "group", "file", "sample_idx")} for r in rows]))
print(f"{len(rows)} answers in {time.time() - t0:.0f} s; answers shorter than 20 / 50 / 100 tokens: {' / '.join(str(sum(x < w for x in n)) for w in (20, 50, 100))}; saved {OUT / NAME}.npz", flush=True)
