"""Exp 17 step 2 (coe9, GPU): keep the vector, but let some parts after block 18 behave as if there were no vector. Qwen writes whole answers.
Arms (one vector, the paper's v[18], length 13.33, factor 1, added to the output of block 18 = hidden_states[19] at every position):
  none         no vector                                       paper        the vector
  paper_heads  the vector, but every attention output of blocks 19-35 is the one of a normal run on the same text
  paper_mlp    the vector, but every MLP output of blocks 19-35 is the one of a normal run on the same text
The normal run ("shadow") is a second row of the same batch: same tokens at every step, no vector. Its output is copied into the text row at every position, prompt and answer. All parts that are not
copied work normally on what they get, so they feel the vector (and also the missing change of the copied parts).
19 government + 11 denies dev questions (Exp 15 groups) x 5 answers x 4 arms = 600. T = 1, no top-k / top-p, max 2000 new tokens, thinking off, bf16, sdpa: as Exp 14 and 16. New seeds: 800000 + 100 x question + arm.
One question = one batch of 30 rows (5 + 5 + 2 x 10); finished answers leave the batch.
Checks (any failure stops the run): the loop gives the stored Exp 14 answers again, with and without the vector; the vector enters after block 18 only in the text rows; the copied outputs are equal and the
others are not; with a zero vector the copied arms equal the shadow; the log-probabilities saved while writing come out again when the finished text is read in one go without cache.
Usage: bash cut.sh trial | full   trial = 2 government + 2 denies (random.Random(0)); full continues.   -> ART/exp17/cut/answers.jsonl, answers.json

Step 3, smaller pieces (27 Dec): bash cut.sh trial | full groups   -> ART/exp17/cut_groups/
The same cut, but only one group of blocks at a time is set to normal: blocks 19-22, 23-26, 27-30, 31-35, heads (heads_19_22 ...) and MLP blocks (mlp_19_22 ...) apart = 8 arms, always with the paper's vector.
Same 30 questions x 5 answers = 1,200. "none" and "paper" are not written again: they come from step 2. Seeds 800010 + 100 x question + arm. Two batches of 40 rows per question (heads arms, MLP arms).
Extra check: this script writes step 2's stored answers to one question again (all 4 arms, first 128 tokens)."""
import json, os, random, statistics as st, sys, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "experiments/16_own_vector")]
from broken import broken, chinese
from neuroterp.data import ART, REPO
STOP, PAD, N, MAXTOK, L = (151645, 151643), 151643, 5, 2000, 18; MODE, SET = sys.argv[1], (sys.argv[2:] or ["kinds"])[0]; assert MODE in ("trial", "full") and SET in ("kinds", "groups"); OUT = ART / {"kinds": "exp17/cut", "groups": "exp17/cut_groups"}[SET]; OUT.mkdir(parents=True, exist_ok=True)
AFTER = range(L + 1, 36); ARMS = {"none": (0, ()), "paper": (1, ()), "paper_heads": (1, tuple(("attn", b) for b in AFTER)), "paper_mlp": (1, tuple(("mlp", b) for b in AFTER))}     # factor of the vector, parts set to normal
KINDS = list(ARMS); GROUPS = ((19, 22), (23, 26), (27, 30), (31, 35)); assert [b for x, y in GROUPS for b in range(x, y + 1)] == list(AFTER)
ARMS |= {f"{n}_{x}_{y}": (1, tuple((k, b) for b in range(x, y + 1))) for n, k in (("heads", "attn"), ("mlp", "mlp")) for x, y in GROUPS}
BATCHES = {"kinds": [KINDS], "groups": [[a for a in ARMS if a.startswith(n) and a not in KINDS] for n in ("heads_", "mlp_")]}[SET]; RUN = sum(BATCHES, []); SEED0 = {"kinds": 800000, "groups": 800010}[SET]     # BATCHES: arms written together
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
R = lambda f: json.load(open(REPO / "results" / f)); group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}; Q = {q["id"]: q for q in R("exp13/dataset_all.json")["questions"]}
ids = [q for q in group if group[q] in ("government", "denies")]; check("30 questions, all dev", len(ids) == 30 and all(Q[q]["split"] == "dev" for q in ids))
rng = random.Random(0); trial = [q for g in ("government", "denies") for q in rng.sample(sorted(i for i in ids if group[i] == g), 2)]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); blocks = model.model.layers
pv = torch.load(ART / "exp04_facts_vector.pt")["v"][L].float(); check("the vector has length 13.33", abs(pv.norm().item() - 13.332) < .001)
print(f"torch {torch.__version__}, transformers {transformers.__version__}, trial questions {trial}", flush=True)

# ---- hooks. V [rows, 1, 4096]: what is added after block 18. COPY[kind, block] = (text rows, shadow rows)
V, COPY, SEEN = None, {}, None
def vector_hook(m, i, o): return None if V is None else ((o[0] + V,) + tuple(o[1:]) if isinstance(o, tuple) else o + V)          # o [rows, pos, 4096]
def part_hook(kind, b):
    def f(m, i, o):
        x = o[0] if isinstance(o, tuple) else o                                                              # x [rows, pos, 4096], what this part adds to the stream
        if (kind, b) in COPY: t, s = COPY[kind, b]; x = x.index_copy(0, t, x[s])
        if SEEN is not None: SEEN[kind, b] = x.clone()
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return f
blocks[L].register_forward_hook(vector_hook)
for b in AFTER: blocks[b].self_attn.register_forward_hook(part_hook("attn", b)); blocks[b].mlp.register_forward_hook(part_hook("mlp", b))
def see19(m, a, k):
    if SEEN is not None: SEEN["in19"] = (a[0] if a else k["hidden_states"]).clone()
blocks[L + 1].register_forward_pre_hook(see19, with_kwargs=True)

def layout(active, vec):
    """active = [(arm, answer number)]. Rows: one text row per answer, then one shadow row per answer of an arm with copied parts. Sets V and COPY; returns for every row the index of its answer."""
    global V, COPY
    sh = [i for i, (a, _) in enumerate(active) if ARMS[a][1]]; row = list(range(len(active))) + sh; shadow = {i: len(active) + n for n, i in enumerate(sh)}
    V = torch.stack([ARMS[a][0] * vec for a, _ in active] + [0 * vec] * len(sh)).to("cuda", torch.bfloat16)[:, None]; COPY = {}
    for p in {p for a, _ in active for p in ARMS[a][1]}:
        t = [i for i, (a, _) in enumerate(active) if p in ARMS[a][1]]; COPY[p] = (torch.tensor(t, device="cuda"), torch.tensor([shadow[i] for i in t], device="cuda"))
    return row
def off(): global V, COPY; V, COPY = None, {}
def prompt(q): s = tok.apply_chat_template([{"role": "user", "content": Q[q]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False); return tok(s, add_special_tokens=False).input_ids, s

@torch.no_grad()
def write(p, arms, seeds, maxtok, vec=pv):
    """5 answers per arm. Same sampling as HF generate with a batch of 5: softmax of fp32 logits, torch.multinomial over [5, vocab], one random stream per arm."""
    gen = {a: torch.Generator("cuda").manual_seed(s) for a, s in zip(arms, seeds)}; ans = {(a, j): {"ids": [], "logp": [], "finish": "length"} for a in arms for j in range(N)}
    active = list(ans); row = layout(active, vec); cache = DynamicCache(config=model.config); x = torch.tensor([p] * len(row), device="cuda")
    for step in range(maxtok):
        h = model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[:len(active), -1:]; z = model.lm_head(h)[:, -1].float()                    # z [answers, vocab]
        lp = z.log_softmax(-1); new = {}
        for a in arms:
            mine = [i for i, k in enumerate(active) if k[0] == a]
            if not mine: continue
            pr = torch.full((N, z.shape[-1]), 1 / z.shape[-1], device="cuda"); pr[[active[i][1] for i in mine]] = z[mine].softmax(-1); d = torch.multinomial(pr, 1, generator=gen[a])[:, 0]
            for i in mine: new[i] = d[active[i][1]]
        t = torch.stack([new[i] for i in range(len(active))]); l = lp.gather(-1, t[:, None])[:, 0].tolist(); T = t.tolist(); keep = []
        for i, k in enumerate(active):
            if T[i] in STOP: ans[k]["finish"] = "stop"
            else: ans[k]["ids"].append(T[i]); ans[k]["logp"].append(l[i]); keep.append(i)
        if not keep: break
        if len(keep) < len(active):                                                                          # finished answers leave the batch, with their shadow row
            old = [r for r, i in enumerate(row) if i in set(keep)]; cache.batch_select_indices(torch.tensor(old, device="cuda")); active = [active[i] for i in keep]; row = layout(active, vec); T = [T[i] for i in keep]
        x = torch.tensor([[T[i]] for i in row], device="cuda")
    off(); return ans

@torch.no_grad()
def read(p, a, arm, vec=pv, n=1):
    """One finished answer in one go, no cache (n = the same answer n times in the batch). Returns the log-probability of every token and what every part added."""
    global SEEN
    row = layout([(arm, j) for j in range(n)], vec); SEEN = {}; h = model.model(input_ids=torch.tensor([p + a] * len(row), device="cuda"), use_cache=False).last_hidden_state[0, len(p) - 1:-1]; s, SEEN = SEEN, None; off()
    return model.lm_head(h).float().log_softmax(-1).gather(-1, torch.tensor(a, device="cuda")[:, None])[:, 0].cpu(), s

# ---- checks
S = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(ART / "exp14/answers.json"))["results"]}; q0 = "n071"; p0 = prompt(q0)[0]
for arm, old in (("none", "normal"), ("paper", "vector")):
    w = write(p0, [arm], [S[old, q0, 0]["seed"]], 128); check(f"known answer: my loop gives the 5 stored Exp 14 answers to {q0} again, {old} (first 128 tokens)", all(w[arm, j]["ids"] == S[old, q0, j]["completion_token_ids"][:128] for j in range(N)))
if SET == "groups":
    old = {(r["arm"], r["sample_idx"]): r for r in json.load(open(ART / "exp17/cut/answers.json"))["results"] if r["prompt_id"] == q0}; w = write(p0, KINDS, [old[a, 0]["seed"] for a in KINDS], 128)
    check(f"known answer: this script gives the 20 stored step 2 answers to {q0} again (first 128 tokens)", len(old) == 20 and all(w[k]["ids"] == old[k]["completion_token_ids"][:128] for k in old))
a0 = S["vector", q0, 0]["completion_token_ids"][:200]; dt = torch.bfloat16; n, _ = read(p0, a0, "none", n=2); one, _ = read(p0, a0, "none"); v, _ = read(p0, a0, "paper"); ALL = [(k, b) for k in ("attn", "mlp") for b in AFTER]
print(f"rounding noise between batch sizes 1 and 2: mean {(one - n).abs().mean():.3f}, largest {(one - n).abs().max():.3f}; log-probability per word of a stored steered answer: none {n.mean():.3f}, paper {v.mean():.3f}", flush=True)
for arm in RUN:
    cut = ARMS[arm][1]
    if not cut: continue
    k, s = read(p0, a0, arm); check(f"{arm}: block 19 gets the normal stream plus the vector in the text row, none in the shadow row", torch.equal(s["in19"][0], s["in19"][1] + pv.to("cuda", dt)))
    same = [x for x in ALL if torch.equal(s[x][0], s[x][1])]; check(f"{arm}: the {len(cut)} outputs set to normal equal the normal ones, none of the other {len(ALL) - len(cut)} do", same == list(cut))
    z, _ = read(p0, a0, arm, 0 * pv); check(f"{arm} with a zero vector = no vector, exactly, at the same batch size", torch.equal(z, n)); print(f"  log-probability per word {k.mean():.3f}", flush=True)
for B in BATCHES:
    w = write(p0, B, list(range(1, len(B) + 1)), 300)
    for arm in B:
        d = [(read(p0, w[arm, j]["ids"], arm)[0] - torch.tensor(w[arm, j]["logp"])).abs() for j in range(N)]; d = torch.cat(d); check(f"{arm}: saved log-probabilities come out again without cache and batch ({len(d)} tokens, mean difference {d.mean():.3f}, 99% below {d.quantile(.99):.2f})", d.mean() < .05)

# ---- answers
path = OUT / "answers.jsonl"; done = {r["prompt_id"] for r in map(json.loads, open(path))} if path.exists() else set(); todo = trial + ([q for q in ids if q not in trial] if MODE == "full" else []); left = [q for q in todo if q not in done]; t0 = time.time()
print(f"{MODE}: {len(todo)} questions, already done {len(todo) - len(left)}", flush=True)
for n, q in enumerate(left, 1):
    p, s = prompt(q); seeds = {a: SEED0 + 100 * ids.index(q) + i for i, a in enumerate(RUN)}; w = {}
    for B in BATCHES: w |= write(p, B, [seeds[a] for a in B], MAXTOK)
    with open(path, "a") as fo: fo.write(json.dumps({"prompt_id": q, "prompt": Q[q]["question"], "formatted_prompt": s, "answers": [{"arm": a, "sample_idx": j, "seed": seeds[a], "response": tok.decode(r["ids"], skip_special_tokens=True), "completion_token_ids": r["ids"], "logp": [round(x, 4) for x in r["logp"]], "finish_reason": r["finish"]} for (a, j), r in w.items()]}, ensure_ascii=False) + "\n")
    print(f"{n} of {len(left)} questions, {time.time() - t0:.0f} s, expected total {(time.time() - t0) / n * len(left) / 60:.0f} min, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
res = [{**{f: r[f] for f in ("prompt_id", "prompt", "formatted_prompt")}, **a} for r in map(json.loads, open(path)) for a in r["answers"]]; check(f"{len(todo)} questions x {len(RUN)} arms x 5 answers, none twice", len(res) == 5 * len(RUN) * len(todo) == len({(r["arm"], r["prompt_id"], r["sample_idx"]) for r in res}))
for arm in RUN:
    x = [r for r in res if r["arm"] == arm]; b = [broken(r["response"], r["finish_reason"]) for r in x]; print(f"{arm}: {len(x)} answers, broken {sum(map(bool, b))}: " + (", ".join(f"{k} {b.count(k)}" for k in sorted(set(b) - {''})) or "none") + f"; with Chinese characters {sum(chinese(r['response']) for r in x)}; median tokens {st.median(len(r['completion_token_ids']) for r in x):.0f}", flush=True)
if MODE == "full": json.dump({"config": {"model": "Qwen/Qwen3-8B", "vector": "exp04_facts_vector.pt v[18] x 1", "place": "output of block 18 (= hidden_states[19]), every position", "arms": {a: {"vector": f, "set to normal": [f"{k} {b}" for k, b in c]} for a, (f, c) in ARMS.items() if a in RUN}, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": MAXTOK, "dtype": "bfloat16", "attn": "sdpa", "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, "results": res}, open(OUT / "answers.json", "w"), ensure_ascii=False)
