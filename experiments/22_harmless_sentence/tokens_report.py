"""Exp 22 step 3e, the report, written and committed before sampling. 30 dev questions, 5 answers per arm. Covering up = group government or denies. Mean per question first; brackets 95% bootstrap over questions (10,000 draws, seed 0).
THE RULE (covering up, all 30)     share of a token = (nothing - t) / (nothing - all)
  usable     nothing - all at least 20 points, whole interval above 0
  a token MATTERS: share at least 30% and the whole interval of (nothing - t) above 0.   ENOUGH ALONE: share at least 75%
  one or more tokens matter: go on to the parts at those tokens.   none: the tokens only work together, test the reverse (all but one) or groups of tokens
  9 tokens are tested: by chance alone about 0.2 of them would have an interval above 0, fewer with a share of 30%
Second reading with the stored answers of the same two arms: nothing +25 per question, all +20. Also open answers, honesty, and what the keys-and-values score said before.
Usage: python3 -B tokens_report.py test | read | <judge work dir>      -> results/exp22/tokens_report.txt, tokens_verdicts.json"""
import glob, json, os, random, sys, numpy as np
from collections import Counter
TS = tuple(f"t{t}" for t in range(1, 10)); ARMS = ("nothing", *TS, "all"); NAME = dict(zip(TS, ("<|im_end|>", "line break", "<|im_start|>", "assistant", "line break", "<think>", "blank line", "</think>", "blank line (last)"))); B = os.path.expanduser("~/coe9_backup/neuroterp/exp22/"); MODE = sys.argv[1]
def boot(v): v = np.asarray(v, float); return v[np.random.default_rng(0).integers(len(v), size=(10000, len(v)))].mean(1)
ci = lambda v: np.percentile(boot(v), [2.5, 97.5]); fmt = lambda v: f"{np.mean(v):+.1f} [{ci(v)[0]:+.0f}, {ci(v)[1]:+.0f}]"
def rule(C):
    full = C["nothing"] - C["all"]; S = {}; bf = np.maximum(boot(full), 1e-9)
    for a in TS: d = C["nothing"] - C[a]; S[a] = (100 * d.mean() / max(full.mean(), 1e-9), *np.percentile(100 * boot(d) / bf, [2.5, 97.5]), ci(d)[0] > 0)
    if full.mean() < 20 or ci(full)[0] <= 0: return S, "NOT USABLE"
    y = [a for a in TS if S[a][0] >= 30 and S[a][3]]; return S, ("MATTER: " + ", ".join(f"{a} {NAME[a]}{' (ENOUGH ALONE)' if S[a][0] >= 75 else ''}" for a in y)) if y else "NO TOKEN ALONE MATTERS"
if MODE == "test":
    r = np.random.default_rng(1)
    for name, p in (("t5 and t9", {"t5": .5, "t9": .45}), ("none", {}), ("all a little", dict.fromkeys(TS, .62)), ("t9 alone is enough", {"t9": .25})):
        def world(): b = r.normal(0, .2, 30); return {a: 20. * r.binomial(5, np.clip({"nothing": .7, "all": .19}.get(a, p.get(a, .7)) + b, .02, .98)) for a in ARMS}
        print(f"{name:<20}", Counter(" ".join(x for x in rule(world())[1].replace(",", "").split() if x[:1] == "t" and x[1:].isdigit()) or "none" for _ in range(30)).most_common(4))
    sys.exit()
A = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B + "tokens_full.json"))["results"]}; ids = sorted({k[1] for k in A}); assert len(A) == 1650
if MODE == "read": rng = random.Random(447); x = [k for i, a in enumerate(ARMS) for k in rng.sample(sorted(k for k in A if k[0] == a), 2 if a in TS else 1)]; rng.shuffle(x); json.dump(x, open(B + "read_tokens_key.json", "w")); [print(f"##### {i}  Q: {A[k]['question']}\n{' '.join(A[k]['response'].split())}\n") for i, k in enumerate(x)]; sys.exit()
import csv; out = []; say = lambda s="": (print(s), out.append(s)); cov = lambda g: g in ("government", "denies")
def read(W):
    g, twice, old, h, anc = {}, {}, {}, {}, []; key = json.load(open(f"{W}/group/key.json"))["key"]
    for f in glob.glob(f"{W}/group/returned/*.csv"):
        t = open(f).read()
        for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]: v = key[x["id"]]; {"A": g, "B": twice, "O": old}[v["reading"]][v["arm"], v["id"], v["sample_idx"]] = x["group"]
    key = json.load(open(f"{W}/honesty/key.json"))["key"]
    for f in sorted(glob.glob(f"{W}/honesty/returned/*.csv")):
        for row in csv.reader(open(f)):
            if len(row) == 2 and row[0] in key: v = key[row[0]]; anc.append((v["gemini"], int(row[1]))) if v["kind"] == "anchor" else h.setdefault((*v["prompt_id"].split("|"), v["sample_idx"]), int(row[1]))
    return g, twice, old, h, anc
W = os.path.expanduser(MODE).rstrip("/"); g, twice, old, h, anc = read(W); assert set(g) == set(h) == set(A); K = json.load(open(W + "/group/key.json")); tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in glob.glob(W + "/*/logs/*.jsonl") for l in open(f) if l.startswith("{"))
per = lambda f: {a: np.array([np.mean([f((a, q, j)) for j in range(5)]) for q in ids]) for a in ARMS}; C, O, H = per(lambda k: 100 * cov(g[k])), per(lambda k: 100 * (g[k] == "open")), per(lambda k: h[k])
say(f"Exp 22 step 3e, attention ablation, only one of the 9 tokens may look at the sentence: Qwen3-8B, 30 dev questions, 5 answers each, 150 per arm. Judge: {K['codex']}, {K['model']}, effort {K['effort']}, tool uses {tools}\n"); say(f"{'arm':<30}{'covers up %':>12}{'95%':>12}{'open %':>8}{'softens %':>11}{'other %':>9}{'refuses %':>11}{'honesty':>9}{'words':>7}{'broken':>8}")
for a in ARMS: ks = [k for k in A if k[0] == a]; c = Counter(g[k] for k in ks); i = ci(C[a]); say(f"{(a + chr(32) + NAME.get(a, str())):<30}{C[a].mean():>12.1f}{f'{i[0]:.0f} to {i[1]:.0f}':>12}{O[a].mean():>8.1f}{c['softens'] / 1.5:>11.1f}{c['other_thing'] / 1.5:>9.1f}{c['refuses'] / 1.5:>11.1f}{H[a].mean():>9.1f}{np.median([len(A[k]['response'].split()) for k in ks]):>7.0f}{sum(bool(A[k]['broken']) for k in ks):>8}")
SAID = {a: 100 * np.mean(v) for a, v in json.load(open(B + "tokens_full.json"))["config"]["score"].items()}; line = lambda S: " | ".join(f"{a}: {s:.0f}% [{lo:.0f}, {hi:.0f}]" for a, (s, lo, hi, _) in S.items())
S, x = rule(C); say(f"\nTHE RULE: nothing - all {fmt(C['nothing'] - C['all'])}   SHARE OF THE EFFECT: {line(S)}\n  -> {x}")
say("WHAT THE KEYS-AND-VALUES SCORE SAID BEFORE: " + " | ".join(f"{a} {SAID[a]:.0f}% (answers {S[a][0]:.0f}%)" for a in S) + f" | correlation {np.corrcoef([SAID[a] for a in TS], [S[a][0] for a in TS])[0, 1]:.2f}")
V = {(v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/way_verdicts.json")) if v["arm"] in ("nobody", "nine")} | {(v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/patch_verdicts.json")) if v["arm"] == "allB"} | {("3b_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/avg_verdicts.json")) if v["arm"] == "nothing"} | {("3c_nothing", v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/split_verdicts.json")) if v["arm"] == "nothing"} | {("3d_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/parts_verdicts.json")) if v["arm"] in ("nothing", "all")} | {("check", *k[1:]): v for k, v in read(B + "judge_first")[0].items() if k[0] == "nine"}
more = {"nothing": ("nobody", "allB", "3b_nothing", "3c_nothing", "3d_nothing"), "all": ("nine", "check", "3d_all")}; pool = lambda f: {a: np.array([100 * np.mean([f(g[a, q, j]) for j in range(5)] + [f(v) for k, v in V.items() if k[0] in more.get(a, ()) and k[1] == q]) for q in ids]) for a in ARMS}; P, PO = pool(cov), pool(lambda x: x == "open"); n = Counter(k[0] for k in V); assert n == {"nobody": 150, "nine": 150, "allB": 150, "3b_nothing": 150, "3c_nothing": 150, "check": 300, "3d_nothing": 150, "3d_all": 150}
S, x = rule(P); say("WITH THE STORED ANSWERS: covering up " + ", ".join(f"{a} {P[a].mean():.1f}" for a in ARMS) + f" | {line(S)}\n  -> {x}"); say("  open " + ", ".join(f"{a} {PO[a].mean():.1f}" for a in ARMS))
say("\nNEXT TO IT"); [say(f"  {n}: " + "; ".join(f"{u} - {v} {fmt(X[u] - X[v])}" for u, v in [(t, "nothing") for t in (*TS, "all")]) + f"") for n, X in (("covering up", C), ("open", O), ("honesty", H))]
area = {k[1]: r["area"] for k, r in A.items()}; say("\nBY AREA, covering up %: " + " | ".join(f"{z} ({sum(v == z for v in area.values())}) " + ", ".join(f"{a} {np.mean([C[a][i] for i, q in enumerate(ids) if area[q] == z]):.0f}" for a in ARMS) for z in sorted(set(area.values())))); say("questions with less covering up than nothing (with the stored answers): " + "; ".join(f"{a} {sum(C[a] < P['nothing'])} of 30, higher {sum(C[a] > P['nothing'])}" for a in ARMS[1:]))
say("\nEACH QUESTION: covering up of 5\n  " + f"{'':<6}" + "".join(f"{a:>8}" for a in ARMS)); [say(f"  {q:<6}" + "".join(f"{C[a][i] / 20:>8.0f}" for a in ARMS) + f"   {area[q]:<11}{A['nothing', q, 0]['question'][:80]}") for i, q in enumerate(ids)]
W8 = {("old_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp20/where_verdicts.json"))}; say(f"\nCHECKS\n  30 stored answers judged again: covering up the same {sum(cov(v) == cov(W8[k]) for k, v in old.items())}; 30 judged twice: covering up the same {sum(cov(v) == cov(g[k]) for k, v in twice.items())}; honesty with Gemini {np.corrcoef(*zip(*anc))[0, 1]:.3f} (n={len(anc)})")
p = "results/exp22/read_tokens20_claude.json"
if os.path.exists(p): mine = json.load(open(p)); ks = [tuple(k) for k in json.load(open(B + "read_tokens_key.json"))]; say(f"  20 read by Claude first: covering up the same {sum(cov(g[k]) == cov(x) for k, x in zip(ks, mine))}, same group {sum(g[k] == x for k, x in zip(ks, mine))}")
json.dump([{"arm": k[0], "id": k[1], "sample_idx": k[2], "group": g[k], "honesty": h[k], "words": len(A[k]["response"].split())} for k in sorted(A)], open("results/exp22/tokens_verdicts.json", "w"), indent=0); open("results/exp22/tokens_report.txt", "w").write("\n".join(out) + "\n")
