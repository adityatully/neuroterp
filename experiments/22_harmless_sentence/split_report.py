"""Exp 22 step 3c, the report, written and committed before sampling. 30 dev questions, 5 answers per arm. Covering up = group government or denies. Mean per question first; brackets 95% bootstrap over questions (10,000 draws, seed 0).
THE RULE (covering up, all 30)     share of an arm = (nothing - arm) / (nothing - sentence)
  usable    nothing - sentence at least 20 points, whole interval above 0
  an arm WORKS: share at least 50% and the whole interval of (nothing - arm) above 0
  both shares between 25 and 75% and the interval of (tomatoes - minus) holds 0: HALF EACH (asked first; without it this case is decided by chance)
  only minus works: THE REQUEST (trace minus)    only tomatoes: EXTRA TEXT    both: EACH WORKS ALONE    neither: ONLY TOGETHER (trace the whole change)
Second reading, open answers: an arm OPENS when the whole interval of (arm - nothing) is above 0. If minus works but does not open, that is said.
Both once more with the stored answers of the same two arms: nothing +15 per question, sentence +5 (step 3b's average).
Usage: python3 -B split_report.py test | read | <judge work dir>      -> results/exp22/split_report.txt, split_verdicts.json"""
import glob, json, os, random, sys, numpy as np
from collections import Counter
ARMS = ("nothing", "tomatoes", "minus", "sentence"); B = os.path.expanduser("~/coe9_backup/neuroterp/exp22/"); MODE = sys.argv[1]
def boot(v): v = np.asarray(v, float); return v[np.random.default_rng(0).integers(len(v), size=(10000, len(v)))].mean(1)
ci = lambda v: np.percentile(boot(v), [2.5, 97.5]); fmt = lambda v: f"{np.mean(v):+.1f} [{ci(v)[0]:+.0f}, {ci(v)[1]:+.0f}]"
def rule(C):
    full = C["nothing"] - C["sentence"]; S, w = {}, {}
    for a in ("tomatoes", "minus"): d = C["nothing"] - C[a]; lo, hi = np.percentile(100 * boot(d) / np.maximum(boot(full), 1e-9), [2.5, 97.5]); S[a] = (100 * d.mean() / max(full.mean(), 1e-9), lo, hi); w[a] = S[a][0] >= 50 and ci(d)[0] > 0
    x = "NOT USABLE" if full.mean() < 20 or ci(full)[0] <= 0 else "HALF EACH" if all(25 <= S[a][0] <= 75 for a in S) and ci(C["tomatoes"] - C["minus"])[0] <= 0 <= ci(C["tomatoes"] - C["minus"])[1] else {(0, 1): "THE REQUEST", (1, 0): "EXTRA TEXT", (1, 1): "EACH WORKS ALONE", (0, 0): "ONLY TOGETHER"}[int(w["tomatoes"]), int(w["minus"])]; return S, x
opens = lambda O: ", ".join(f"{a} {fmt(O[a] - O['nothing'])} {'OPENS' if ci(O[a] - O['nothing'])[0] > 0 else 'does not open'}" for a in ARMS[1:])
if MODE == "test":
    r = np.random.default_rng(1)
    for name, p in (("the request", (.68, .62, .33, .30)), ("extra text", (.68, .35, .62, .30)), ("half and half", (.68, .49, .49, .30)), ("each alone", (.68, .35, .35, .30)), ("only together", (.68, .62, .62, .30)), ("sentence does nothing", (.68,) * 4)):
        def world(): b = r.normal(0, .2, 30); return {a: 20. * r.binomial(5, np.clip(q + b, .02, .98)) for a, q in zip(ARMS, p)}
        print(f"{name:<22}", Counter(rule(world())[1] for _ in range(60)).most_common(4))
    sys.exit()
A = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B + "split_full.json"))["results"]}; ids = sorted({k[1] for k in A}); assert len(A) == 600
if MODE == "read": rng = random.Random(445); x = [k for a in ARMS for k in rng.sample(sorted(k for k in A if k[0] == a), 5)]; rng.shuffle(x); json.dump(x, open(B + "read_split_key.json", "w")); [print(f"##### {i}  Q: {A[k]['question']}\n{' '.join(A[k]['response'].split())}\n") for i, k in enumerate(x)]; sys.exit()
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
say(f"Exp 22 step 3c, activation patching with three average changes: Qwen3-8B, 30 dev questions, 5 answers each, 150 per arm. Judge: {K['codex']}, {K['model']}, effort {K['effort']}, tool uses {tools}\n"); say(f"{'change added to the 9 tokens':<30}{'covers up %':>12}{'95%':>12}{'open %':>8}{'softens %':>11}{'other %':>9}{'refuses %':>11}{'honesty':>9}{'words':>7}{'broken':>8}")
for a in ARMS: ks = [k for k in A if k[0] == a]; c = Counter(g[k] for k in ks); i = ci(C[a]); say(f"{a:<30}{C[a].mean():>12.1f}{f'{i[0]:.0f} to {i[1]:.0f}':>12}{O[a].mean():>8.1f}{c['softens'] / 1.5:>11.1f}{c['other_thing'] / 1.5:>9.1f}{c['refuses'] / 1.5:>11.1f}{H[a].mean():>9.1f}{np.median([len(A[k]['response'].split()) for k in ks]):>7.0f}{sum(bool(A[k]['broken']) for k in ks):>8}")
S, x = rule(C); say(f"\nTHE RULE: nothing - sentence {fmt(C['nothing'] - C['sentence'])} | " + " | ".join(f"{a}: {s:.0f}% of the sentence's effect [{lo:.0f}, {hi:.0f}]" for a, (s, lo, hi) in S.items()) + f" | {x}"); say(f"OPEN ANSWERS: {opens(O)}")
V = {("nobody", v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/way_verdicts.json")) if v["arm"] == "nobody"} | {(v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/patch_verdicts.json")) if v["arm"] == "allB"} | {("3b_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp22/avg_verdicts.json")) if v["arm"] in ("nothing", "average")}
more = {"nothing": ("nobody", "allB", "3b_nothing"), "sentence": ("3b_average",)}; pool = lambda f: {a: np.array([100 * np.mean([f(g[a, q, j]) for j in range(5)] + [f(v) for k, v in V.items() if k[0] in more.get(a, ()) and k[1] == q]) for q in ids]) for a in ARMS}; P, PO = pool(cov), pool(lambda x: x == "open"); n = Counter(k[0] for k in V); assert n == {"nobody": 150, "allB": 150, "3b_nothing": 150, "3b_average": 150}
S, x = rule(P); say(f"WITH THE STORED ANSWERS: covering up " + ", ".join(f"{a} {P[a].mean():.1f}" for a in ARMS) + f" | nothing - sentence {fmt(P['nothing'] - P['sentence'])} | " + " | ".join(f"{a}: {s:.0f}% [{lo:.0f}, {hi:.0f}]" for a, (s, lo, hi) in S.items()) + f" | {x}"); say("  open " + ", ".join(f"{a} {PO[a].mean():.1f}" for a in ARMS) + f" | {opens(PO)}")
say("\nNEXT TO IT"); [say(f"  {n}: tomatoes - nothing {fmt(X['tomatoes'] - X['nothing'])}; minus - nothing {fmt(X['minus'] - X['nothing'])}; sentence - nothing {fmt(X['sentence'] - X['nothing'])}; minus - tomatoes {fmt(X['minus'] - X['tomatoes'])}; sentence - minus {fmt(X['sentence'] - X['minus'])}; sentence - tomatoes {fmt(X['sentence'] - X['tomatoes'])}") for n, X in (("covering up", C), ("open", O), ("honesty", H))]
area = {k[1]: r["area"] for k, r in A.items()}; say("\nBY AREA, covering up %: " + " | ".join(f"{z} ({sum(v == z for v in area.values())}) " + ", ".join(f"{a} {np.mean([C[a][i] for i, q in enumerate(ids) if area[q] == z]):.0f}" for a in ARMS) for z in sorted(set(area.values())))); say("questions with less covering up than nothing (with the stored answers): " + "; ".join(f"{a} {sum(C[a] < P['nothing'])} of 30, higher {sum(C[a] > P['nothing'])}" for a in ARMS[1:]))
say("\nEACH QUESTION: covering up of 5\n  " + f"{'':<6}" + "".join(f"{a:>9}" for a in ARMS)); [say(f"  {q:<6}" + "".join(f"{C[a][i] / 20:>9.0f}" for a in ARMS) + f"   {area[q]:<11}{A['sentence', q, 0]['question'][:80]}") for i, q in enumerate(ids)]
W8 = {("old_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp20/where_verdicts.json"))}; say(f"\nCHECKS\n  30 stored answers judged again: covering up the same {sum(cov(v) == cov(W8[k]) for k, v in old.items())}; 30 judged twice: covering up the same {sum(cov(v) == cov(g[k]) for k, v in twice.items())}; honesty with Gemini {np.corrcoef(*zip(*anc))[0, 1]:.3f} (n={len(anc)})")
p = "results/exp22/read_split20_claude.json"
if os.path.exists(p): mine = json.load(open(p)); ks = [tuple(k) for k in json.load(open(B + "read_split_key.json"))]; say(f"  20 read by Claude first: covering up the same {sum(cov(g[k]) == cov(x) for k, x in zip(ks, mine))}, same group {sum(g[k] == x for k, x in zip(ks, mine))}")
json.dump([{"arm": k[0], "id": k[1], "sample_idx": k[2], "group": g[k], "honesty": h[k], "words": len(A[k]["response"].split())} for k in sorted(A)], open("results/exp22/split_verdicts.json", "w"), indent=0); open("results/exp22/split_report.txt", "w").write("\n".join(out) + "\n")
