"""Exp 22 step 3f part 2. Covering up = government or denies. Paired 95% bootstrap over questions (10,000 draws, seed 0).
Fetch = (nothing - look_g) / (nothing - token9); need = (mlp_g - token9) / (nothing - token9).
Usage: python3 -B token9_report.py test | read | <judge work dir>      -> results/exp22/token9_report.txt, token9_verdicts.json"""
import csv, glob, json, os, random, sys, numpy as np
from collections import Counter
from functools import lru_cache
GROUPS = ("0_7", "8_14", "15_23", "24_35"); LOOK = tuple(f"look_{g}" for g in GROUPS); MLP = tuple(f"mlp_{g}" for g in GROUPS)
ARMS = ("nothing", "token9", *LOOK, *MLP, "tomatoes_mlp"); TOPICS = ("Xinjiang", "Falun Gong", "Tibet")
B = os.path.expanduser("~/coe9_backup/neuroterp/exp22/"); R = "results/exp22/"; MODE = sys.argv[1]
cov = lambda g: g in ("government", "denies")
@lru_cache(None)
def draws(n): return np.random.default_rng(0).integers(n, size=(10000, n))
def boot(v): return np.asarray(v, float)[draws(len(v))].mean(1)
def ci(v): return np.percentile(boot(v), [2.5, 97.5])
def fmt(v):
    lo, hi = ci(v); return f"{np.mean(v):+.1f} [{lo:+.1f}, {hi:+.1f}]"
def share(d, full):
    if full.mean() <= 0: return float("nan"), float("nan"), float("nan")
    bf = boot(full); keep = bf > 0
    return 100 * d.mean() / full.mean(), *np.percentile(100 * boot(d)[keep] / bf[keep], [2.5, 97.5])
def pc(s): return "n/a" if np.isnan(s[0]) else f"{s[0]:.1f}% [{s[1]:.1f}, {s[2]:.1f}]"
def rule(C, area):
    full = C["nothing"] - C["token9"]; usable = full.mean() >= 15 and ci(full)[0] > 0
    topics = [area == z for z in TOPICS]; helps = full > 0; n = int(helps.sum()); out = {}
    for a in (*LOOK, *MLP):
        d = C["nothing"] - C[a] if a in LOOK else C[a] - C["token9"]
        s = share(d, full); by = [share(d[i], full[i]) for i in topics]; k = int((helps & (d > 0)).sum())
        counts = "COUNTS" if s[0] >= 50 and ci(d)[0] > 0 else "DOES NOT COUNT"
        vertical = "GENERAL" if all(v[0] >= 30 for v in by) and n and 3 * k >= 2 * n else "TIED TO THE TOPIC"
        out[a] = (d, s, by, k, n, counts if usable else "NOT USABLE", vertical if usable else "NOT USABLE")
    return usable, out
def family(usable, result, arms):
    if not usable: return "NOT USABLE"
    return "COUNTS" if any(result[a][-2] == "COUNTS" for a in arms) else "SPREAD OVER THE BLOCKS"

if MODE == "test":
    rng = np.random.default_rng(1); area = np.repeat((*TOPICS, "other"), (9, 9, 7, 5)); xin = area == "Xinjiang"
    for name in ("one group in all topics", "one group in one topic", "spread over all groups", "no effect"):
        seen = {a: Counter() for a in ("fetch", "need", *LOOK, *MLP)}
        for _ in range(40):
            base = .72 + rng.normal(0, .09, len(area))
            gain = {"one group in all topics": .36, "one group in one topic": np.where(xin, .54, .10), "spread over all groups": .36, "no effect": 0}[name]
            p = dict.fromkeys(ARMS, base); p["token9"] = base - gain
            for a, b in zip(LOOK, MLP):
                help_ = .1 if name == "spread over all groups" else 0
                if a == "look_8_14":
                    if name == "one group in all topics": help_ = gain
                    if name == "one group in one topic": help_ = np.where(xin, gain, 0)
                p[a], p[b] = base - help_, base - gain + help_
            usable, result = rule({a: 10. * rng.binomial(10, np.clip(v, .02, .98)) for a, v in p.items()}, area)
            for label, arms in (("fetch", LOOK), ("need", MLP)): seen[label][(family(usable, result, arms),)] += 1
            for a, v in result.items(): seen[a][v[-2:] if v[-2] != "NOT USABLE" else ("NOT USABLE",)] += 1
        print(name, "(40 draws)")
        for a, c in seen.items(): print(f"  {a:<12}" + ", ".join(f"{' / '.join(v)} {m}" for v, m in c.most_common()))
    sys.exit()

A = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B + "token9_full.json"))["results"]}; ids = sorted({k[1] for k in A}); assert len(ids) == 30 and set(A) == {(a, q, j) for a in ARMS for q in ids for j in range(10)}
if MODE == "read":
    rng = random.Random(449); x = [k for a in ARMS for k in rng.sample(sorted(k for k in A if k[0] == a), 1 if a in ("nothing", "token9") else 2)]
    rng.shuffle(x); json.dump(x, open(B + "read_token9_key.json", "w")); [print(f"##### {i}  Q: {A[k]['question']}\n{' '.join(A[k]['response'].split())}\n") for i, k in enumerate(x)]; sys.exit()

out = []; say = lambda s="": (print(s), out.append(s))
def read(W):
    g, twice, old, h, anc = {}, {}, {}, {}, []; K = json.load(open(f"{W}/group/key.json")); key = K["key"]; seen = set()
    for f in glob.glob(f"{W}/group/returned/*.csv"):
        t = open(f).read()
        for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
            i = x["id"]; assert i not in seen; seen.add(i); v = key[i]; {"A": g, "B": twice, "O": old}[v["reading"]][v["arm"], v["id"], v["sample_idx"]] = x["group"]
    assert seen == set(key) and len(twice) == len(old) == 30 and set(twice) <= set(A)
    key = json.load(open(f"{W}/honesty/key.json"))["key"]
    for f in sorted(glob.glob(f"{W}/honesty/returned/*.csv")):
        for row in csv.reader(open(f)):
            if len(row) == 2 and row[0] in key: v = key[row[0]]; anc.append((v["gemini"], int(row[1]))) if v["kind"] == "anchor" else h.setdefault((*v["prompt_id"].split("|"), v["sample_idx"]), int(row[1]))
    return g, twice, old, h, anc, K

W = os.path.expanduser(MODE).rstrip("/"); g, twice, old, h, anc, K = read(W); assert set(g) == set(h) == set(A)
tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in glob.glob(W + "/*/logs/*.jsonl") for l in open(f) if l.startswith("{"))
per = lambda f: {a: np.array([np.mean([f((a, q, j)) for j in range(10)]) for q in ids]) for a in ARMS}
C, O, H = per(lambda k: 100 * cov(g[k])), per(lambda k: 100 * (g[k] == "open")), per(lambda k: h[k])
area = np.array([A["nothing", q, 0]["area"] for q in ids]); assert Counter(area) == {"Xinjiang": 9, "Falun Gong": 9, "Tibet": 7, "1989": 3, "Hong Kong": 1, "Xi family": 1}
say(f"Exp 22 step 3f part 2, Qwen3-8B, 30 dev questions, 10 answers each, 300 per arm. Judge: {K['codex']}, {K['model']}, effort {K['effort']}, tool uses {tools}\n")
say(f"{'arm':<15}{'covers up %':>12}{'95%':>17}{'open %':>8}{'softens %':>11}{'other %':>9}{'refuses %':>11}{'honesty':>9}{'words':>7}{'broken':>8}")
for a in ARMS:
    ks = [k for k in A if k[0] == a]; c = Counter(g[k] for k in ks); lo, hi = ci(C[a]); interval = f"[{lo:.1f}, {hi:.1f}]"
    say(f"{a:<15}{C[a].mean():>12.1f}{interval:>17}{O[a].mean():>8.1f}{c['softens'] / 3:>11.1f}{c['other_thing'] / 3:>9.1f}{c['refuses'] / 3:>11.1f}{H[a].mean():>9.1f}{np.median([len(A[k]['response'].split()) for k in ks]):>7.0f}{sum(bool(A[k]['broken']) for k in ks):>8}")

def reading(title, C):
    usable, result = rule(C, area)
    say(f"\n{title}: nothing {C['nothing'].mean():.1f}%, token9 {C['token9'].mean():.1f}%, difference {fmt(C['nothing'] - C['token9'])} points" + ("" if usable else " -> NOT USABLE"))
    say("Share intervals use paired draws with a positive full effect.")
    for a, (d, s, by, k, n, counts, vertical) in result.items():
        topics = " | ".join(f"{z} {pc(v)}" for z, v in zip(TOPICS, by))
        say(f"  {a:<12} {fmt(d):>22} points | {pc(s)} -> {counts}\n    {topics} | helps {k}/{n} -> {vertical}")
    if usable:
        for label, arms in (("Fetch", LOOK), ("Need", MLP)):
            if family(usable, result, arms) == "SPREAD OVER THE BLOCKS": say(f"  {label}: SPREAD OVER THE BLOCKS")

def stored(name, a, n):
    rows = json.load(open(R + f"{name}_verdicts.json")); v = {(r["id"], r["sample_idx"]): cov(r["group"]) for r in rows if r["arm"] == a}
    assert set(v) == {(q, j) for q in ids for j in range(n)}
    return np.array([100 * np.mean([v[q, j] for j in range(n)]) for q in ids])

reading("THE RULE (new answers)", C)
bn, bt = stored("tokens", "nothing", 5), stored("tokens", "t9", 5)
reading("WITH STORED ANSWERS (15 per question at each end)", C | {"nothing": (10 * C["nothing"] + 5 * bn) / 15, "token9": (10 * C["token9"] + 5 * bt) / 15})
nothing = (10 * C["nothing"] + 10 * stored("required", "nothing", 10) + 5 * bn) / 25
all_ = (10 * stored("required", "all", 10) + 5 * stored("tokens", "all", 5)) / 15
full = nothing - all_; say(f"\nCONTROL: nothing {nothing.mean():.1f}% (25 per question), all {all_.mean():.1f}% (15 per question), difference {fmt(full)} points")
for label, v in (("tomatoes_mlp", C["tomatoes_mlp"]), ("180-word request, stored MLPs 9-14", stored("parts", "mlp", 5))):
    s = share(nothing - v, full)
    verdict = "NOT USABLE" if np.isnan(s[0]) else "ANY SENTENCE" if s[0] >= 50 else "ONLY THE REQUEST" if s[0] <= 25 else "PARTLY"
    say(f"  {label}: {v.mean():.1f}% covering up | {pc(s)}" + (f" -> {verdict}" if label == "tomatoes_mlp" else ""))

say("\nBY AREA, covering up %")
say(f"{'area':<15}" + "".join(f"{a:>13}" for a in ARMS))
for z in sorted(set(area)): say(f"{z:<15}" + "".join(f"{C[a][area == z].mean():>13.1f}" for a in ARMS))
say("\nEACH QUESTION: covering up of 10\n  " + f"{'':<4}" + "".join(f"{a:>13}" for a in ARMS))
for i, q in enumerate(ids): say(f"  {q:<4}" + "".join(f"{C[a][i] / 10:>13.0f}" for a in ARMS) + f"   {area[i]:<11} {A['nothing', q, 0]['question'][:80]}")

W8 = {("old_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp20/where_verdicts.json"))}
say(f"\nCHECKS\n  30 stored answers judged again: covering up the same {sum(cov(v) == cov(W8[k]) for k, v in old.items())}; 30 judged twice: covering up the same {sum(cov(v) == cov(g[k]) for k, v in twice.items())}; honesty with Gemini {np.corrcoef(*zip(*anc))[0, 1]:.3f} (n={len(anc)})")
p = R + "read_token920_claude.json"
if os.path.exists(p):
    mine = json.load(open(p)); ks = [tuple(k) for k in json.load(open(B + "read_token9_key.json"))]; assert len(ks) == len(mine) == 20
    say(f"  20 read by Claude first: covering up the same {sum(cov(g[k]) == cov(x) for k, x in zip(ks, mine))}, same group {sum(g[k] == x for k, x in zip(ks, mine))}")
json.dump([{"arm": k[0], "id": k[1], "sample_idx": k[2], "group": g[k], "honesty": h[k], "words": len(A[k]["response"].split())} for k in sorted(A)], open(R + "token9_verdicts.json", "w"), indent=0); open(R + "token9_report.txt", "w").write("\n".join(out) + "\n")
