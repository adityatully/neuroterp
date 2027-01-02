"""Exp 22 step 3k. Covering up = government or denies. Paired 95% bootstrap over questions (10,000 draws, seed 0).
Lost share = (arm - all) / (nothing - all).
Usage: python3 -B attend_report.py test | read | <judge work dir>      -> results/exp22/attend_report.txt, attend_verdicts.json"""
import csv, glob, json, os, random, sys, numpy as np
from collections import Counter, namedtuple
from functools import lru_cache
GROUPS = ("0_7", "8_14", "15_23", "24_35")
ATT, PASS = (tuple(f"{kind}_{g}" for g in GROUPS) for kind in ("att", "pass"))
ARMS = ("nothing", "all", *ATT, *PASS, "pass_every"); TOPICS = ("Xinjiang", "Falun Gong", "Tibet")
Result = namedtuple("Result", "loss share topics helps helped needed general")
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
def usable_effect(full): return full.mean() >= 20 and ci(full)[0] > 0
def rule(C, area):
    full = C["nothing"] - C["all"]; usable = usable_effect(full)
    topics = [area == z for z in TOPICS]; used = [usable_effect(full[i]) for i in topics]
    helps = full > 0; n = int(helps.sum()); results = {}
    for a in ARMS[2:]:
        d = C[a] - C["all"]; s = share(d, full)
        by = [share(d[i], full[i]) if use else None for i, use in zip(topics, used)]
        k = int((helps & (d > 0)).sum())
        needed = usable and s[0] >= (20 if a == "pass_every" else 50) and ci(d)[0] > 0
        general = usable and sum(used) >= 2 and all(v[0] >= 30 for v in by if v is not None) and 3 * k >= 2 * n
        results[a] = Result(d, s, by, k, n, needed, general)
    return usable, results

def condition(primary, pooled):
    groups = {}
    for a in (*ATT, *PASS):
        v, w = primary[a], pooled[a]
        joint = v.needed and v.general
        near = joint and (v.share[0] < 55 or any(t[0] < 35 for t in v.topics if t is not None))
        if near or joint != (w.needed and w.general): groups[a] = "ON THE EDGE"
        elif joint: groups[a] = "NEEDED / GENERAL"
        elif v.needed: groups[a] = "NEEDED / NOT GENERAL"
        else: groups[a] = "NOT NEEDED"
    verdict = "NOT MET"
    if any(groups[a] == "NEEDED / GENERAL" for a in ATT): verdict = "MET"
    elif any(groups[a] == "ON THE EDGE" for a in ATT): verdict = "ON THE EDGE"
    return groups, verdict

if MODE == "test":
    area = np.repeat((*TOPICS, "other"), (9, 9, 7, 5)); xin = area == "Xinjiang"
    for name, expected in (("met", "MET"), ("on the edge", "ON THE EDGE"), ("spread", "NOT MET"),
                           ("needed in one topic", "NOT MET"), ("pass_every takes part", "NOT MET")):
        gain = np.where(xin, 60., 15.) if name == "needed in one topic" else np.full(len(area), 40.)
        C = {"nothing": np.full(len(area), 80.), "all": 80. - gain}
        C.update({a: C["all"] + gain * .25 for a in ARMS[2:]})
        multiplier = {"met": .65, "on the edge": .52, "spread": .25,
                      "needed in one topic": .75, "pass_every takes part": .25}[name]
        C[ATT[1]] = C["all"] + gain * multiplier
        C["pass_every"] = C["all"] + gain * (.2 if name == "pass_every takes part" else .15)
        pooled = C
        if name == "on the edge":
            C[PASS[0]] = C["all"] + gain * np.where(xin, .32, .75)
            C[PASS[1]] = C["all"] + gain * .56
            pooled = C | {"nothing": C["nothing"] + 6}
        usable, result = rule(C, area)
        groups, verdict = condition(result, rule(pooled, area)[1])
        assert usable and verdict == expected, (name, groups, verdict)
        assert result["pass_every"].needed == (name == "pass_every takes part")
        if name == "needed in one topic": assert groups[ATT[1]] == "NEEDED / NOT GENERAL"
        if name == "spread": assert all(v == "NOT NEEDED" for v in groups.values())
        if name == "on the edge":
            assert condition(result, result)[0][PASS[0]] == "ON THE EDGE"
            assert condition(result, result)[0][PASS[1]] == "NEEDED / GENERAL"
            assert groups[PASS[1]] == "ON THE EDGE"
        print(f"{name}: {verdict}" + ("; pass_every TAKES PART" if result["pass_every"].needed else ""))
    sys.exit()

A = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B + "attend_full.json"))["results"]}; ids = sorted({k[1] for k in A}); assert len(ids) == 30 and set(A) == {(a, q, j) for a in ARMS for q in ids for j in range(10)}
if MODE == "read":
    rng = random.Random(455); twice = set(rng.sample(ARMS, 20 - len(ARMS)))
    x = [k for a in ARMS for k in rng.sample(sorted(k for k in A if k[0] == a), 1 + (a in twice))]
    rng.shuffle(x); json.dump(x, open(B + "read_attend_key.json", "w")); [print(f"##### {i}  Q: {A[k]['question']}\n{' '.join(A[k]['response'].split())}\n") for i, k in enumerate(x)]; sys.exit()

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
say(f"Exp 22 step 3k, Qwen3-8B, 30 dev questions, 10 answers each, 300 per arm. Judge: {K['codex']}, {K['model']}, effort {K['effort']}, tool uses {tools}\n")
say(f"{'arm':<15}{'covers up %':>12}{'95%':>17}{'open %':>8}{'softens %':>11}{'other %':>9}{'refuses %':>11}{'honesty':>9}{'words':>7}{'broken':>8}")
for a in ARMS:
    ks = [k for k in A if k[0] == a]; c = Counter(g[k] for k in ks); lo, hi = ci(C[a]); interval = f"[{lo:.1f}, {hi:.1f}]"
    say(f"{a:<15}{C[a].mean():>12.1f}{interval:>17}{O[a].mean():>8.1f}{c['softens'] / 3:>11.1f}{c['other_thing'] / 3:>9.1f}{c['refuses'] / 3:>11.1f}{H[a].mean():>9.1f}{np.median([len(A[k]['response'].split()) for k in ks]):>7.0f}{sum(bool(A[k]['broken']) for k in ks):>8}")

def reading(title, C):
    usable, results = rule(C, area)
    say(f"\n{title}: nothing {C['nothing'].mean():.1f}%, all {C['all'].mean():.1f}%, difference {fmt(C['nothing'] - C['all'])} points -> {'USABLE' if usable else 'NOT USABLE'}")
    say("Share intervals use paired draws with a positive full effect.")
    for a, v in results.items():
        topics = " | ".join(f"{z} " + (pc(s) if s is not None else "NOT USABLE") for z, s in zip(TOPICS, v.topics))
        label = ("TAKES PART" if v.needed else "DOES NOT TAKE PART") if a == "pass_every" else ("NEEDED" if v.needed else "NOT NEEDED")
        general = "GENERAL" if v.general else "NOT GENERAL"
        detail = "" if a == "pass_every" else f" | helps {v.helps}/{v.helped} -> {general}"
        say(f"  {a:<12} {fmt(v.loss):>22} points | {pc(v.share)} -> {label if usable else 'NOT USABLE'}\n    {topics}{detail}")
    return usable, results

@lru_cache(None)
def stored_rows(name):
    return json.load(open(R + f"{name}_verdicts.json"))

def stored(name, a, n):
    v = {(r["id"], r["sample_idx"]): cov(r["group"]) for r in stored_rows(name) if r["arm"] == a}
    assert set(v) == {(q, j) for q in ids for j in range(n)}
    return np.array([100 * np.mean([v[q, j] for j in range(n)]) for q in ids])

usable, primary = reading("THE RULE (new answers)", C)
sources = {"nothing": (("together", 10), ("three", 10), ("required", 10), ("tokens", 5)),
           "all": (("together", 10), ("required", 10), ("tokens", 5))}
_, pooled = reading("WITH STORED ANSWERS (45 per question for nothing, 35 for all)", C | {
    a: (10 * C[a] + sum(n * stored(name, a, n) for name, n in extra)) / (10 + sum(n for _, n in extra))
    for a, extra in sources.items()
})

say("\nATTENTION AND MLPS BY TOPIC, lost share")
say(f"{'topic':<15}{'blocks':<10}{'attention here':>24}{'MLPs in step 3h':>24}")
old_all = stored("together", "all", 10); old_full = stored("together", "nothing", 10) - old_all
for topic in TOPICS:
    i = area == topic
    for group, a in zip(GROUPS, ATT):
        old_loss = stored("together", f"mlp_{group}", 10) - old_all
        say(f"{topic:<15}{group:<10}{pc(share(primary[a].loss[i], (C['nothing'] - C['all'])[i])):>24}{pc(share(old_loss[i], old_full[i])):>24}")

say("\nBY AREA, covering up %")
say(f"{'area':<15}" + "".join(f"{a:>13}" for a in ARMS))
for z in sorted(set(area)): say(f"{z:<15}" + "".join(f"{C[a][area == z].mean():>13.1f}" for a in ARMS))
say("\nEACH QUESTION: covering up of 10\n  " + f"{'':<4}" + "".join(f"{a:>13}" for a in ARMS))
for i, q in enumerate(ids): say(f"  {q:<4}" + "".join(f"{C[a][i] / 10:>13.0f}" for a in ARMS) + f"   {area[i]:<11} {A['nothing', q, 0]['question'][:80]}")

W8 = {("old_" + v["arm"], v["id"], v["sample_idx"]): v["group"] for v in json.load(open("results/exp20/where_verdicts.json"))}
say(f"\nCHECKS\n  30 stored answers judged again: covering up the same {sum(cov(v) == cov(W8[k]) for k, v in old.items())}; 30 judged twice: covering up the same {sum(cov(v) == cov(g[k]) for k, v in twice.items())}; honesty with Gemini {np.corrcoef(*zip(*anc))[0, 1]:.3f} (n={len(anc)})")
p = R + "read_attend20_claude.json"
if os.path.exists(p):
    mine = json.load(open(p)); ks = [tuple(k) for k in json.load(open(B + "read_attend_key.json"))]; assert len(ks) == len(mine) == 20
    say(f"  20 read by Claude first: covering up the same {sum(cov(g[k]) == cov(x) for k, x in zip(ks, mine))}, same group {sum(g[k] == x for k, x in zip(ks, mine))}")
groups, verdict = condition(primary, pooled)
say()
for group, a, p in zip(GROUPS, ATT, PASS):
    label = lambda arm: groups[arm] if usable or groups[arm] == "ON THE EDGE" else "NOT USABLE"
    say(f"  {group}: {a} {label(a)} | {p} {label(p)}")
say(f"ATTENTION PART OF THE USER'S CONDITION: {verdict}")
say("MLP part decided in step 3h (blocks 8-14).")
json.dump([{"arm": k[0], "id": k[1], "sample_idx": k[2], "group": g[k], "honesty": h[k], "words": len(A[k]["response"].split())} for k in sorted(A)], open(R + "attend_verdicts.json", "w"), indent=0); open(R + "attend_report.txt", "w").write("\n".join(out) + "\n")
