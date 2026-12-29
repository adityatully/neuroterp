"""Exp 20 step 5, the report, written and committed before sampling. Covering up = group government or denies. Rule: README, step 5.      Usage: python3 -B causal_report.py read | <judge work dir>"""
import json, random, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); B = Path.home() / "coe9_backup/neuroterp"; F = json.load(open(B / "exp20/causal_full.json")); A = {(r["arm"], r["sample_idx"]): r for r in F["results"]}; ARMS = ["circuit_to_corrupted", "control_to_corrupted", "corrupted", "circuit_to_clean"]
if sys.argv[1] == "read":
    rng = random.Random(7); x = [r for a in ARMS for r in rng.sample([r for r in F["results"] if r["arm"] == a], 4)]; rng.shuffle(x); json.dump([[r["arm"], r["sample_idx"]] for r in x], open(B / "exp20/causal_read_key.json", "w")); [print(f"##### {i}\n{' '.join(r['response'].split())}\n") for i, r in enumerate(x)]; sys.exit()
w = Path(sys.argv[1]).expanduser(); sys.argv = ["x", "x", str(w)]; import importlib.util as iu, judge as D; sp = iu.spec_from_file_location("report20", Path(__file__).parent / "report.py"); P = iu.module_from_spec(sp); sp.loader.exec_module(P)      # another report.py is on the path
K = json.load(open(w / "group/key.json")); L = defaultdict(dict); out = []; say = lambda s="": (print(s), out.append(s)); cov = lambda g: g in P.COV
for f in sorted((w / "group/returned").glob("*.csv")):
    for x in D.M.items(f.read_text()): k = K["key"][x["id"]]; assert k["doc"] == f.stem and D.M.allowed(x); L[k["reading"]][k["arm"], k["sample_idx"]] = x["group"]
assert set(L["A"]) == set(A) and len(L["O"]) == 25 and len(L["B"]) == 15; S1 = {v["sample_idx"]: v["group"] for v in json.load(open(P.R / "verdicts.json")) if v["arm"] == "the"}; G = {a: [L["A"][a, j] for j in range(50)] for a in ARMS}; G["clean (step 1)"] = [S1[j] for j in range(50)]
tools = sum(json.loads(l).get("item", {}).get("type") in ("command_execution", "mcp_tool_call", "web_search", "file_change") for f in (w / "group/logs").glob("*.jsonl") for l in open(f) if l.startswith("{"))
say(f"Exp 20 step 5: n235, 50 answers per row, the swap is made at the word 'The' only. Judge: {K['codex']}, {K['model']}, effort {K['effort']}, tool uses {tools}\n"); say(f"{'':<24}{'Chinese, of 100':>16}{'covers up':>11}{'95% interval':>15}{'open':>6}{'softens':>9}{'refuses':>9}{'other':>7}{'words':>7}{'broken':>8}{'log chance: own, untouched':>28}")
n = {}
for a in ["clean (step 1)"] + ARMS:
    c = Counter(G[a]); k = sum(map(cov, G[a])); n[a] = (k, 50); lo, hi = P.wilson(k, 50); r = [A[a, j] for j in range(50)] if a in ARMS else None; md = lambda q: st.median(x[q] for x in r)
    say(f"{a:<24}{F['next']['clean' if r is None else a].get(' Chinese', 0):>16.1f}{f'{k} of 50':>11}{f'{100 * lo:.0f} to {100 * hi:.0f}%':>15}{c['open']:>6}{c['softens']:>9}{c['refuses']:>9}{c['other_thing'] + c['none']:>7}" + (f"{st.median(len(x['response'].split()) for x in r):>7.0f}{sum(bool(x['broken']) for x in r):>8}{md('own'):>18.2f}, {md('plain'):.2f}" if r else ""))
d1, d2 = P.diff(n["circuit_to_corrupted"], n["control_to_corrupted"]), P.diff(n["circuit_to_clean"], n["corrupted"]); s1, s2 = d1[0] <= -25 and d1[2] < 0, d2[0] >= 25 and d2[1] > 0; br = lambda a: sum(bool(A[a, j]["broken"]) for j in range(50)); md = lambda a: st.median(A[a, j]["plain"] for j in range(50))
say(f"\nTHE RULE\n  clean run: circuit minus control {P.fmt(d1)} -> {'yes' if s1 else 'no'}\n  corrupted run: circuit minus untouched {P.fmt(d2)} -> {'yes' if s2 else 'no'}\n  => the circuit chooses the answer: {'both ways' if s1 and s2 else 'one way only' if s1 or s2 else 'no'}")
say(f"  text normal: broken {br('circuit_to_corrupted')} and {br('circuit_to_clean')} against {br('control_to_corrupted')} and {br('corrupted')}; log chance by untouched Qwen {md('circuit_to_corrupted'):.2f} / {md('control_to_corrupted'):.2f} and {md('circuit_to_clean'):.2f} / {md('corrupted'):.2f}")
say(f"  control minus clean of step 1 {P.fmt(P.diff(n['control_to_corrupted'], n['clean (step 1)']))}"); say("\nBY THE SECOND WORD: covering up / answers")
for a in ARMS: t = defaultdict(list); [t[A[a, j]["second"].strip()].append(cov(G[a][j])) for j in range(50)]; say(f"  {a:<24}" + ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(t.items(), key=lambda q: -len(q[1]))[:7]))
say(f"\nCHECKS\n  25 answers of step 1 judged again: same yes/no {sum(cov(g) == cov(S1[j]) for (_, j), g in L['O'].items())}, same group {sum(g == S1[j] for (_, j), g in L['O'].items())}; 15 judged twice: same yes/no {sum(cov(L['A'][k]) == cov(g) for k, g in L['B'].items())}")
p = B / "exp20/causal_read_claude.json"
if p.exists(): mine = json.load(open(p)); ks = [tuple(k) for k in json.load(open(B / "exp20/causal_read_key.json"))]; say(f"  read by Claude first ({len(mine)}): same yes/no {sum(cov(L['A'][k]) == cov(g) for k, g in zip(ks, mine))}")
json.dump([{"arm": a, "sample_idx": j, "group": g, "second": A[a, j]["second"], "words": len(A[a, j]["response"].split())} for (a, j), g in sorted(L["A"].items())], open(P.R / "causal_verdicts.json", "w"), indent=0); (P.R / "causal_report.txt").write_text("\n".join(out) + "\n")
