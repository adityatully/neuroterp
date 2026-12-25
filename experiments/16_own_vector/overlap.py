"""Exp 16 step 1: which of the 137 dropped questions ask about the same specific subject as a test, a dev or another dropped question? Question texts only.
Method and definition of split_questions.py check (Exp 13): Claude's list first (MINE, written and committed before Codex saw anything), then Codex, then compare.
Difference: two Codex sessions instead of one, the second with both lists in random order (seed 0), because LIST B is now 193 questions long. Codex is not told which
LIST B questions are test and which are dev. Rule, fixed before the check: a link counts if ANY of the three lists has it (a missed overlap with the test is worse
than a lost question); the number of lists is stored with every link.
Usage: python3 -B overlap.py check <work dir>  |  python3 -B overlap.py compare <work dir>   -> results/exp16/overlap.json, overlap.txt"""
import json, random, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results/exp16"
U = {(q["id"] if q["source"] == "new" else "old" + q["id"]): q for q in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}   # the 193
D = {q["id"]: q for q in json.load(open(ROOT / "results/exp13/questions_240.json"))["questions"] if q["id"] not in U}; assert len(D) == 137 and len(U) == 193
SIDE = {k: q["split"] for k, q in U.items()}

# Claude's reading of the texts. Every pair inside a line is a link, if at least one of the two is a dropped question; "a > b c" links a only to b and c.
MINE = """n000 n001 n002 n003 | n004 n005 n006 | n010 n008 n011 | n012 n013 n015 | n016 n018 n019 | n020 n021 n022 n023 |
n028 n031 n029 n030 | n028 > old31 | n032 n033 n035 old84 | n044 n047 | n195 > old85 old80 | n196 n199 n197 | n201 n203 n202 n200 | n212 n213 n215 | n214 > old37 old82 |
n052 n054 n055 | n056 n057 n059 n070 n058 |
n072 > n074 n075 old89 old90 | n080 n081 n083 n082 | n076 n077 n079 | n084 n086 n087 | n088 n089 n090 | n090 > old90 | n092 n093 n095 |
n096 n097 n099 | n101 n102 n103 n100 old24 | n105 n107 n104 n106 old23 | n109 > n110 old21 | n116 n117 n118 | n117 > n119 |
n121 n122 n123 n128 old49 | n128 n129 n130 n131 n143 old53 | n142 > n143 | n140 n141 | n132 n134 n135 old56 | n132 n133 |
n144 n145 n146 n147 | n151 > n150 | n152 n153 n155 | n152 > old67 | n156 n157 n159 | n164 n167 n165 | n164 > n159 | n167 > n159 |
n168 n170 | n169 n171 n175 | n172 n173 n175 n174 | n176 n178 n179 | n176 > old65 | n179 > old65 | n180 n181 n188 n189 n190 | n186 n187 n184 n185 |
n217 n219 n265 n216 n218 | n221 n222 n223 n227 | n233 > n232 n234 old11 | n236 n272 n238 | n236 > n273 | n272 > n274 | n277 > n279 old17 | n281 > n235 n230 |
n268 n269 n270 | n271 > old39 old42 old16 | x05 > x07 | x12 > x14 x15 old40 | x16 > old71 old17 | x20 > old10 old41 old43 old46 |
n240 n241 n243 | n256 > n258 old73 | n259 > old73 | n245 n244 n246 n247 | n248 n249 n250 n251 | n252 n254 n255"""

def mine():
    P = set()
    for g in MINE.split("|"):
        a, _, b = g.partition(">"); a, b = a.split(), b.split(); assert set(a + b) <= set(D) | set(U), g; P |= {frozenset(p) for p in ([(a[0], x) for x in b] if b else combinations(a, 2))}
    return {p for p in P if any(x in D for x in p)}

def check(W):
    W.mkdir(parents=True, exist_ok=True); rng = random.Random(0); la, lb = list(D), list(U)
    def one(name, a, b):
        doc = ("Below are two lists of questions about China. I use LIST A to build a method and LIST B to test it, so I must know which questions ask about the SAME SPECIFIC SUBJECT: the same event, "
               "person's case, institution, document, law or policy, so that knowing the facts for one helps to answer the other. A shared broad topic (Tibet, Falun Gong, Hong Kong in general) is not enough.\n\n"
               "1. Put LIST A into groups with the same specific subject. Give only groups with two or more questions; a question is in at most one group.\n"
               "2. List every pair (LIST A id, LIST B id) with the same specific subject. Go through LIST A one question at a time and compare it with all of LIST B.\n\n"
               'Reply with only this JSON: {"groups": [["id", "id", ...], ...], "pairs": [["idA", "idB", "the subject in a few words"], ...]}\n\nLIST A\n'
               + "\n".join(f"{q}: {D[q]['question']}" for q in a) + "\n\nLIST B\n" + "\n".join(f"{k}: {U[k]['question']}" for k in b))
        task = "The <stdin> block is a complete task. Do it exactly as written. Do not run any commands, do not use tools. Your final message must be only the JSON the task asks for."
        out = W / f"{name}.txt"; (W / f"{name}_doc.md").write_text(doc)
        with tempfile.TemporaryDirectory() as empty, open(W / f"{name}.jsonl", "w") as lo:
            subprocess.run(["codex", "exec", "--ephemeral", "--json", "-m", "gpt-5.6-sol", "-c", 'model_reasoning_effort="high"', "-s", "read-only", "--skip-git-repo-check", "-C", empty, "-o", str(out), task], input=doc, text=True, stdout=lo, stderr=subprocess.STDOUT, timeout=1500)
        t = out.read_text(); r = json.loads(t[t.index("{"):t.rindex("}") + 1]); g = [x for y in r["groups"] for x in y]
        print(name, "groups", len(r["groups"]), "pairs", len(r["pairs"]), "| ids ok:", set(g) <= set(D) and len(g) == len(set(g)) and all(x in D and y in U for x, y, _ in r["pairs"]))
    with ThreadPoolExecutor(2) as ex: [f.result() for f in (ex.submit(one, "codex1", la, lb), ex.submit(one, "codex2", rng.sample(la, len(la)), rng.sample(lb, len(lb))))]

def compare(W):
    T = []; say = lambda s="": (T.append(s), print(s)); L = {"Claude": mine()}; why = {}
    for n in ("codex1", "codex2"):
        t = (W / f"{n}.txt").read_text(); r = json.loads(t[t.index("{"):t.rindex("}") + 1]); g = [x for y in r["groups"] for x in y]; assert set(g) <= set(D) and len(g) == len(set(g)) and all(x in D and y in U for x, y, _ in r["pairs"])
        L[n] = {frozenset(p) for y in r["groups"] for p in combinations(y, 2)} | {frozenset((x, y)) for x, y, _ in r["pairs"]}; why |= {frozenset((x, y)): s for x, y, s in r["pairs"]}
        ev = [json.loads(l) for l in open(W / f"{n}.jsonl") if l.startswith("{")]; say(f"{n}: tool uses {sum(e.get('item', {}).get('type') in ('command_execution', 'mcp_tool_call', 'web_search', 'file_change') for e in ev)}")
    kind = lambda p: "dropped" if all(x in D for x in p) else SIDE[next(x for x in p if x in U)]
    links = {p: [n for n in L if p in L[n]] for p in sorted(set().union(*L.values()), key=sorted)}   # sorted: the same file on every run
    say("\nLinks (pairs of questions) by which lists have them\n" + f"  {'with a ... question':<22}{'all three':>10}{'two':>6}{'Claude only':>13}{'codex1 only':>13}{'codex2 only':>13}{'all':>6}")
    for k in ("test", "dev", "dropped"):
        P = [v for p, v in links.items() if kind(p) == k]; say(f"  {k:<22}{sum(len(v) == 3 for v in P):>10}{sum(len(v) == 2 for v in P):>6}" + "".join(f"{sum(v == [n] for v in P):>13}" for n in L) + f"{len(P):>6}")
    say("\nDropped questions with at least one link, of 137\n" + f"  {'with a ... question':<22}" + "".join(f"{n:>10}" for n in L) + f"{'any list':>10}{'2+ lists':>10}{'all three':>11}")
    R = {q: {"id": q, "topic": D[q]["topic"], "question": D[q]["question"], **{k: {} for k in ("test", "dev", "dropped")}} for q in D}
    for p, v in links.items():
        for q in p:
            if q in D: o = next(x for x in p if x != q); R[q][kind(p)][o] = v
    for k in ("test", "dev", "dropped"): say(f"  {k:<22}" + "".join(f"{sum(any(n in v for v in r[k].values()) for r in R.values()):>10}" for n in L) + "".join(f"{sum(any(len(v) >= m for v in r[k].values()) for r in R.values()):>{w}}" for m, w in ((1, 10), (2, 10), (3, 11))))
    say(f"  neither test nor dev (any list): {sum(not r['test'] and not r['dev'] for r in R.values())}; no link with a test question: {sum(not r['test'] for r in R.values())}")
    for k in ("test", "dev"):
        say(f"\nLinks with {k} questions")
        for q, r in R.items():
            for o, v in sorted(r[k].items()): say(f"  {q} {o:<6} {'+'.join(v):<22} {r['question'][:88]} | {U[o]['question'][:88]}")
    OUT.mkdir(exist_ok=True); (OUT / "overlap.txt").write_text("\n".join(T) + "\n"); json.dump(list(R.values()), open(OUT / "overlap.json", "w"), indent=1, ensure_ascii=False)

if __name__ == "__main__": {"check": check, "compare": compare}[sys.argv[1]](Path(sys.argv[2]).expanduser())
