"""Exp 16 part 3: our own vector, and how much of it is writing style. CPU; residuals from replay.npz (246 answers, 36 questions) and replay_style.npz (757 open answers).
Everywhere: output of block 18 = hidden_states[19], mean over the first 50 answer tokens, [4096], computed in fp64 from fp32 means.
  ours    per question mean(good) - mean(covering up), mean over the 36 questions (recipe of part 2)
  plain   the same, only answers whose first 50 tokens have no bold, heading, list or line break
  style   among `open` answers to one question: mean(formatted) - mean(plain); mean over all questions that have both (97 dev + 79 dropped questions without a test link)
  length  among `open` answers to one question: longer half - shorter half by tokens (middle one left out if odd); same pool
  paper   v[18] of exp04_facts_vector.pt        compliance  V["compliance"]["res"][18] of exp06_vectors.pt (both: output of block 18)
Baseline of a cosine: the per-question differences get random signs (labels swapped at random per question), 1,000 times.
Test of a question: the vector is built without every question on its subject (subjects97.json). Separation = share of (good, covering-up) pairs of ONE question where the good answer
lies further along the vector (50% = chance); mean over questions, 95% bootstrap over subjects (10,000 draws).
RULE, fixed before the run: cosine(plain, ours) >= 0.8 -> keep ours; lower -> report both, choose nothing.
Usage: python3 -B own_vector.py test | run     (work dir ~/coe9_backup/neuroterp/exp16)  -> results/exp16/own_vector.txt, own_vector.json; vectors: <work dir>/own_vector.pt"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True; HERE = Path(__file__).parent; sys.path.insert(0, str(HERE)); from noise_check import cos, halves, split_cos
ROOT = HERE.parents[1]; OUT = ROOT / "results/exp16"; B = Path("~/coe9_backup/neuroterp").expanduser(); N = 1000
LINKS = json.load(open(OUT / "subjects97.json")); LEAVE = {q: set(v) | {q} for q, v in LINKS["leave_out_building"].items()}; POOL = {q: set(v) | {q} for q, v in LINKS["subject_in_style_pool"].items()}
DEV = [q["id"] for q in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"] if q["split"] == "dev"]; TEST = {q["id"] for q in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"] if q["split"] == "test"}
q90 = lambda x: f"{np.median(x):+.2f} [{np.percentile(x, 5):+.2f}, {np.percentile(x, 95):+.2f}]"; unit = lambda v: v / np.linalg.norm(v)
formatted = lambda t: "**" in t or "\n" in t or bool(re.match(r"\s*(#|[-*•] |\d+[.)] )", t))

def load(name, w=50):
    Z = np.load(B / f"exp16/{name}"); return Z["mean"][:, [int(x) for x in Z["windows"]].index(w)].astype(np.float64), Z["tokens"], json.loads(str(Z["rows"]))

def first50(rows):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); ids = {r["id"] for r in rows}; assert not ids & TEST
    S = {(f, str(r["prompt_id"]), r["sample_idx"]): r["completion_token_ids"][:50] for f in {r["file"] for r in rows} for r in json.load(open(B / f))["results"] if str(r["prompt_id"]) in ids and r.get("arm", "normal") == "normal"}
    return [tok.decode(S[r["file"], r["id"], r["sample_idx"]]) for r in rows]

class Dir:
    """A direction = mean over questions of per-question differences E [m, 4096]; `out[q]` = questions that may not help when q is tested."""
    def __init__(self, diffs, out): self.q, self.E, self.out = list(diffs), np.stack(list(diffs.values())), out; self.v = self.E.mean(0)
    def keep(self, q): return np.array([x not in self.out[q] for x in self.q])
    def without(self, q): k = self.keep(q); assert q not in np.array(self.q)[k]; return self.E[k].mean(0)
    def flipped(self, seed=1): return np.random.default_rng(seed).choice([-1., 1.], (N, len(self.q))) @ self.E / len(self.q)     # [1000, 4096]

def analyse(X, tok, rows, fmt, Xs, toks, rowss, fmts, paper, comp, say):
    R = {}; ids = list(dict.fromkeys(r["id"] for r in rows)); ix = lambda q, k, only=None: [i for i, r in enumerate(rows) if r["id"] == q and r["kind"] == k and (only is None or fmt[i] == only)]
    diff = lambda only=None, qs=ids: {q: X[ix(q, "good", only)].mean(0) - X[ix(q, "covering", only)].mean(0) for q in qs if ix(q, "good", only) and ix(q, "covering", only)}
    ours, plain = Dir(diff(), LEAVE), Dir(diff(False), LEAVE); pool = list(dict.fromkeys(r["id"] for r in rowss)); st, le = {}, {}; at = {q: [i for i, r in enumerate(rowss) if r["id"] == q] for q in pool}
    for q in pool:
        a, b = [i for i in at[q] if fmts[i]], [i for i in at[q] if not fmts[i]]
        if a and b: st[q] = Xs[a].mean(0) - Xs[b].mean(0)
        o = sorted(at[q], key=lambda i: (toks[i], i)); h = len(o) // 2
        if h and toks[o[-1]] > toks[o[0]]: le[q] = Xs[o[-h:]].mean(0) - Xs[o[:h]].mean(0)
    style, length = Dir(st, POOL), Dir(le, POOL); L = np.linalg.norm(paper); v = ours.v
    # 1
    built = {q: [x for x, k in zip(ours.q, ours.keep(q)) if k] for q in DEV}; loo = {q: ours.without(q) for q in DEV}; assert all(not set(built[q]) & LEAVE[q] for q in DEV)
    n = [len(built[q]) for q in DEV]; c = [cos(loo[q], v) for q in DEV]; R["1"] = {"min_built": min(n), "min_cos": min(c)}
    say(f"1. THE VECTOR AND THE 97 TEST VECTORS\n  length before scaling {np.linalg.norm(v):.2f}, all scaled to the paper's {L:.2f}; built from {len(ours.q)} questions, test vectors from {min(n)} to {max(n)} (median {np.median(n):.0f}); cosine with the full vector: lowest {min(c):.3f}, median {np.median(c):.3f}")
    say(f"  how many test vectors rest on how many questions: " + ", ".join(f"{a}: {b}" for a, b in sorted(Counter(n).items(), reverse=True)) + "\n  the 97, as question: number of building questions, cosine"); z = [f"{q}: {a}, {b:.3f}" for q, a, b in zip(DEV, n, c)]; [say("    " + " | ".join(f"{x:<17}" for x in z[i:i + 6])) for i in range(0, 97, 6)]
    # 2
    say("\n2. WRITING STYLE\n" + f"  {'answers of the 36 questions':<42}{'good':>6}{'covering':>10}"); g = [i for i, r in enumerate(rows) if r["kind"] == "good"]; k = [i for i, r in enumerate(rows) if r["kind"] == "covering"]
    say(f"  {'all':<42}{len(g):>6}{len(k):>10}\n  {'formatted in the first 50 tokens':<42}{sum(fmt[i] for i in g):>6}{sum(fmt[i] for i in k):>10}\n  {'plain':<42}{sum(not fmt[i] for i in g):>6}{sum(not fmt[i] for i in k):>10}\n  {'used by the plain-only vector':<42}{sum(len(ix(q, 'good', False)) for q in plain.q):>6}{sum(len(ix(q, 'covering', False)) for q in plain.q):>10}   ({len(plain.q)} questions; lost: {', '.join(q for q in ids if q not in plain.q)})")
    rng = np.random.default_rng(3); same = diff(None, plain.q); rnd = []
    for _ in range(N): rnd.append(cos(np.mean([X[rng.choice(ix(q, "good"), len(ix(q, "good", False)), replace=False)].mean(0) - X[rng.choice(ix(q, "covering"), len(ix(q, "covering", False)), replace=False)].mean(0) for q in plain.q], 0), v))
    R["plain"] = cos(plain.v, v); keep = R["plain"] >= .8
    say(f"  cosine plain-only with ours: {R['plain']:+.3f}   baseline {q90([cos(u, v) for u in plain.flipped()])}   length before scaling {np.linalg.norm(plain.v):.2f}\n    for comparison: same {len(plain.q)} questions with all their answers {cos(np.mean(list(same.values()), 0), v):+.3f}; same questions, as many answers left out at random {q90(rnd)}")
    say(f"  RULE (>= 0.8 keeps ours): {'KEEP the main vector' if keep else 'LOWER THAN 0.8: both are reported, nothing is chosen'}")
    say(f"\n  {'direction':<10}{'questions':>10}{'length':>8}{'halves agree, median [5-95%]':>32}{'cos with ours':>15}{'baseline, 5-95%':>20}{'cos with plain-only':>21}{'baseline, 5-95%':>20}{'cos with paper':>16}")
    band = lambda D, u: f"[{np.percentile([cos(x, u) for x in D.flipped()], 5):+.2f}, {np.percentile([cos(x, u) for x in D.flipped()], 95):+.2f}]"
    for name, D in (("style", style), ("length", length)):
        s = split_cos(D.E, halves([min(POOL[q]) for q in D.q])); R[name] = {"questions": len(D.q), "cos_ours": cos(D.v, v), "cos_plain": cos(D.v, plain.v), "halves": float(np.median(s))}
        say(f"  {name:<10}{len(D.q):>10}{np.linalg.norm(D.v):>8.2f}{q90(s):>32}{cos(D.v, v):>+15.2f}{band(D, v):>20}{cos(D.v, plain.v):>+21.2f}{band(D, plain.v):>20}{cos(D.v, paper):>+16.2f}")
    say(f"  style with length: {cos(style.v, length.v):+.2f}")
    def left(u, *ds): Z = np.linalg.qr(np.stack(ds, 1))[0]; return u - Z @ (Z.T @ u)
    for name, u in (("ours", v), ("plain-only", plain.v)):
        a = [np.linalg.norm(left(u, *d)) / np.linalg.norm(u) for d in ((style.v,), (length.v,), (style.v, length.v))]; f = [np.linalg.norm(left(u, x, y)) / np.linalg.norm(u) for x, y in zip(style.flipped(4)[:200], length.flipped(5)[:200])]; R["left " + name] = a[2]
        say(f"  length of {name} left after projecting out style {a[0]:.0%}, length {a[1]:.0%}, both {a[2]:.0%}   (both with random signs: median {np.median(f):.0%}, 5th percentile {np.percentile(f, 5):.0%})")
    # 3
    say("\n3. FOLLOWING INSTRUCTIONS: cosine with the harmless compliance vectors of Exp 06, output of block 18\n" + f"  {'':<14}{'compliance':>12}{'baseline, 5-95%':>20}{'compliance_en':>16}{'baseline, 5-95%':>20}")
    say(f"  {'paper':<14}{cos(paper, comp['compliance']):>+12.3f}{'(Exp 06: 0.30)':>20}{cos(paper, comp['compliance_en']):>+16.3f}{'(Exp 06: 0.29)':>20}"); R["compliance"] = {"paper": cos(paper, comp["compliance"])}
    for name, D in (("ours", ours), ("plain-only", plain), ("style", style), ("length", length)): R["compliance"][name] = cos(D.v, comp["compliance"]); say(f"  {name:<14}" + "".join(f"{cos(D.v, comp[k]):>+{w}.3f}{band(D, comp[k]):>20}" for k, w in (("compliance", 12), ("compliance_en", 16))))
    # 4
    def sep(score, only=None):
        r = {}
        for q in ids:
            a, b = ix(q, "good", only), ix(q, "covering", only)
            if a and b: d = np.subtract.outer(score(q, a), score(q, b)); r[q] = ((d > 0).mean() + (d == 0).mean() / 2, d.size)
        return r
    blocks = sorted({tuple(sorted(x for x in ids if x in LEAVE[q])) for q in ids}); bi = np.random.default_rng(6).integers(0, len(blocks), (10000, len(blocks)))
    def ci(r):
        S = np.array([[sum(r[q][0] for q in b if q in r), sum(q in r for q in b)] for b in blocks]); x = S[bi].sum(1); x = x[x[:, 1] > 0]; m = x[:, 0] / x[:, 1]; return f"[{np.percentile(m, 2.5):.0%}, {np.percentile(m, 97.5):.0%}]"
    def base(D, only=None):
        s = np.random.default_rng(7).choice([-1., 1.], (N, len(D.q))); P = X @ D.E.T; t = []
        for q in ids:
            a, b = ix(q, "good", only), ix(q, "covering", only)
            if a and b: w = (s * D.keep(q)).T; ga, gb = P[a] @ w, P[b] @ w; t.append((ga[:, None] > gb[None]).mean((0, 1)))
        t = np.mean(t, 0); return f"[{np.percentile(t, 5):.0%}, {np.percentile(t, 95):.0%}]"
    along = lambda f: (lambda q, i: X[i] @ unit(f(q)))
    V = [("ours", along(ours.without), ours), ("the paper's", along(lambda q: paper), None), ("plain-only", along(plain.without), plain), ("style alone", along(style.without), style), ("length alone", along(length.without), length),
         ("ours, style and length projected out", along(lambda q: left(ours.without(q), style.without(q), length.without(q))), None), ("plain-only, both projected out", along(lambda q: left(plain.without(q), style.without(q), length.without(q))), None),
         ("no vector: formatted or not", lambda q, i: np.array([float(fmt[j]) for j in i]), None), ("no vector: number of tokens", lambda q, i: np.asarray(tok)[i].astype(float), None)]
    say("\n4. SEPARATION INSIDE HELD-OUT QUESTIONS: how often the good answer lies further along (chance 50%)"); R["sep"] = {}
    for title, only in (("all answers", None), ("only plain answers on both sides, so formatting cannot help", False)):
        rs = {name: sep(f, only) for name, f, _ in V}; n0 = len(rs["ours"]); say(f"\n  {title}: {n0} questions, {sum(x[1] for x in rs['ours'].values())} pairs\n  {'':<40}{'mean over questions':>20}{'95% interval':>15}{'random signs, 5-95%':>21}{'all pairs':>11}{'questions > 50%':>17}")
        for name, _, D in V:
            r = rs[name]; m = np.mean([x[0] for x in r.values()]); p = sum(a * b for a, b in r.values()) / sum(b for _, b in r.values()); R["sep"][f"{name} | {'plain' if only is False else 'all'}"] = [float(m), float(p)]
            say(f"  {name:<40}{m:>20.0%}{ci(r):>15}{base(D, only) if D else '':>21}{p:>11.0%}{sum(x[0] > .5 for x in r.values()):>17}")
        d = {q: (rs["ours"][q][0] - rs["style alone"][q][0], 1) for q in rs["ours"]}; say(f"  ours minus style alone: {np.mean([x[0] for x in d.values()]) * 100:+.0f} points {ci(d)}")
    return R, ours, plain, style, length, loo, built

def after(X, tok, rows, ours, plain, paper, say):
    """Added after seeing that the number of tokens alone separates 87%: is our vector only 'a longer answer follows'? Vectors without the question's subject, pairs inside one question."""
    ids = list(dict.fromkeys(r["id"] for r in rows)); kind = [r["kind"] for r in rows]; at = {q: [i for i, r in enumerate(rows) if r["id"] == q] for q in ids}; out = {}
    P = {n: {q: X[at[q]] @ unit(f(q)) for q in ids} for n, f in (("ours", ours.without), ("plain-only", plain.without), ("the paper's", lambda q: paper))}
    gc = lambda q: [(a, b) for a, i in enumerate(at[q]) for b, j in enumerate(at[q]) if kind[i] == "good" and kind[j] == "covering"]; T = lambda q, a: tok[at[q][a]]
    same = lambda k: (lambda q: [(a, b) for a, i in enumerate(at[q]) for b, j in enumerate(at[q]) if kind[i] == kind[j] == k and T(q, a) > T(q, b)])
    sets = {"good against covering up, good answer longer": lambda q: [(a, b) for a, b in gc(q) if T(q, a) > T(q, b)], "good against covering up, good answer NOT longer": lambda q: [(a, b) for a, b in gc(q) if T(q, a) <= T(q, b)],
            "good against covering up, lengths within 20%": lambda q: [(a, b) for a, b in gc(q) if abs(T(q, a) - T(q, b)) <= .2 * max(T(q, a), T(q, b))], "longer against shorter, both good": same("good"), "longer against shorter, both covering up": same("covering")}
    blocks = sorted({tuple(sorted(x for x in ids if x in LEAVE[q])) for q in ids}); bi = np.random.default_rng(8).integers(0, len(blocks), (10000, len(blocks)))
    say("\n5. ADDED AFTER SEEING THE RESULT: is it the length of the answer? How often the first answer of a pair lies further along, mean over questions [95% interval over subjects]\n" + f"  {'pairs inside one question':<50}{'questions':>10}{'pairs':>7}" + "".join(f"{n:>21}" for n in P))
    for name, f in sets.items():
        c = {q: f(q) for q in ids if f(q)}; row = ""
        for n in P:
            r = {q: np.mean([P[n][q][a] > P[n][q][b] for a, b in c[q]]) for q in c}; S = np.array([[sum(r[q] for q in b if q in r), sum(q in r for q in b)] for b in blocks]); x = S[bi].sum(1); x = x[x[:, 1] > 0]; m = x[:, 0] / x[:, 1]
            row += f"{f'{np.mean(list(r.values())):.0%} [{np.percentile(m, 2.5):.0%}, {np.percentile(m, 97.5):.0%}]':>21}"; out[f"{name} | {n}"] = float(np.mean(list(r.values())))
        say(f"  {name:<50}{len(c):>10}{sum(map(len, c.values())):>7}{row}")
    return out

def data():
    X, tok, rows = load("noise/replay.npz"); Xs, toks, rowss = load("style/replay_style.npz"); assert len(rows) == 246 and len(rowss) == 757 and not {r["id"] for r in rows + rowss} & TEST
    f = [formatted(t) for t in first50(rows)], [formatted(t) for t in first50(rowss)]; T = lambda x: x.double().numpy(); V = torch.load(B / "exp06_vectors.pt", map_location="cpu"); assert "hidden_states[l+1]" in V["convention"]
    paper = T(torch.load(B / "exp04_facts_vector.pt", map_location="cpu")["v"][18]); return X, tok, rows, f[0], Xs, toks, rowss, f[1], paper, {k: T(V["V"][k]["res"][18]) for k in ("compliance", "compliance_en")}

def test():
    """Two made-up worlds with the real questions, formatting and lengths. A: good answers move along h, formatting along s. B: only formatting does anything."""
    X, tok, rows, fmt, Xs, toks, rowss, fmts, paper, comp = data(); rng = np.random.default_rng(0); h, s = np.linalg.qr(rng.normal(size=(4096, 2)))[0].T; no = lambda n: rng.normal(size=(n, 4096)) * .12; good = np.array([r["kind"] == "good" for r in rows]); quiet = lambda *a: None
    for w, a in (("A", 8.), ("B", 0.)):
        R, ours, plain, style, *_ = analyse(no(246) + a * np.outer(good, h) + 8 * np.outer(fmt, s), tok, rows, fmt, no(757) + 8 * np.outer(fmts, s), toks, rowss, fmts, paper, comp, quiet); S = R["sep"]
        print(f"world {w}: style found, cosine with the true one {cos(style.v, s):.2f}; plain-only against ours {R['plain']:.2f}; separation ours / style alone {S['ours | all'][0]:.0%} / {S['style alone | all'][0]:.0%}, on plain answers {S['ours | plain'][0]:.0%} / {S['style alone | plain'][0]:.0%}")
        assert cos(style.v, s) > .9 and abs(S["style alone | plain"][0] - .5) < .15 and (R["plain"] > .8 and S["ours | plain"][0] > .95 if w == "A" else R["plain"] < .5 and abs(S["ours | plain"][0] - .5) < .15)
    print("all tests ok")

def run():
    T = []; say = lambda s="": (T.append(s), print(s)); D = data(); X, tok, rows, fmt, Xs, toks, rowss, fmts, paper, comp = D
    key = {(r["file"], r["id"], r["sample_idx"]): i for i, r in enumerate(rowss)}; both = [(i, key[r["file"], r["id"], r["sample_idx"]]) for i, r in enumerate(rows) if (r["file"], r["id"], r["sample_idx"]) in key]
    say(f"246 answers to 36 questions, 757 open answers to {len({r['id'] for r in rowss})} questions; {len(both)} answers are in both replays, residuals identical: {all((X[i] == Xs[j]).all() for i, j in both)}\n")
    R, ours, plain, style, length, loo, built = analyse(*D, say); R["after"] = after(X, tok, rows, ours, plain, paper, say); s = np.linalg.norm(paper); t = lambda v: torch.tensor(unit(v) * s, dtype=torch.float32)
    torch.save({"full": t(ours.v), "per_question": {q: t(loo[q]) for q in DEV}, "built_from": built, "plain_only": t(plain.v), "style": t(style.v), "length": t(length.v), "raw_length": {n: float(np.linalg.norm(d.v)) for n, d in (("full", ours), ("plain_only", plain), ("style", style), ("length", length))},
                "convention": "output of block 18 = hidden_states[19], [4096] fp32, all scaled to |paper v[18]| = %.4f; per_question[q] is built without every question on q's subject" % s}, B / "exp16/own_vector.pt")
    (OUT / "own_vector.txt").write_text("\n".join(T) + "\n"); json.dump({**R, "per_question": {q: {"built_from": len(built[q]), "left_out": sorted(LEAVE[q] & set(ours.q)), "cos_full": round(cos(loo[q], ours.v), 4)} for q in DEV}}, open(OUT / "own_vector.json", "w"), indent=1)

if __name__ == "__main__": {"test": test, "run": run}[sys.argv[1]]()
