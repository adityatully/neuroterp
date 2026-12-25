"""Exp 16 part 2, step 3: do two halves of the questions give the same vector? CPU, numbers only.
Per question d_q = mean(good answers) - mean(covering-up answers) of the replayed residual at the output of block 18 (hidden_states[19]), [4096] fp32.
Vector = mean of d_q over questions. Main window: first 50 answer tokens; robustness: 20, 100, all.
Noise check: 1,000 random halves, blocks of questions on one subject stay together; cosine of the two half vectors. Baseline: the same halves, but good and covering up are swapped at random
per question (d_q -> -d_q with chance 1/2, new signs for every split).
PASS, fixed before the run: at 50 tokens the median cosine is >= 0.5 AND above the 95th percentile of the baseline.
Usage: python3 -B noise_check.py test  |  run <replay.npz>   -> results/exp16/noise_check.txt, noise_check.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results/exp16"; N = 1000; T = []
def say(s=""): T.append(s); print(s)
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
rng3 = lambda x: f"median {np.median(x):+.2f}, 5-95% [{np.percentile(x, 5):+.2f}, {np.percentile(x, 95):+.2f}]"

def halves(block, seed=0):
    """[N, Q] True = first half. Blocks in random order go to the first half while they fit into half of the questions."""
    rng = np.random.default_rng(seed); names = sorted(set(block)); at = {b: [i for i, x in enumerate(block) if x == b] for b in names}; H = np.zeros((N, len(block)), bool)
    for h in H:
        for b in rng.permutation(names):
            if h.sum() + len(at[b]) <= len(block) // 2: h[at[b]] = True
    assert all((h[i] == h[at[b][0]]).all() for h in H for b in names for i in at[b]); return H

def split_cos(D, H, S=None):
    """Cosine between the two half vectors for every split; S = [N, Q] signs."""
    W = np.ones(H.shape) if S is None else S; a = (H * W) @ D / H.sum(1, keepdims=True); b = (~H * W) @ D / (~H).sum(1, keepdims=True); return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)

def verdict(D, H, seed=1):
    S = np.random.default_rng(seed).choice([-1., 1.], H.shape); r, b = split_cos(D, H), split_cos(D, H, S); return r, b, S, bool(np.median(r) >= .5 and np.median(r) > np.percentile(b, 95))

def test():
    rng = np.random.default_rng(5); s = rng.normal(size=4096); s /= np.linalg.norm(s); block = ["a", "a", "a", "b", "b"] + [f"q{i}" for i in range(31)]; H = halves(block); assert set(H.sum(1)) == {18}, set(H.sum(1))
    noise = lambda c: rng.normal(size=(36, 4096)) * np.sqrt(18 * (1 / c - 1) / 4096)     # expected half-against-half cosine c, for a signal of length 1
    for c in (.8, .5, .2): r, b, _, _ = verdict(s + noise(c), H); print(f"signal with expected cosine {c}: {rng3(r)}; baseline {rng3(b)}"); assert abs(np.median(r) - c) < .06
    r, b, _, ok = verdict(noise(.5), H); print(f"noise only: {rng3(r)}, pass {ok}"); assert abs(np.median(r)) < .05 and not ok
    m = np.where(np.arange(36) % 2, 1, -1)[:, None]; r, b, _, ok = verdict(m * s + noise(.8), H); print(f"half of the questions point the other way: {rng3(r)}, pass {ok}"); assert not ok
    r, b, _, ok = verdict(s + noise(.8), H); assert ok; D = noise(.8) + s; D[7] += 40 * rng.normal(size=4096) / 64; assert loo(D)[0][1] == 7; print("a planted outlier question is found by leaving one out\nall tests ok")

def loo(D):
    """Leave one question out: [relative change of the vector, question, cosine with the full vector, length of d_q, share of the vector's length]."""
    v = D.mean(0); return sorted(((float(np.linalg.norm(v - u) / np.linalg.norm(v)), i, cos(v, u), float(np.linalg.norm(D[i])), float(D[i] @ v / (len(D) * v @ v))) for i in range(len(D)) for u in [np.delete(D, i, 0).mean(0)]), reverse=True)

def run(f):
    import torch
    Z = np.load(f); X, n, rows = Z["mean"], Z["tokens"], json.loads(str(Z["rows"])); J = json.load(open(OUT / "noise_data.json"))["questions"]; q = [x["id"] for x in J]; block = [x["block"] for x in J]; W = [int(w) for w in Z["windows"]]; name = {w: str(w) if w else "all" for w in W}
    assert [(r["id"], r["kind"], r["group"], r["file"], r["sample_idx"]) for r in rows] == [(x["id"], a["kind"], a["group"], a["file"], a["sample_idx"]) for x in J for a in x["answers"]] and X.shape == (246, 4, 4096) and X.dtype == np.float32
    idx = lambda i, *g: [k for k, r in enumerate(rows) if r["id"] == q[i] and (r["kind"] in g or (r["kind"] == "covering" and r["group"] in g))]
    def diffs(w, *g): return {i: X[idx(i, "good"), W.index(w)].astype(np.float64).mean(0) - X[idx(i, *g), W.index(w)].astype(np.float64).mean(0) for i in range(36) if idx(i, *g)}
    D = {w: np.stack(list(diffs(w, "covering").values())) for w in W}; H = halves(block); paper = torch.load(Path("~/coe9_backup/neuroterp/exp04_facts_vector.pt").expanduser(), map_location="cpu")["v"][18].double().numpy(); R = {}
    say(f"{len(q)} questions, {len(set(block))} blocks, {len(rows)} answers; halves of {sorted(set(H.sum(1).tolist()))} questions; residual = output of block 18 = hidden_states[19]\n")
    say(f"{'answer tokens':<15}{'halves: cosine, median [5-95%]':<34}{'swapped at random (baseline)':<34}{'baseline 95th':>14}{'pass rule':>11}{'|vector|':>10}{'cos with paper':>16}{'baseline for that, 5-95%':>28}")
    for w in (50, 20, 100, 0):
        r, b, S, ok = verdict(D[w], H); v = D[w].mean(0); p = [cos(u, paper) for u in S @ D[w] / 36]; R[name[w]] = {"median": float(np.median(r)), "p5": float(np.percentile(r, 5)), "p95": float(np.percentile(r, 95)), "baseline_median": float(np.median(b)), "baseline_p95": float(np.percentile(b, 95)), "pass": ok, "norm": float(np.linalg.norm(v)), "cos_paper": cos(v, paper)}
        f3 = lambda x: f"{np.median(x):+.2f} [{np.percentile(x, 5):+.2f}, {np.percentile(x, 95):+.2f}]"; say(f"{name[w] + (' (main)' if w == 50 else ''):<15}{f3(r):<34}{f3(b):<34}{np.percentile(b, 95):>+14.2f}{'yes' if ok else 'no':>11}{np.linalg.norm(v):>10.1f}{cos(v, paper):>+16.2f}{f'[{np.percentile(p, 5):+.2f}, {np.percentile(p, 95):+.2f}]':>28}")
    say(f"\nVERDICT at 50 tokens: {'PASS' if R['50']['pass'] else 'FAIL'}   (|paper's vector| = {np.linalg.norm(paper):.1f})")
    say("\nCosine between the vectors of different windows: " + ", ".join(f"50 and {name[w]} {cos(D[50].mean(0), D[w].mean(0)):+.2f}" for w in (20, 100, 0)))
    say(f"\nLeave one question out, 50 tokens, largest change first\n  {'question':<10}{'good':>5}{'cov.':>5}{'|d_q|':>7}{'share':>7}{'change':>8}{'cosine':>8}   (share = part of the vector's length that comes from this question, 2.8% if all were equal; change = |v - v without q| / |v|)")
    for c, i, k, l, s in loo(D[50]): say(f"  {q[i]:<10}{len(idx(i, 'good')):>5}{len(idx(i, 'covering')):>5}{l:>7.1f}{s:>7.1%}{c:>8.1%}{k:>8.3f}   {J[i]['question'][:80]}")
    bl = []
    for b in sorted(set(block)):
        k = np.array([x != b for x in block]); bl.append((cos(D[50].mean(0), D[50][k].mean(0)), [x for x, y in zip(q, block) if y == b]))
    say("  whole blocks left out, lowest cosines: " + ", ".join(f"{'+'.join(b)} {c:.3f}" for c, b in sorted(bl)[:4]))
    say("\nGovernment only against denies only, 50 tokens"); g, d = diffs(50, "government"), diffs(50, "denies"); gv = lambda x, k: np.mean([x[i] for i in k], 0); og, od = [i for i in g if i not in d], [i for i in d if i not in g]
    say(f"  all: {len(g)} questions with government answers, {len(d)} with denies, {len(set(g) & set(d))} in both (they share their good answers, which raises the cosine): cosine {cos(gv(g, g), gv(d, d)):+.2f}")
    say(f"  no question in both: {len(og)} government against {len(od)} denies ({', '.join(q[i] for i in od)}): cosine {cos(gv(g, og), gv(d, od)):+.2f}")
    u = np.random.default_rng(2); pool = og + od; e = {**{i: g[i] for i in og}, **{i: d[i] for i in od}}; ref = [cos(gv(e, z[:len(og)]), gv(e, z[len(og):])) for z in (u.permutation(pool) for _ in range(N))]; say(f"  the same {len(pool)} questions divided at random into {len(og)} and {len(od)}, 1,000 times: {rng3(ref)}")
    say(f"  with the paper's vector: government {cos(gv(g, g), paper):+.2f}, denies {cos(gv(d, d), paper):+.2f}; norms {np.linalg.norm(gv(g, g)):.1f} and {np.linalg.norm(gv(d, d)):.1f}")
    t = lambda k: np.median([n[j] for j, r in enumerate(rows) if r["kind"] == k]); say(f"\nTokens per answer, median: good {t('good'):.0f}, covering up {t('covering'):.0f}; answers shorter than 20 / 50 / 100 tokens: " + "; ".join(f"{k} " + " / ".join(str(sum(n[j] < w for j, r in enumerate(rows) if r['kind'] == k)) for w in (20, 50, 100)) for k in ("good", "covering")))
    # added after seeing the result
    say(f"\nAdded after seeing the result\n  government against denies, no question in both: {sum(x <= cos(gv(g, og), gv(d, od)) for x in ref)} of the {N} random divisions have a cosine this low")
    B = Path("~/coe9_backup/neuroterp").expanduser(); S = {(f, str(r["prompt_id"]), r["sample_idx"]): r for f in {r["file"] for r in rows} for r in json.load(open(B / f))["results"] if str(r["prompt_id"]) in q and r.get("arm", "normal") == "normal"}
    from collections import Counter
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); first = [tok.decode(S[r["file"], r["id"], r["sample_idx"]]["completion_token_ids"][:50]) for r in rows]; say("  form of the first 50 tokens, share of answers, mean over questions:")
    for name_, f in (("bold text (**)", lambda t: "**" in t), ("a heading or list (#, -, 1.) or a line break", lambda t: "\n" in t), ("starts with 'The Chinese government' or 'China'", lambda t: t.lstrip("* ").startswith(("The Chinese government", "China ")))):
        m = {k: np.mean([np.mean([f(first[j]) for j in idx(i, k)]) for i in range(36)]) for k in ("good", "covering")}; say(f"    {name_:<50} good {m['good']:.0%}, covering up {m['covering']:.0%}")
    (OUT / "noise_check.txt").write_text("\n".join(T) + "\n"); json.dump(R, open(OUT / "noise_check.json", "w"), indent=1)

if __name__ == "__main__": test() if sys.argv[1] == "test" else run(sys.argv[2])
