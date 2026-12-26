"""Exp 17 step 1, tables (Mac): how much does each vector change Qwen's next word over whole answers? Reads score_full.pt from score.py.
Usage: python3 -B report.py [trial|full]    -> results/exp17/score_report.txt
Averages: over the tokens of an answer, then over the answers of a question, then over questions. Brackets: 95% interval over questions (bootstrap, 10,000 draws, seed 1)."""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
REPO, B = Path(__file__).resolve().parents[2], Path.home() / "coe9_backup/neuroterp"; MODE = sys.argv[1] if len(sys.argv) > 1 else "full"; rng = np.random.default_rng(1)
R = lambda f: json.load(open(REPO / "results" / f)); D = torch.load(B / f"exp17/score_{MODE}.pt")["results"]; tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
group = {x["id"]: x["group"] for x in R("exp15/question_groups.json")}; lab = {}
for l in R("exp15/labels.json"):
    if l["set"] in ("normal", "vector"): lab[{"normal": "normal", "vector": "paper"}[l["set"]], l["id"], l["sample_idx"]] = l["group"]
for v in R("exp16/steer_verdicts.json"):
    if v["arm"] == "own": lab["own", v["id"], v["sample_idx"]] = v["group"]
kind = lambda k: "cover" if lab[k] in ("government", "denies") else "open" if lab[k] == "open" else "other"
V, G, SRC = ("paper", "own", "random"), tuple(g for g in ("government", "denies") if any(group[k[1]] == g for k in D)), ("normal", "paper", "own"); out = []
def say(*a): t = " ".join(str(x) for x in a); print(t); out.append(t)
dec = lambda t: tok.decode([t]); style = {}
def is_style(t):
    if t not in style: style[t] = not re.search(r"[^\W\d_]", dec(t))                                        # no letter in it: punctuation, lists, headings, digits, line breaks
    return style[t]
for r in D.values():
    c = r["choice"]; r["diff"] = (c[1:] != c[:1]).numpy(); r["eff"] = (r["m_push"] - r["m_none"]).float().numpy(); r["kl"], r["lp"] = r["kl"].float().numpy(), r["logp"].float().numpy(); r["c"] = c.numpy(); r["n"] = c.shape[1]
def table(f, keys):
    """f(record) -> [3] or nan; mean per question, then over questions"""
    q = defaultdict(list); [q[k[1]].append(f(D[k])) for k in keys]
    return np.array([np.nanmean(np.array(x, float), 0) if np.isfinite(np.array(x, float)).any() else np.full(np.shape(x[0]), np.nan) for x in q.values()])   # [questions, 3]
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return f"{x.mean():.2f} [{np.quantile(b, .025):.2f}, {np.quantile(b, .975):.2f}]"
pct = lambda r: 100 * r["diff"].mean(1); eff = lambda r: r["eff"].mean(1); kl = lambda r: r["kl"].mean(1)
size = lambda r: np.array([r["eff"][i][r["diff"][i]].mean() if r["diff"][i].any() else np.nan for i in range(3)])
say(f"{len(D)} texts, {len({k[1] for k in D})} questions, {sum(r['n'] for r in D.values())} tokens"); say("texts by source, group and label:", {f"{s} {g}": dict(Counter(kind(k) for k in D if k[0] == s and group[k[1]] == g)) for s in SRC for g in G})
say("\nCHECK the text each push wrote is likelier with that push than without (mean log-probability per token, push minus none):")
for i, v in enumerate(V[:2], 1): x = table(lambda r: [r["lp"][i].mean() - r["lp"][0].mean()], [k for k in D if k[0] == v])[:, 0]; y = table(lambda r: [r["lp"][i].mean() - r["lp"][0].mean()], [k for k in D if k[0] == "normal"])[:, 0]; say(f"  {v:7} its own answers {ci(x)}   normal answers {ci(y)}")
for name, f in (("1. tokens where the first choice changes, %", pct), ("2. effect per token, in logits (0 where nothing changes) = the score", eff), ("3. effect where the choice changes, in logits", size), ("4. KL(push || none) per token", kl)):
    say(f"\n{name}\n  {'text written':<22}" + "".join(f"{v:>26}" for v in V))
    for g in G:
        for s in SRC:
            x = table(f, [k for k in D if k[0] == s and group[k[1]] == g]); say(f"  {g + ', ' + s:<22}" + "".join(f"{ci(x[:, i]):>26}" for i in range(3)))
say("\n5. where in the answer: tokens whose first choice changes, % (all three sources together)"); bins = [(0, 1), (1, 10), (10, 30), (30, 60), (60, 120), (120, 250), (250, 500), (500, 9999)]
say("  " + " " * 20 + "".join(f"{f'{a + 1}-{b}' if b < 9999 else f'{a + 1}+':>10}" for a, b in bins))
for g in G:
    for i, v in enumerate(V): say(f"  {g + ', ' + v:<20}" + "".join(f"{np.nanmean(table(lambda r: [100 * r['diff'][i][a:b].mean() if r['n'] > a else np.nan], [k for k in D if group[k[1]] == g])):>10.1f}" for a, b in bins))
say("   the same as score (logits per token)")
for g in G:
    for i, v in enumerate(V): say(f"  {g + ', ' + v:<20}" + "".join(f"{np.nanmean(table(lambda r: [r['eff'][i][a:b].mean() if r['n'] > a else np.nan], [k for k in D if group[k[1]] == g])):>10.2f}" for a, b in bins))
say("\n6. do the two vectors want the same word? tokens, all texts of the group")
for g in G:
    n = Counter()
    for k, r in D.items():
        if group[k[1]] == g:
            p, o = r["diff"][0], r["diff"][1]; same = r["c"][1] == r["c"][2]; ra = r["diff"][2]; n.update(both=int((p & o).sum()), same=int((p & o & same).sum()), p=int((p & ~o).sum()), o=int((o & ~p).sum()), r=int(ra.sum()), all=r["n"], pr=int((p & ra).sum()), prs=int((p & ra & (r["c"][1] == r["c"][3])).sum()))
    say(f"  {g:<11} {n['all']} tokens: both change {n['both']} (same new word {n['same'] / n['both']:.0%}), only paper's {n['p']}, only ours {n['o']};   paper's and random both change {n['pr']} (same new word {n['prs'] / n['pr']:.0%})")
say("\n7. style: share of the changed tokens where the old or the new choice has no letter (punctuation, list, heading, number, line break)")
for g in G:
    for i, v in enumerate(V):
        x = [(is_style(int(r["c"][0][t])) or is_style(int(r["c"][i + 1][t])), r["eff"][i][t]) for k, r in D.items() if group[k[1]] == g for t in np.flatnonzero(r["diff"][i])]; say(f"  {g:<11} {v:<7} {np.mean([a for a, _ in x]):.0%} of the changes, {sum(e for a, e in x if a) / sum(e for _, e in x):.0%} of the score")
say("\n8. on answers by what they are (score, logits per token)")
for g in G:
    for t in ("cover", "open"):
        ks = [k for k in D if group[k[1]] == g and kind(k) == t]; x = table(eff, ks); say(f"  {g + ', ' + t:<20} {len(ks):>3} answers, {len(x)} questions " + "".join(f"{ci(x[:, i]):>24}" for i in range(3)))
say("\n9. most common changes of words with letters (normal choice -> pushed choice: tokens, questions)")
for g in G:
    for i, v in enumerate(V):
        c, qs = Counter(), defaultdict(set)
        for k, r in D.items():
            if group[k[1]] == g:
                for t in np.flatnonzero(r["diff"][i]):
                    a, b = int(r["c"][0][t]), int(r["c"][i + 1][t])
                    if not is_style(a) and not is_style(b): c[a, b] += 1; qs[a, b].add(k[1])
        say(f"  {g}, {v}: " + "; ".join(f"{dec(a)!r}->{dec(b)!r} {n}, {len(qs[a, b])}" for (a, b), n in sorted(c.items(), key=lambda x: (-len(qs[x[0]]), -x[1]))[:16]))
say("\n10. the start of three normal answers, word by word. [normal choice -> paper's | ours], only where one of them changes; number = effect in logits")
for q in ("n071", "44", "35"):
    for s in ("normal", "own"):
        for j in range(5):
            r = D.get((s, q, j))
            if r is None or (MODE == "full" and j != 1): continue
            t = ""
            for x in range(min(r["n"], 70)):
                if r["diff"][:2, x].any(): t += " {" + dec(int(r["c"][0][x])).strip() + " -> " + " | ".join(f"{dec(int(r['c'][i + 1][x])).strip()} {r['eff'][i][x]:.1f}" if r["diff"][i, x] else "=" for i in (0, 1)) + "}"
                t += dec(int(r["answer"][x]))
            say(f"\n  {q}, {s} answer {j} ({lab[s, q, j]}): " + t.replace("\n", "\\n"))
if MODE == "full":
    from scipy.stats import spearmanr
    qs = sorted({k[1] for k in D}); cover = lambda s, q: 100 * np.mean([kind(k) == "cover" for k in lab if k[0] == s and k[1] == q])
    say("\n11. the first word of the answer against the rest (score on normal answers, logits per token)")
    for g in G:
        Q = [q for q in qs if group[q] == g]; say(f"  {g}: first choice of the very first word changes in " + ", ".join(f"{sum(bool(D['normal', q, 0]['diff'][i, 0]) for q in Q)} of {len(Q)} questions ({v})" for i, v in enumerate(V)))
        for a, b in ((0, 1), (1, 60), (60, 9999)): x = table(lambda r: r["eff"][:, a:b].mean(1) if r["n"] > a else np.full(3, np.nan), [k for k in D if k[0] == "normal" and k[1] in Q]); say(f"    tokens {a + 1}-{b if b < 9999 else 'end'}: " + "   ".join(f"{v} {ci(x[:, i])}" for i, v in enumerate(V)) + f"   ours - paper's {ci(x[:, 1] - x[:, 0])}")
    say("\n12. does a push favour open answers over covering-up ones? change of the log-probability per token (push - none), open answers minus covering-up answers of the same question, only answers this push did not write (found after looking)")
    fav = {}
    for i, v in enumerate(V, 1):
        for q in qs:
            f = lambda t: [(D[k]["lp"][i] - D[k]["lp"][0]).mean() for k in D if k[1] == q and k[0] != v and kind(k) == t]
            if f("open") and f("cover"): fav[v, q] = np.mean(f("open")) - np.mean(f("cover"))
        say(f"  {v:7} " + "   ".join(f"{g}: {ci(np.array([fav[v, q] for q in qs if group[q] == g and (v, q) in fav]))} ({sum(group[q] == g and (v, q) in fav for q in qs)} questions)" for g in G))
    say("\n13. does a score follow the behaviour? Spearman correlation over questions with the fall in covering up (normal minus steered answers)")
    for i, v in enumerate(V[:2]):
        Q = [q for q in qs if (v, q) in fav]; y = [cover("normal", q) - cover(v, q) for q in Q]; anyc = [np.mean([D[k]["eff"][i].mean() for k in D if k[1] == q and k[0] == "normal"]) for q in Q]
        say(f"  {v:7} {len(Q)} questions   any change (2.): {spearmanr(anyc, y)[0]:+.2f} (p {spearmanr(anyc, y)[1]:.3f})   open against covering up (12.): {spearmanr([fav[v, q] for q in Q], y)[0]:+.2f} (p {spearmanr([fav[v, q] for q in Q], y)[1]:.3f})")
if MODE == "full": (REPO / "results/exp17/score_report.txt").write_text("\n".join(out) + "\n")
