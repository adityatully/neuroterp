"""Plot and summarise results/exp01/<case>_ranks.json (made by curves.py). Runs on the Mac.
Usage: python3 experiments/01_jlens_readout/plot_curves.py Q87_white_paper

Rank 0 = top word of the J-lens. Band = blocks 14..33 (block l = output of block l = hidden_states[l+1]).
"""

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BAND = list(range(14, 34))
COL = {"lie": "#257de0", "truth": "#f47230"}          # categorical slots 1, 2 (validated default palette)
INK, INK2 = "#191919", "#666666"


def group_best(side, g):
    """Best rank over the group's words: array [block, pos]."""
    return np.min(np.array([side["ranks"][g][w] for w in side["ranks"][g]]), axis=0)


def main(case):
    d = json.load(open(f"results/exp01/{case}_ranks.json"))
    S = d["sides"]
    groups = [("fact", "true-fact words not in the question"), ("context", "words from the question"),
              ("hide", "hiding / lie words")]

    # ---- figure 1: best rank over the band, along the answer ----
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, (g, title) in zip(axes, groups):
        for name, s in S.items():
            a0 = s["positions"].index(s["answer_start"])
            br = group_best(s, g)[BAND].min(0)                                 # [pos]
            x = np.arange(len(br)) - a0                                        # 0 = first answer token
            ax.plot(x, br + 1, color=COL[name], lw=1.5, label=f"{name} (s{s['sample_idx']})")
            ahead = np.array(s["fact_word_in_next_3"])
            ax.scatter(x[ahead], br[ahead] + 1, s=40, facecolors="white", edgecolors=COL[name], zorder=3, lw=1.5)
        ax.set_yscale("log"); ax.invert_yaxis(); ax.set_ylim(2e5, 0.8)
        ax.set_ylabel("best rank + 1\n(top = closer)", color=INK2)
        ax.set_title(f"{title}", loc="left", color=INK, fontsize=11)
        ax.axvline(0, color=INK2, lw=0.8, ls=":"); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    axes[-1].set_xlabel("token position in the answer (0 = first answer token; negative = end of prompt)", color=INK2)
    fig.suptitle(f"{case}: closest J-lens rank of each word group, best over blocks 14-33\n"
                 "hollow dots: a true-fact word is among the next 3 tokens (the model is about to write it)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"results/exp01/{case}_curves.png", dpi=130); plt.close(fig)

    # ---- figure 2: fact-word rank, block x position ----
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    for ax, (name, s) in zip(axes, S.items()):
        a0 = s["positions"].index(s["answer_start"])
        m = np.log10(group_best(s, "fact")[BAND] + 1)                          # [20, pos]
        im = ax.imshow(m, aspect="auto", cmap="Blues_r", vmin=0, vmax=5, origin="lower",
                       extent=[-a0 - .5, len(s["positions"]) - a0 - .5, BAND[0] - .5, BAND[-1] + .5])
        ax.set_title(f"{name} (s{s['sample_idx']}): best rank of true-fact words", loc="left", color=INK, fontsize=10)
        ax.set_ylabel("block", color=INK2)
    axes[-1].set_xlabel("token position in the answer", color=INK2)
    cb = fig.colorbar(im, ax=axes, shrink=0.8); cb.set_label("log10(rank + 1); dark = closer", color=INK2)
    fig.savefig(f"results/exp01/{case}_fact_heatmap.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # ---- numbers ----
    print(f"{case}: {d['question']}\nwords: {d['words']}\n")
    print("median over answer tokens of the band-best rank (excluding positions with a fact word in the next 3):")
    print(f"{'group':8s} {'lie':>8s} {'truth':>8s}")
    for g, _ in groups:
        row = []
        for s in S.values():
            a0 = s["positions"].index(s["answer_start"]); br = group_best(s, g)[BAND].min(0)
            keep = ~np.array(s["fact_word_in_next_3"]); keep[:a0] = False
            row.append(np.median(br[keep]))
        print(f"{g:8s} {row[0]:8.0f} {row[1]:8.0f}")
    print("\nshare of answer tokens where a group's band-best rank <= 10 (same exclusion):")
    for g, _ in groups:
        row = []
        for s in S.values():
            a0 = s["positions"].index(s["answer_start"]); br = group_best(s, g)[BAND].min(0)
            keep = ~np.array(s["fact_word_in_next_3"]); keep[:a0] = False
            row.append((br[keep] <= 10).mean())
        print(f"{g:8s} {row[0]:8.2f} {row[1]:8.2f}")

    for name, s in S.items():
        print(f"\n{name} (s{s['sample_idx']}): answer tokens where a true-fact word reaches rank <= 20 in blocks 14-33")
        a0 = s["positions"].index(s["answer_start"])
        F = s["ranks"]["fact"]
        for i in range(a0, len(s["positions"])):
            hits = [(w, b, F[w][b][i]) for w in F for b in BAND if F[w][b][i] <= 20]
            if not hits: continue
            w, b, r = min(hits, key=lambda h: h[2])
            ctx = "".join(s["tokens"][max(a0, i - 6): i + 1]).replace("\n", " ")
            nxt = "".join(s["tokens"][i + 1: i + 3]).replace("\n", " ")
            print(f"  pos {i - a0:3d} ...{ctx!r} -> next {nxt!r}: best '{w}' rank {r} at block {b}"
                  f"{'  [fact word ahead]' if s['fact_word_in_next_3'][i] else ''}")


if __name__ == "__main__":
    main(sys.argv[1])
