"""Experiment 09: read-only tools for the neuron agent (run on the Mac, CPU). Anthropic's agent had: search neurons by
readout tokens, search descriptions, a neuron card, readers/writers, submit. Ours:

  python3 -B agent_tools.py search REGEX [--lens jlens|logit|both] [--rank K] [--blocks A-B] [--limit N]
      neuron poles whose top-K readout holds a token matching REGEX (Python regex on the decoded token, spaces kept;
      case-insensitive). Sorted by best rank, then by how many of the matching tokens are in the top K.
  python3 -B agent_tools.py fires [--source S] [--token REGEX] [--context REGEX] [--blocks A-B] [--limit N]
      "where does it fire" search (our stand-in for searching activation descriptions): neuron poles whose top 3
      passages ALL come from source S (wikitext | fr | zh | answers), and/or whose top token matches REGEX in at least
      2 of 3 passages, and/or whose passage context (24 tokens before + target) matches REGEX in at least 2 of 3.
      Sorted by top activation size.
  python3 -B agent_tools.py card BLOCK NEURON
      both poles: J-lens and logit-lens top 10; top-activating passages for each pole (if acts index exists);
      top 5 readers and writers with their cosines and their own J-lens readouts.

Conventions: block l = residual after decoder block l = HF hidden_states[l+1]. Pole "+" = the neuron writes +w_i
(activation a_i > 0); pole "-" = writes -w_i (a_i < 0). Readers/writers: direct MLP path only, cg / cu = cosine of w_i
with the reader's effective gate / up row (gain * row). A reader is pushed toward firing by pole "+" when cg > 0.
Files: EXP09 dir (default ~/coe9_backup/neuroterp/exp09): readouts.pt, connections.pt, vocab.json, [acts.pt].
"""
import argparse, json, os, re, sys
from pathlib import Path
import torch

_here = Path(__file__).resolve().parent
D = Path(os.environ.get("EXP09", _here if (_here / "readouts.pt").exists() else Path.home() / "coe9_backup/neuroterp/exp09"))
P = "+-"


def vocab():
    f = D / "vocab.json"
    if not f.exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        json.dump([tok.decode([i]) for i in range(151669)], open(f, "w"), ensure_ascii=False)
    return json.load(open(f))


def show(V, ids, n=10):
    return " | ".join(repr(V[i])[1:-1] for i in ids[:n])


def search(a, V, R):
    rx = re.compile(a.regex, re.I)
    hits = torch.tensor([i for i, t in enumerate(V) if rx.search(t)], dtype=torch.int32)
    if len(hits) == 0:
        print("no token matches"); return
    print(f"{len(hits)} tokens match, e.g. {show(V, hits.tolist(), 12)}")
    b0, b1 = map(int, a.blocks.split("-"))
    best = {}
    for lens in (["jlens", "logit"] if a.lens == "both" else [a.lens]):
        ids = R[lens]["ids"][b0:b1 + 1, :, :, :a.rank]                      # [blocks, 12288, 2, K]
        m = torch.isin(ids, hits)
        for b, n, p in m.any(-1).nonzero().tolist():
            r = m[b, n, p].nonzero()[0].item(); c = m[b, n, p].sum().item()
            k = (b + b0, n, p); old = best.get(k, (99, 0, ""))
            best[k] = min(old, (r, -c, lens))
    rows = sorted(best.items(), key=lambda x: (x[1][0], x[1][1]))
    print(f"{len(rows)} neuron poles (top-{a.rank} readout, blocks {a.blocks}); showing {min(a.limit, len(rows))}")
    for (b, n, p), (r, c, lens) in rows[:a.limit]:
        print(f"b{b} n{n} pole {P[p]}  best rank {r + 1} ({lens}), {-c} matching  J: {show(V, R['jlens']['ids'][b, n, p].tolist(), 8)}")


def fires(a, V):
    A = torch.load(D / "acts.pt"); b0, b1 = map(int, a.blocks.split("-"))
    ch, ps, val = A["chunk"][b0:b1 + 1].long(), A["pos"][b0:b1 + 1].long(), A["val"][b0:b1 + 1].float()   # [nb, 12288, 2, 3]
    keep = torch.ones(ch.shape[:3], dtype=torch.bool)
    if a.source:
        srcid = torch.tensor([x == a.source for x in A["source"]])
        keep &= srcid[ch].all(-1)
    tok = A["tokens"].long()
    if a.token:
        rx = re.compile(a.token, re.I); ok = torch.tensor([bool(rx.search(t)) for t in V] + [False] * 300)
        keep &= ok[tok[ch, ps]].sum(-1) >= 2
    idx = keep.nonzero().tolist()
    if a.context:
        rx = re.compile(a.context, re.I); out = []
        for b, n, p in idx:
            hit = 0
            for k in range(3):
                c, q = ch[b, n, p, k].item(), ps[b, n, p, k].item()
                hit += bool(rx.search("".join(V[x] if x < len(V) else "" for x in tok[c, max(0, q - 24):q + 1].tolist())))
            if hit >= 2:
                out.append((b, n, p))
        idx = out
    idx.sort(key=lambda x: -abs(val[x[0], x[1], x[2], 0].item()))
    print(f"{len(idx)} neuron poles match (blocks {a.blocks}); showing {min(a.limit, len(idx))}")
    R = torch.load(D / "readouts.pt")
    for b, n, p in idx[:a.limit]:
        c, q = ch[b, n, p, 0].item(), ps[b, n, p, 0].item(); t = tok[c].tolist()
        txt = "".join(V[x] if x < len(V) else "" for x in t[max(0, q - 12):q]) + "[[" + V[t[q]] + "]]"
        print(f"b{b + b0} n{n} pole {P[p]}  top act {val[b, n, p, 0].item():+.1f}  e.g. {repr(txt)[1:-1]}   "
              f"J: {show(V, R['jlens']['ids'][b + b0, n, p].tolist(), 6)}")


def card(a, V, R, C):
    b, n = a.block, a.neuron
    print(f"=== neuron b{b} n{n} (block {b} = hidden_states[{b + 1}])")
    for p in (0, 1):
        print(f"pole {P[p]}  J-lens: {show(V, R['jlens']['ids'][b, n, p].tolist())}")
        print(f"         logit:  {show(V, R['logit']['ids'][b, n, p].tolist())}")
    if (D / "acts.pt").exists():
        A = torch.load(D / "acts.pt")
        for p in (0, 1):
            print(f"top-activating passages, pole {P[p]} (activation; [[target token]]; source):")
            for k in range(A["val"].shape[-1]):
                c, ps = A["chunk"][b, n, p, k].item(), A["pos"][b, n, p, k].item()
                t = A["tokens"][c].tolist(); lo = max(0, ps - 24)
                txt = "".join(V[x] if x < len(V) else "" for x in t[lo:ps]) + "[[" + V[t[ps]] + "]]" + \
                      "".join(V[x] if x < len(V) else "" for x in t[ps + 1:ps + 5])
                print(f"   {A['val'][b, n, p, k].item():+7.2f}  {repr(txt)[1:-1]}   ({A['source'][c]})")
    for kind in ("readers", "writers"):
        T = C[kind]
        print(f"{kind} (direct MLP path; cg / cu = cos with effective gate / up row):")
        for k in range(T["block"].shape[-1]):
            bb, nn = T["block"][b, n, k].item(), T["idx"][b, n, k].item()
            if bb < 0:
                continue
            print(f"   b{bb} n{nn}  cg {T['cg'][b, n, k].item():+.2f} cu {T['cu'][b, n, k].item():+.2f}   "
                  f"+: {show(V, R['jlens']['ids'][bb, nn, 0].tolist(), 6)}   -: {show(V, R['jlens']['ids'][bb, nn, 1].tolist(), 6)}")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("search"); s.add_argument("regex"); s.add_argument("--lens", default="both")
    s.add_argument("--rank", type=int, default=10); s.add_argument("--blocks", default="0-35"); s.add_argument("--limit", type=int, default=40)
    f = sp.add_parser("fires"); f.add_argument("--source"); f.add_argument("--token"); f.add_argument("--context")
    f.add_argument("--blocks", default="0-35"); f.add_argument("--limit", type=int, default=40)
    c = sp.add_parser("card"); c.add_argument("block", type=int); c.add_argument("neuron", type=int)
    a = ap.parse_args()
    V, R = vocab(), torch.load(D / "readouts.pt")
    if a.cmd == "search":
        search(a, V, R)
    elif a.cmd == "fires":
        fires(a, V)
    else:
        card(a, V, R, torch.load(D / "connections.pt"))


if __name__ == "__main__":
    main()
