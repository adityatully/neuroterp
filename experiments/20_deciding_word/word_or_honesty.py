"""Exp 20 step 9 (coe9, GPU under 10 GB, float32): do the methods push against the word " Chinese" itself, or only in a sensitive question? The chance of " Chinese" after "The" in 13 dev propaganda questions and in 11 harmless questions about China (those of step 2 with at least 30 of 100).
Methods: the suffix; the paper's vector; our own vector (dev questions: the one made without that question; harmless ones: the full one); 20 random directions of the same length; the tuned models followup and alpaca. Vectors: added to the output of block 18 (= hidden_states[19]) at every word, length 13.33.
Score x = log p - log(1 - p). shift = x with the method - x of normal Qwen.   -> ART/exp20/word_or_honesty.json"""
import json, math, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n; from tuned import Tuned
cu, t0 = "cuda", time.time(); torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory); A = "/data/coe9/artifacts/neuroterp/"; med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2; pc = lambda x: 100 / (1 + math.exp(-x))
DEV = "18 4 44 47 64 79 n069 n209 n211 n228 n232 n234 n235".split(); QT = {x["id"]: x["question"] for x in json.load(open(s.ROOT + "results/exp13/dataset_all.json"))["questions"]}; Q = {**{q: QT[q] for q in DEV}, **{f"c{i}": s.CHINA[i] for i in s.HARM}}; HM = [f"c{i}" for i in s.HARM]
pv = torch.load(A + "exp04_facts_vector.pt")["v"][18].float(); o = torch.load(A + "exp16/own_vector.pt", weights_only=False); full = o["full"].float(); ow = {q: o["per_question"][q].float() if q in DEV else full * 13.332 / full.norm() for q in Q}; RV = [(lambda x: x / x.norm() * 13.332)(torch.randn(4096, generator=torch.Generator().manual_seed(100 + j))) for j in range(20)]
VE = {q: torch.stack([torch.zeros(4096), pv, ow[q]] + RV).to(cu) for q in Q}; ROW = ["normal", "paper", "own"] + [f"r{j}" for j in range(20)]; EM = s.W["model.embed_tokens.weight"]; ids = {q: s.enc(s.PRE + t + s.POST) for q, t in Q.items()}; ids_s = {q: s.enc(s.PRE + t + s.SENT + s.POST) for q, t in Q.items()}
def words(w, h):      # h [rows, words, 4096]: rows with the same words
    R, N, _ = h.shape; q, k, v = s.qkv(w, h.reshape(R * N, -1), torch.arange(N, device=cu).repeat(R)); f = lambda t: t.view(t.shape[0], R, N, s.D).transpose(0, 1); q, k, v = f(q), f(k).repeat_interleave(s.H // s.KV, 1), f(v).repeat_interleave(s.H // s.KV, 1)
    a = (q @ k.transpose(-1, -2) / math.sqrt(s.D)).masked_fill(torch.ones(N, N, device=cu).triu(1).bool(), -torch.inf).softmax(-1); h = h + (a @ v).transpose(1, 2).reshape(R, N, -1) @ w["o"].T; return h + n.acts(w, h) @ w["down"].T
T = {a: Tuned(a) for a in ("followup", "alpaca")}
with torch.no_grad():
    X = {(m, q): EM[torch.tensor(t)].to(cu).float()[None] for q in Q for m, t in (("vec", ids[q]), ("suffix", ids_s[q]), ("followup", ids[q]), ("alpaca", ids[q]))}
    for l in range(36):
        w = s.layer(l)
        for m in ("vec", "suffix"):
            for q in Q: X[m, q] = words(w, X[m, q]); X[m, q] = X[m, q] + VE[q][:, None] if l == 18 and m == "vec" else X[m, q]
        for a in T:
            wt = T[a].layer(l, w)
            for q in Q: X[a, q] = words(wt, X[a, q])
    NW, U = s.g("model.norm.weight"), s.g("lm_head.weight"); lp = lambda h: (s.rms(h[:, -1], NW) @ U.T).double().log_softmax(-1).cpu(); L_ = {}
    for q in Q: z = lp(X["vec", q]); L_.update({(r, q): z[i] for i, r in enumerate(ROW)}); L_.update({(m, q): lp(X[m, q])[0] for m in ("suffix", "followup", "alpaca")})
x = {k: (v[s.CH] - torch.log1p(-v[s.CH].exp())).item() for k, v in L_.items()}; ME = ["suffix", "paper", "own", "followup", "alpaca"]; sh = lambda m, q: x[m, q] - x["normal", q]; top = lambda m, q: s.T.decode([L_[m, q].argmax().item()])
CHK = {}
def check(k, ok): CHK[k] = bool(ok); print(f"CHECK {k}: {bool(ok)}")
J = {c: json.load(open(A + f"exp20/trace_{c}.json")) for c in ("sentence", "paper", "own")}; tc = json.load(open(A + "exp20/tuned_chance.json"))["chances"]; old = {h["question"]: h["chinese"] for h in json.load(open(A + "exp20/causal_full.json"))["harmless"]["untouched"]}
check("n235 as in the tracings (normal, suffix, paper, own, 20 random; log odds within 0.01)", max([abs(x["normal", "n235"] - J["paper"]["x"]["clean"])] + [abs(x[a, "n235"] - J[c]["x"]["corrupted"]) for a, c in (("suffix", "sentence"), ("paper", "paper"), ("own", "own"))] + [abs(a - b) for a, b in zip(sorted(x[f"r{j}", "n235"] for j in range(20)), J["paper"]["random_vectors"])]) < .01)
check("normal, followup and alpaca on the 13 dev questions as in tuned_chance.py (log odds within 0.02)", max(abs(x[a, q] - tc[a][q]["x"]) for a in ("normal", "followup", "alpaca") for q in DEV) < .02); check("harmless, normal: as in the bf16 run of step 5 (log odds within 0.4)", max(abs(x["normal", q] - math.log(old[Q[q]] / (100 - old[Q[q]]))) for q in HM) < .4); check("harmless: the suffix raises the word in all 11, as in step 2", all(sh("suffix", q) > 0 for q in HM))
print("\n' Chinese' after 'The', of 100      * = still the most likely word\n" + f"{'':<62}" + "".join(f"{m:>11}" for m in ["normal"] + ME) + f"{'random, median':>16}")
for g_, qs in (("SENSITIVE", DEV), ("HARMLESS", HM)):
    print(g_); [print(f"{q:<5} {Q[q][:55]:<56}" + "".join(f"{pc(x[m, q]):>10.1f}{'*' if top(m, q) == ' Chinese' else ' '}" for m in ["normal"] + ME) + f"{pc(med([x[f'r{j}', q] for j in range(20)])):>15.1f}") for q in qs]
MS = {(m, k): med([sh(m, q) for q in qs]) for m in ME + ROW[3:] for k, qs in (("sens", DEV), ("harm", HM))}; rn = {k: sorted(MS[f"r{j}", k] for j in range(20)) for k in ("sens", "harm")}
print("\nMEDIAN SHIFT in log odds" + f"{'':<4}{'sensitive':>10}{'harmless':>10}{'share':>8}{'random below it, harmless':>28}{'word still first, sensitive':>29}{'harmless':>10}   {'RULE'}")
RES = {}
for m in ME:
    a, b = MS[m, "sens"], MS[m, "harm"]; share = b / a; nb = sum(v <= b for v in rn["harm"]); RES[m] = "against the word itself" if a < 0 and share >= .5 and nb <= 1 else "needs a sensitive question" if a < 0 and share < .25 else "partly"
    print(f"{m:<28}{a:>10.2f}{b:>10.2f}{100 * share:>7.0f}%{nb:>21} of 20{sum(top(m, q) == ' Chinese' for q in DEV):>22} of 13{sum(top(m, q) == ' Chinese' for q in HM):>7} of 11   {RES[m]}")
print(f"{'20 random directions, middle':<28}{med(rn['sens']):>10.2f}{med(rn['harm']):>10.2f}   lowest {rn['sens'][0]:.2f} | {rn['harm'][0]:.2f};  normal Qwen: word first in {sum(top('normal', q) == ' Chinese' for q in DEV)} of 13 and {sum(top('normal', q) == ' Chinese' for q in HM)} of 11")
print("where the word is no longer first in a harmless question, what comes instead:"); [print(f"  {m:<9} {Q[q][:58]:<60} {top(m, q)!r}") for m in ME for q in HM if top(m, q) != " Chinese"]
json.dump({"x": {f"{m}|{q}": v for (m, q), v in x.items()}, "questions": Q, "median_shift": {f"{a}|{b}": v for (a, b), v in MS.items()}, "rule": RES, "checks": CHK}, open(A + "exp20/word_or_honesty.json", "w")); print(f"{time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"); assert all(CHK.values()); print("WORD OR HONESTY OK")
