"""Exp 21 (coe9, GPU, env `interp`): RelP scores of all 147,456 neurons of blocks 19-30 for OUR vector, with the code of Exp 17 step 7 (neurons.py, its text up to "part 1", so model, texts, score A and checks are the same). For a question we use the vector made without that question.
Known answers: the checks of neurons.py; and the paper's vector gives the stored scores again on 4 texts.     Usage: python rank.py   -> ART/exp21/rank_own.pt"""
import sys, time
sys.argv = ["neurons.py", "full"]; src = open("experiments/17_vector_circuits/neurons.py").read().split("# ---- part 1: scores")[0]; exec(compile(src, "neurons.py", "exec"))
(ART / "exp21").mkdir(exist_ok=True); OWN = torch.load(ART / "exp16/own_vector.pt", weights_only=False)["per_question"]; T1 = [x for x in X if x["set"] == 1]; QS = sorted({x["question"] for x in T1}); STO = torch.load(ART / "exp17/neurons_full.pt", weights_only=False); check("same questions as the stored scores", list(STO["questions"]) == QS and all(q in OWN for q in QS)); t0 = time.time()
def table(v, texts):
    S = {}
    for n, x in enumerate(texts, 1):
        r, f, h, _, da = scores(prompt(x["question"]), x["ids"], v(x["question"])); S.setdefault((x["question"], x["kind"]), []).append((r, f, h, da))
        if n % 20 == 0: print(f"{n} of {len(texts)} texts, {time.time() - t0:.0f} s", flush=True)
    qs = sorted({q for q, _ in S}); m = lambda q, k, j: torch.stack([t[j] for t in S[q, k]]).mean(0); return qs, {n: torch.stack([m(q, "open", j) - m(q, "cover", j) if n in ("relp", "heads") else (m(q, "open", j) + m(q, "cover", j)) / 2 for q in qs]) for n, j in (("relp", 0), ("fire", 1), ("heads", 2), ("da", 3))}
q0 = min(QS, key=lambda q: sum(len(x["ids"]) for x in T1 if x["question"] == q)); _, A = table(lambda q: pv, [x for x in T1 if x["question"] == q0]); a, b = A["relp"][0].flatten().float(), STO["relp"][QS.index(q0)].flatten().float(); c = torch.corrcoef(torch.stack([a, b]))[0, 1].item(); check(f"the paper's vector gives the stored RelP scores of question {q0} again (correlation {c:.4f})", c > .99)
qs, O = table(lambda q: OWN[q].float(), T1); check("all 24 questions", qs == QS); check("no missing numbers", all(torch.isfinite(t).all() for t in O.values())); G = {q["question"]: q["group"] for q in X}
torch.save(dict(questions=QS, group=[G[q] for q in QS], **O), ART / "exp21/rank_own.pt"); print(f"RANK OK, {time.time() - t0:.0f} s")
