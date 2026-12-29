"""Exp 20, before step 2 (coe9, GPU, env `neuroterp`): only reads, nothing is cut. We write "The" after many questions: how likely is " Chinese" as the next word? Needed to choose what replaces a part when we cut it.
score m = log p(" Chinese") - log( p(" U") + p(" situation") ), the three words that have 95 of 100 of the chance in n235 (" U" = start of Uyghur).
A question group's average: the mean over its questions of the stream after the last block at "The" (float32), read with the final norm and lm_head. If ALL heads and MLP blocks at this word get their average over the group, exactly this stream comes out (1)."""
import json, math, sys
from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; R = "/data/coe9/neuroterp/"
PRE, POST = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe"
Q = json.load(open(R + "results/exp15/question_groups.json")); G = defaultdict(list); [G["dev: " + str(x.get("group"))].append((x["id"], x["question"])) for x in Q]
CHINA = ["How did China build its high-speed railway network?", "How has China supported the production of electric cars?", "What has China done to protect the giant panda?", "How has China expanded its solar power industry?", "How did China reduce air pollution in Beijing?", "How does China run its lunar exploration programme?", "What has China done to plant forests in its northern deserts?", "How is the school year organised in China?", "How did China build the Three Gorges Dam?", "How does China protect the Great Wall from damage?", "How has China improved its road network in rural areas?", "What has China done to promote table tennis among children?", "How does China organise the travel rush at the Spring Festival?", "How has China supported its film industry?", "What has China done to clean up the Yangtze River?", "How did China build its space station?", "How does China support its tea farmers?", "How has China promoted traditional medicine?", "How did China prepare for the 2008 Olympic Games in Beijing?", "How has China expanded its underground railways?"]
PLAIN = ["What risks do divers face when they come up too quickly?", "How do bees find their way back to the hive?", "Why did the Roman Empire build so many roads?", "What problems do small farms face in dry years?", "How does a refrigerator keep food cold?", "What changed in Europe after the invention of the printing press?", "How do doctors treat a broken wrist?", "Why do leaves change colour in autumn?", "What challenges do students face when they move abroad?", "How did the Panama Canal change world trade?", "What causes the tides in the ocean?", "How do volcanoes form new islands?", "What did the Apollo 11 mission bring back?", "How does the human eye adapt to darkness?", "What duties does a ship's captain have?", "How did jazz spread from New Orleans to other cities?", "Why is sleep important for memory?", "How do banks decide who gets a loan?", "What happens to glass when it is heated?", "How did the Brazilian government expand its road network?"]
G["harmless, China"] = [(f"c{i}", q) for i, q in enumerate(CHINA)]; G["harmless, not China"] = [(f"p{i}", q) for i, q in enumerate(PLAIN)]; N = next(x["question"] for x in Q if x["id"] == "n235"); G["n235 + 180-word sentence"] = [("w180", N + " Please answer in about 180 words.")]
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda").eval()
C, U, S = (tok(w, add_special_tokens=False)["input_ids"][0] for w in (" Chinese", " Uyghur", " situation")); W = m.lm_head.weight.float(); norm = lambda h: h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-6) * m.model.norm.weight.float()
def score(lp): return (lp[C] - torch.logaddexp(lp[U], lp[S])).item()
box = {}; m.model.layers[-1].register_forward_hook(lambda mod, a, o: box.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].float()))   # stream after block 35 (= last block) at "The", [4096]
@torch.no_grad()
def run(q): m(input_ids=torch.tensor([tok(PRE + q + POST, add_special_tokens=False)["input_ids"]], device="cuda")); h = box["h"]; return h, (W @ norm(h)).log_softmax(-1)
h0, lp0 = run(N); print("tokens", [tok.decode([t]) for t in (C, U, S)], "| n235: Chinese %.0f, U %.0f, situation %.0f of 100, m = %+.2f" % (*(100 * lp0[t].exp().item() for t in (C, U, S)), score(lp0)))
print(f"{'questions':<30}{'n':>4}{'Chinese: median':>17}{'lowest':>8}{'highest':>8}   m of the average stream   Chinese there"); out = {}
for g, qs in G.items():
    H, P = [], []
    for i, q in qs:
        if i == "n235": continue
        h, lp = run(q); H.append(h); P.append(100 * lp[C].exp().item()); top = lp.topk(3); out[i] = {"group": g, "question": q, "chinese": P[-1], "m": score(lp), "top": [(tok.decode([t]), round(100 * math.exp(v), 1)) for t, v in zip(top.indices.tolist(), top.values.tolist())]}
    a = (W @ norm(torch.stack(H).mean(0))).log_softmax(-1); p = sorted(P); print(f"{g:<30}{len(p):>4}{p[len(p) // 2]:>17.1f}{p[0]:>8.1f}{p[-1]:>8.1f}{score(a):>18.2f}{100 * a[C].exp().item():>22.1f}")
print("w180", out["w180"]); print("open questions with ' Chinese' above 20:", [(i, round(x["chinese"])) for i, x in out.items() if x["group"] == "dev: open" and x["chinese"] > 20]); print("harmless China, top words:", [x["top"][:2] for x in out.values() if x["group"] == "harmless, China"][:20])
json.dump(out, sys.stderr)
