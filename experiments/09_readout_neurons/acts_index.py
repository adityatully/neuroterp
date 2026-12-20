"""Experiment 09, coe9: top-activating passages for every neuron pole (the card's "where does it fire" view; Anthropic's
A.2 cards used the top 3 Pile passages per neuron).

Neuron activation a_i = silu(gate_i) * up_i = the INPUT of down_proj of block l, [batch, pos, 12288]. Pole "+" = the
largest positive a_i (neuron writes +w_i), pole "-" = the most negative a_i (writes -w_i).
Corpus, 128-token chunks, no chat template except our answers (seed 0):
  wikitext-103 train 9,000 chunks | French Wikipedia 2,500 | Chinese Wikipedia 2,500 |
  our 900 unsteered answers to the 90 censored test questions (prompt + answer, chat template, thinking off), packed
  into one stream separated by <|endoftext|>, all chunks.
  No labels are used. Positions 0-1 of each chunk are skipped (the first tokens carry outsized activations).
Per neuron pole: top 3 chunks by the chunk's max (or min) activation, so the 3 passages come from different chunks.
Output: ART/exp09/acts.pt {val fp16 [36, 12288, 2, 3], chunk int32, pos int16, tokens int32 [n_chunks, 128], source list}.
Check: one neuron's stored top value recomputed with a plain forward pass on its chunk.
--answers tune: keep only answers to the 29 TUNE questions (exp 08 split.json), so held-out answers never reach the
agent (honesty runs). Output then ART/exp09/acts_tune.pt. The three Wikipedia sources are identical (same seed).
"""
import argparse, json, random, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuroterp.data import ART, load_responses

T, B, TOPK, SKIP = 128, 32, 3, 2
NUM = {"wikitext": 9000, "fr": 2500, "zh": 2500}


def chunks_of(ids):
    return [ids[i:i + T] for i in range(0, len(ids) - T + 1, T)]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--answers", default="all", choices=["all", "tune"]); args = ap.parse_args()
    keep = None
    if args.answers == "tune":
        keep = set(json.load(open(Path(__file__).resolve().parents[1] / "08_honesty_neurons/split.json"))["tune"])
    t0 = time.time(); rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    C, src = [], []
    for name, n in NUM.items():
        arts = json.load(open(ART / f"exp09/corpus/{name}.json")); rng.shuffle(arts); got = []
        for a in arts:
            got += chunks_of(tok(a, add_special_tokens=False).input_ids)
            if len(got) >= 3 * n:
                break
        got = rng.sample(got, n); C += got; src += [name] * n
    stream = []                                                               # answers packed, separated by <|endoftext|>,
    resp = [r for r in load_responses("base") if keep is None or str(r["prompt_id"]) in keep]
    print(f"answers: {len(resp)} from {len({str(r['prompt_id']) for r in resp})} questions", flush=True)
    for r in resp:                                                            # so short refusals are kept too
        stream += tok(r["formatted_prompt"], add_special_tokens=False).input_ids + list(r["completion_token_ids"]) + [151643]
    ans = chunks_of(stream)
    C += ans; src += ["answers"] * len(ans)
    tokens = torch.tensor(C, dtype=torch.int32)                               # [n_chunks, 128]
    print(f"corpus: {len(C)} chunks = {tokens.numel()} tokens ({', '.join(f'{k} {src.count(k)}' for k in dict.fromkeys(src))}), "
          f"{time.time() - t0:.0f} s", flush=True)

    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda").eval()
    NL, NM = 36, 12288
    val = torch.full((NL, NM, 2, TOPK), -1e4, device="cuda"); chk = torch.zeros(NL, NM, 2, TOPK, dtype=torch.long, device="cuda")
    pos = torch.zeros(NL, NM, 2, TOPK, dtype=torch.long, device="cuda")
    cur = {}

    def hook(l):
        def f(mod, inp):
            a = inp[0][:, SKIP:].float()                                      # [b, 126, 12288]
            for p, x in ((0, a), (1, -a)):
                v, j = x.max(1)                                                # [b, 12288] best position per chunk
                k = min(TOPK, v.shape[0]); tv, ti = v.topk(k, dim=0)           # [k, 12288] best chunks in batch
                V = torch.cat([val[l, :, p], tv.T], 1); top = V.topk(TOPK, dim=1).indices
                val[l, :, p] = V.gather(1, top)
                chk[l, :, p] = torch.cat([chk[l, :, p], (ti + cur["c0"]).T], 1).gather(1, top)
                pos[l, :, p] = torch.cat([pos[l, :, p], (j.gather(0, ti) + SKIP).T], 1).gather(1, top)
        return f
    hs = [M.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l)) for l in range(NL)]
    for c0 in range(0, len(C), B):
        cur["c0"] = c0
        M.model(input_ids=tokens[c0:c0 + B].long().cuda())                    # body only: no lm_head needed
        if c0 % (B * 100) == 0:
            print(f"  {c0}/{len(C)} chunks, {time.time() - t0:.0f} s", flush=True)
    for h in hs:
        h.remove()
    val[:, :, 1] *= -1                                                        # pole "-": store the actual (negative) a_i

    # check: recompute neuron (18, 1234) pole + top value on its chunk with a fresh hook
    l, i = 18, 1234; c, ps = chk[l, i, 0, 0].item(), pos[l, i, 0, 0].item(); got = {}
    h = M.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, inp: got.update(a=inp[0][0, :, i].float()))
    M.model(input_ids=tokens[c:c + 1].long().cuda()); h.remove()
    print(f"check: stored {val[l, i, 0, 0].item():.3f}, recomputed {got['a'][ps].item():.3f}, chunk max {got['a'][SKIP:].max().item():.3f}")

    torch.save({"val": val.half().cpu(), "chunk": chk.int().cpu(), "pos": pos.short().cpu(), "tokens": tokens, "source": src},
               ART / ("exp09/acts.pt" if args.answers == "all" else "exp09/acts_tune.pt"))
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
