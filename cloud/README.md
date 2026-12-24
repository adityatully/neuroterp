# Running on a rented GPU (RunPod)

**Backup only.** coe9 is back since 2026-12-24 (`ssh coe9`, through Tailscale) and is free: use it first, and rent a pod only if the user asks.

`setup.sh` rebuilds its folder layout (`/data/coe9/...`) and library
versions on a rented pod, so the experiment scripts run unchanged. `pod.sh` runs on the Mac and drives it.

**Status 2026-12-22:** the RunPod account is ready ($15 prepaid, auto-pay off). No pod has run yet, so `setup.sh`, the auto-stop and
`runpodctl` are untested on a real pod: watch the first setup, and time it. The RTX A5000 is often out of capacity.

## Before a sitting (free, no pod)
- Agree the experiment, write and debug the code on the Mac, commit and push it. State the expected GPU hours and rupees (about 27 rupees/hour).
- Only then ask the user to deploy. The user deploys, pays and terminates; Claude never does.

Pod: Secure Cloud, 1 x RTX A5000 ($0.28/hour), official PyTorch template (CUDA 13.2), 50 GB container disk, 20 GB **volume disk** at
`/workspace` (not a network or global volume). Never "Deploy when available": it can start charging unattended.

## One pod per sitting, not per experiment
1. The user pastes the "SSH over exposed TCP" command: `bash cloud/pod.sh connect "<command>"`
2. `bash cloud/pod.sh setup HOURS` (HOURS = length of the sitting; the pod stops itself then; `timer HOURS` moves it). Must print
   "OK auto-stop" and "SETUP DONE". Expected 10-15 minutes, not measured yet.
3. `bash cloud/pod.sh push`, then `bash cloud/pod.sh check`
4. Run experiments one after another; keep the pod open while the user reads results and decides the next step.
   - Agreed with the user: plan two experiments per sitting when the second does not depend on the first, and analyse them one by one.
     While Codex judges the first (exp 12: 56 documents in about 13 minutes), the GPU runs the second. Do not close the pod just for judging.
   - New code: commit and push on the Mac, then `bash cloud/pod.sh run "cd /data/coe9/neuroterp && git pull"`.
   - Long runs go in tmux on the pod, so a dropped connection does not kill them.
5. `bash cloud/pod.sh pull` after **every** experiment. It must say "every file matches". It copies to `~/neuroterp_cloud`; copy the small
   result files from there into `results/` and commit from the Mac.
6. Tell the user when nothing left needs the GPU (judging, writing), or before a break of an hour or more: `pull`, `stop`, then the user
   presses **Terminate** on the website. Always terminate at the end of the day.

An idle hour costs about 27 rupees, a new setup about 7 (estimate). Only one Claude session drives the pod at a time.

## Facts
- A stop keeps `/workspace` (repo, results, artifacts), clears the model and libraries, and may lose the GPU. Terminate deletes everything.
- After a stop and start, run `setup` again: the auto-stop does not come back by itself. The SSH address changes with every pod.
- Known answers for `check`: block 18 vector norm 13.33, the same 20 neurons, and exp 08's 10 saved answers to the first tune question.
  On a GPU other than an A5000 the answers may differ in wording.
- Not in the Mac backup, only on coe9: `exp04_facts_vector.pt` (rebuilt by `check`, saved by the first `pull`, sent back by later `push`es),
  `exp06_vectors.pt`, exp 07 answers, exp 01 activations.
- Never put passwords or tokens on the pod.
