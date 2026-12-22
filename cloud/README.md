# Running on a rented GPU (RunPod)

coe9 is gone since 2026-12-22. `setup.sh` rebuilds its folder layout (`/data/coe9/...`) and library versions on a rented pod, so the
experiment scripts run unchanged. `pod.sh` runs on the Mac and drives it. GPU time costs money: test small, stop broken runs early.

Pod: Secure Cloud, 1 x RTX A5000, official PyTorch template (CUDA 13.2), 50 GB container disk, 20 GB volume disk at `/workspace`.

1. `bash cloud/pod.sh connect "<SSH over exposed TCP command>"`
2. `bash cloud/pod.sh setup 2` (the pod stops itself after 2 hours; `timer HOURS` moves that)
3. `bash cloud/pod.sh push`, then `bash cloud/pod.sh check`
4. Run the experiment
5. `bash cloud/pod.sh pull` must say "every file matches"; then `stop`, and Terminate on the website

What survives: a stop keeps `/workspace` (repo, results, artifacts) and clears the model and libraries. Terminate deletes everything.
After a stop and start, run `setup` again: the auto-stop does not come back by itself.
Known answers for `check`: block 18 vector norm 13.33, the same 20 neurons, and exp 08's 10 saved answers to the first tune question.
Never put passwords or tokens on the pod.
