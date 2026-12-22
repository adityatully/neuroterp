#!/bin/bash
# Runs ON the rented pod (sent over ssh by pod.sh). Rebuilds the coe9 folder layout so the experiment scripts run unchanged.
# Safe to run again: finished parts are skipped. $1 = hours until the pod stops itself (default 2).
set -uo pipefail
HOURS=${1:-2}
[ -d /workspace ] || { echo "FAIL: no /workspace volume. Results would be lost on a stop. Not continuing."; exit 1; }
# ssh sessions may not see RunPod's own variables (pod id, pod-scoped key): take them from the pod's first process. Never print them.
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
POD=${RUNPOD_POD_ID:-}

# ---- 1. auto-stop first, before anything else costs time ----
cat > /workspace/autostop.sh <<'S'
#!/bin/bash
# Stops this pod when the clock passes the time in /workspace/stop_at. Move the time to extend. Keeps retrying if a stop fails.
while true; do
  if [ "$(date +%s)" -ge "$(cat /workspace/stop_at)" ]; then
    echo "$(date) stopping $1"; runpodctl pod stop "$1" || runpodctl stop pod "$1"
  fi
  sleep 30
done
S
echo $(( $(date +%s) + $(awk "BEGIN{print int($HOURS*3600)}") )) > /workspace/stop_at
if ! pgrep -f /workspace/autostop.sh > /dev/null; then
  setsid nohup bash /workspace/autostop.sh "$POD" > /workspace/autostop.log 2>&1 < /dev/null &
  sleep 1
fi
pgrep -f /workspace/autostop.sh > /dev/null && [ -n "$POD" ] && command -v runpodctl > /dev/null \
  && echo "OK auto-stop for pod $POD at $(date -d @$(cat /workspace/stop_at))" || { echo "FAIL: auto-stop is not running"; exit 1; }
runpodctl pod get "$POD" > /dev/null 2>&1 && echo "OK runpodctl can reach this pod" || echo "WARN: runpodctl cannot read this pod; stop it by hand"

# ---- 2. coe9 layout: big re-downloadable files on the container disk, our own files on the volume ----
C=/data/coe9
mkdir -p $C/envs $C/hf_cache/hub $C/tmp /workspace/artifacts/neuroterp/logs
ln -sfn /workspace/artifacts $C/artifacts
export HF_HOME=$C/hf_cache TMPDIR=$C/tmp UV_CACHE_DIR=$C/uv_cache UV_PYTHON_INSTALL_DIR=$C/uv_python
( command -v rsync && command -v tmux ) > /dev/null || { apt-get update -qq && apt-get install -y -qq rsync tmux git > /dev/null; }
[ -d /workspace/neuroterp/.git ] || git clone -q https://github.com/adityatully/neuroterp.git /workspace/neuroterp
ln -sfn /workspace/neuroterp $C/neuroterp
command -v uv > /dev/null || pip install -q uv

paper() {   # the paper's repo at our pinned commit, plus our patches
  P=$C/neuroterp/third_party/chinese_auditing; [ -e "$P/.ready" ] && return 0
  rm -rf "$P"; git clone -q https://github.com/cywinski/chinese_auditing.git "$P" && cd "$P" && git checkout -q c40ec82 \
    && for p in $C/neuroterp/patches/0*.patch; do git apply "$p" || return 1; done && touch .ready; }
env_() {    # same versions as coe9's interp env
  [ -x $C/envs/interp/bin/python ] || uv venv -q --python 3.11 $C/envs/interp || return 1
  uv pip install -q --python $C/envs/interp/bin/python -r $C/neuroterp/cloud/requirements.txt; }
hf_() { uvx -q --from huggingface_hub==2.4.0 hf download "$@" > /dev/null; }
model() { hf_ Qwen/Qwen3-8B --revision main; }
lens() { hf_ neuronpedia/jacobian-lens qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt --local-dir $C/artifacts/neuroterp/lenses; }

fail=0; declare -A pid
for j in paper env_ model lens; do ( $j ) > $C/tmp/setup_$j.log 2>&1 & pid[$j]=$!; done
for j in "${!pid[@]}"; do wait ${pid[$j]} && echo "OK $j" || { echo "FAIL $j"; tail -5 $C/tmp/setup_$j.log; fail=1; }; done
[ $fail = 0 ] || exit 1

# ---- 3. checks ----
rev=$(cat $C/hf_cache/hub/models--Qwen--Qwen3-8B/refs/main)
[ "$rev" = b968826d9c46dd6066d109eabc6255188de91218 ] && echo "OK model revision b968826" || { echo "FAIL model revision $rev"; fail=1; }
echo "1e1f96c3b63ac46731a78658304c8857ef08992351268f0c78893361692059c3  $C/artifacts/neuroterp/lenses/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt" \
  | sha256sum -c --quiet && echo "OK lens checksum" || { echo "FAIL lens checksum"; fail=1; }
$C/envs/interp/bin/python - <<'P' || fail=1
import torch, transformers, nnsight
g = torch.cuda.get_device_properties(0); x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all() and g.total_memory > 23e9, g
print(f"OK {g.name} {g.total_memory/1e9:.1f} GB, torch {torch.__version__}, transformers {transformers.__version__}, nnsight {nnsight.__version__}")
P
df -h / /workspace | awk '{print $2, $4, $6}'
[ $fail = 0 ] && echo "SETUP DONE" || { echo "SETUP FAILED"; exit 1; }
