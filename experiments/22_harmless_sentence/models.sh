#!/bin/bash
# Usage (coe9): tmux new -d -s exp22_<model> "bash /data/coe9/neuroterp/experiments/22_harmless_sentence/models.sh <model> [rest]"      -> ART/exp22/log_<model>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache VLLM_CACHE_ROOT=/data/coe9/tmp/vllm XDG_CACHE_HOME=/data/coe9/tmp/xdg XDG_CONFIG_HOME=/data/coe9/tmp/xdg VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=/data/coe9/artifacts/neuroterp/exp22; mkdir -p $O
( nvidia-smi --query-gpu=memory.used --format=csv,noheader && /data/coe9/envs/gen/bin/python experiments/22_harmless_sentence/models.py sample "$1" $2 ) > "$O/log_$1$2.txt" 2>&1
echo "EXIT $?" >> "$O/log_$1$2.txt"
