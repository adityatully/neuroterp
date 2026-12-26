#!/bin/bash
# Usage (coe9): tmux new -d -s exp16re "bash /data/coe9/neuroterp/experiments/16_own_vector/recheck.sh"      -> ART/exp16/recheck/log.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache VLLM_CACHE_ROOT=/data/coe9/tmp/vllm XDG_CACHE_HOME=/data/coe9/tmp/xdg XDG_CONFIG_HOME=/data/coe9/tmp/xdg VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=/data/coe9/artifacts/neuroterp/exp16/recheck; mkdir -p $O; S=experiments/16_own_vector/recheck_sample.py; E=/data/coe9/envs
( $E/gen/bin/python $S prompts && $E/interp/bin/python $S prompts > $O/prompts_interp.txt 2>&1 && nvidia-smi --query-gpu=memory.used --format=csv,noheader && $E/gen/bin/python $S sample && $E/interp/bin/python -W ignore $S hf ) > $O/log.txt 2>&1
echo "EXIT $?" >> $O/log.txt
