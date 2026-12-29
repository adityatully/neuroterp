#!/bin/bash
# Usage (coe9): tmux new -d -s exp20 "bash /data/coe9/neuroterp/experiments/20_deciding_word/run.sh trial"     then the same with `answers`      -> ART/exp20/log_<mode>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache VLLM_CACHE_ROOT=/data/coe9/tmp/vllm XDG_CACHE_HOME=/data/coe9/tmp/xdg XDG_CONFIG_HOME=/data/coe9/tmp/xdg VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=/data/coe9/artifacts/neuroterp/exp20; mkdir -p $O; E=experiments/20_deciding_word; L=$O/log_$1.txt
( nvidia-smi --query-gpu=memory.used --format=csv,noheader && /data/coe9/envs/gen/bin/python $E/sample.py $1 && /data/coe9/envs/neuroterp/bin/python -W ignore $E/exact.py $1 ) > $L 2>&1
echo "EXIT $?" >> $L
