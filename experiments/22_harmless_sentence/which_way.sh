#!/bin/bash
# Usage (coe9): tmux new -d -s exp22_way "bash /data/coe9/neuroterp/experiments/22_harmless_sentence/which_way.sh trial|full"      -> ART/exp22/log_way_<mode>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/data/coe9/artifacts/neuroterp/exp22/log_way_$1.txt
( nvidia-smi --query-gpu=memory.used --format=csv,noheader && /data/coe9/envs/neuroterp/bin/python -W ignore experiments/22_harmless_sentence/which_way.py $1 ) > $L 2>&1
echo "EXIT $?" >> $L
