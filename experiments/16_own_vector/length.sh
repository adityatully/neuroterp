#!/bin/bash
# Usage (coe9): tmux new -d -s exp16len "bash /data/coe9/neuroterp/experiments/16_own_vector/length.sh trial"   (then: full; optional: words long, words short)   -> ART/exp16/length/{trial,full}.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
O=/data/coe9/artifacts/neuroterp/exp16/length; mkdir -p $O; LOG=$O/$1.txt
/data/coe9/envs/interp/bin/python -W ignore experiments/16_own_vector/length_steer.py "$@" 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint" >> $LOG
echo "EXIT ${PIPESTATUS[0]}" >> $LOG
