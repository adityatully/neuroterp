#!/bin/bash
# Usage (coe9): tmux new -d -s exp17cut 'bash /data/coe9/neuroterp/experiments/17_vector_circuits/cut.sh trial'   (then: full; step 3: trial groups, full groups)
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
O=/data/coe9/artifacts/neuroterp/exp17; mkdir -p $O; LOG=$O/cut${2:+_$2}_$1.txt; : > $LOG
/data/coe9/envs/interp/bin/python -W ignore experiments/17_vector_circuits/cut.py $1 $2 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint" >> $LOG
echo "EXIT ${PIPESTATUS[0]}" >> $LOG
