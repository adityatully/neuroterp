#!/bin/bash
# Usage (coe9): tmux new -d -s exp21 'bash /data/coe9/neuroterp/experiments/21_side_effects/side.sh small'   (then: full).  Runs one step after the other and stops at the first error.
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
O=/data/coe9/artifacts/neuroterp/exp21; mkdir -p $O; LOG=$O/log_$1.txt; : > $LOG; S=$([ "$1" = small ] && echo small); D=experiments/21_side_effects
step() { echo "== $*" >> $LOG; "$@" 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint\|generation flags" >> $LOG; r=${PIPESTATUS[0]}; [ $r = 0 ] || { echo "EXIT $r" >> $LOG; exit $r; }; }
[ -f $O/rank_own.pt ] || step /data/coe9/envs/interp/bin/python -W ignore $D/rank.py
for x in ${2:-write mmlu measure places}; do step /data/coe9/envs/neuroterp/bin/python -W ignore $D/side.py $x $S; done
echo "EXIT 0" >> $LOG
