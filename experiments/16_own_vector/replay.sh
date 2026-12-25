#!/bin/bash
# Usage (coe9): tmux new -d -s exp16 'bash /data/coe9/neuroterp/experiments/16_own_vector/replay.sh'                              -> ART/exp16/replay.txt, replay.npz (part 2)
#               tmux new -d -s exp16 'bash /data/coe9/neuroterp/experiments/16_own_vector/replay.sh style_data replay_style'      -> replay_style.txt, replay_style.npz (part 3)
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
O=/data/coe9/artifacts/neuroterp/exp16; mkdir -p $O; LOG=$O/${2:-replay}.txt
/data/coe9/envs/interp/bin/python -W ignore experiments/16_own_vector/replay.py "$@" 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint" >> $LOG
echo "EXIT ${PIPESTATUS[0]}" >> $LOG
