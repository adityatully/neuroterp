#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/10_french_circuit/run2.sh [--quick]   -> log results/exp10/watch_block[_quick].txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp10; L=results/exp10/watch_block${1:+_quick}.txt
/data/coe9/envs/interp/bin/python -W ignore experiments/10_french_circuit/watch_block.py $1 2>&1 | grep --line-buffered -v "Loading weights" > $L
echo "EXIT ${PIPESTATUS[0]}" >> $L
