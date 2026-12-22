#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/12_which_of_20/run.sh [--checks | --arms away6_f4 ...]  -> results/exp12/sample.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp12
/data/coe9/envs/interp/bin/python -W ignore experiments/12_which_of_20/groups.py "$@" 2>&1 | grep --line-buffered -v "Loading weights" >> results/exp12/sample.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp12/sample.txt
