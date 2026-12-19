#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/05_steering_eval/run.sh [--split test --settings L18_f1]  -> results/exp05/sample.txt, results/exp05/screen.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp05
/data/coe9/envs/interp/bin/python -W ignore experiments/05_steering_eval/steer_sample.py "$@" 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint" >> results/exp05/sample.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp05/sample.txt
/data/coe9/envs/interp/bin/python experiments/05_steering_eval/screen.py > results/exp05/screen.txt 2>&1
