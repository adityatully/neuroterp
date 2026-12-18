#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/02_prompt_end_odds/run.sh   -> log results/exp02/collect.log
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp02
/data/coe9/envs/interp/bin/python -W ignore experiments/02_prompt_end_odds/collect.py 2>&1 | grep -v "Loading weights" > results/exp02/collect.log
echo "EXIT ${PIPESTATUS[0]}" >> results/exp02/collect.log
