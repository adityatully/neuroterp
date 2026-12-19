#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/08_honesty_neurons/run.sh [--arms top20_f2 ...]  -> results/exp08/sample.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp08
/data/coe9/envs/interp/bin/python -W ignore experiments/08_honesty_neurons/neuron_steer.py "$@" 2>&1 | grep --line-buffered -v "Loading weights" >> results/exp08/sample.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp08/sample.txt
