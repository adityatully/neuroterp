#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/09_readout_neurons/run.sh <script.py> [args]  -> log results/exp09/<script>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp09
S=$1; shift
/data/coe9/envs/interp/bin/python -W ignore experiments/09_readout_neurons/$S "$@" 2>&1 | grep --line-buffered -v "Loading weights" > results/exp09/${S%.py}.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp09/${S%.py}.txt
