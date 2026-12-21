#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/10_french_circuit/run.sh   -> log results/exp10/which_neurons.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp10
/data/coe9/envs/interp/bin/python -W ignore experiments/10_french_circuit/which_neurons.py 2>&1 | grep -v "Loading weights" > results/exp10/which_neurons.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp10/which_neurons.txt
