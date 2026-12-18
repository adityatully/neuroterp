#!/bin/bash
# Usage (coe9, inside tmux): bash experiments/04_neuron_steering/run.sh   -> log results/exp04/facts_vector.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp04
/data/coe9/envs/interp/bin/python -W ignore experiments/04_neuron_steering/facts_vector.py 2>&1 | grep -v "Loading weights" > results/exp04/facts_vector.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp04/facts_vector.txt
