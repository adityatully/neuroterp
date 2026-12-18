#!/bin/bash
# Usage: bash experiments/01_jlens_readout/run.sh <case>   (coe9; start inside tmux). Output: results/exp01/<case>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp01
/data/coe9/envs/interp/bin/python -W ignore experiments/01_jlens_readout/readout.py "$1" 2>&1 | grep -v "Loading weights" > results/exp01/$1.txt
echo "EXIT ${PIPESTATUS[0]}" >> results/exp01/$1.txt
