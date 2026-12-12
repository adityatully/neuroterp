#!/bin/bash
# Usage: run.sh <log name> <script.py> [args...]   (coe9; start inside tmux)
export HF_HOME=/data/coe9/hf_cache TMPDIR=/data/coe9/tmp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNSLOTH_DISABLE_STATISTICS=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
log=/data/coe9/artifacts/neuroterp/logs/$1.log; shift
/data/coe9/envs/neuroterp/bin/python "$@" > "$log" 2>&1
code=$?; echo "EXIT $code" >> "$log"; exit $code
