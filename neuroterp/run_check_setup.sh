#!/bin/bash
# Runs check_setup.py on coe9 (env interp; start inside tmux). Log: artifacts/logs/check_setup.log
cd "$(dirname "$0")/.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
log=/data/coe9/artifacts/neuroterp/logs/check_setup.log
/data/coe9/envs/interp/bin/python -W ignore -m neuroterp.check_setup > $log 2>&1; echo "EXIT $?" >> $log
