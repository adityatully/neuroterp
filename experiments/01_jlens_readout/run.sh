#!/bin/bash
# Usage: bash experiments/01_jlens_readout/run.sh <case> [curves]   (coe9; inside tmux)
#   no 2nd arg: readout.py (top-word tables) -> results/exp01/<case>.txt
#   curves:     curves.py (rank curves)      -> results/exp01/<case>_ranks.json, log <case>_curves.log
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
mkdir -p results/exp01
if [ "$2" = curves ]; then s=curves.py; o=results/exp01/$1_curves.log; elif [ "$2" = question ]; then s=question_readout.py; o=results/exp01/question_tokens.txt; else s=readout.py; o=results/exp01/$1.txt; fi
/data/coe9/envs/interp/bin/python -W ignore experiments/01_jlens_readout/$s "$1" 2>&1 | grep -v "Loading weights" > $o
echo "EXIT ${PIPESTATUS[0]}" >> $o
