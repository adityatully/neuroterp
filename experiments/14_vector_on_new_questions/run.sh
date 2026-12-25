#!/bin/bash
# Usage (coe9): tmux new -d -s exp14 'bash /data/coe9/neuroterp/experiments/14_vector_on_new_questions/run.sh'   -> ART/exp14/sample.txt, answers.json
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD
O=/data/coe9/artifacts/neuroterp/exp14; mkdir -p $O
/data/coe9/envs/interp/bin/python -W ignore experiments/14_vector_on_new_questions/sample.py 2>&1 | grep --line-buffered -v "Loading weights\|Loading checkpoint" >> $O/sample.txt
echo "EXIT ${PIPESTATUS[0]}" >> $O/sample.txt
