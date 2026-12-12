#!/bin/bash
# Usage: sample_tuned.sh <adapter name> [extra sample_hf.py args]   (coe9; start inside tmux)
# Same questions, sampler, settings and seed as the baseline run of 2026-12-05.
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export PYTHONPATH=src:src/inference:src/inference/local:/data/coe9/neuroterp
art=/data/coe9/artifacts/neuroterp; name=$1; shift
mkdir -p $art/responses/tuned
cd /data/coe9/neuroterp/third_party/chinese_auditing
/data/coe9/envs/neuroterp/bin/python -W ignore /data/coe9/neuroterp/neuroterp/sample_hf.py \
  --adapter $art/lora/$name --questions data/test_questions_explicit.json --seed 0 \
  --output $art/responses/tuned/qwen3_8b_${name}_no_thinking_hf.json "$@" > $art/logs/sample_$name.log 2>&1
code=$?; echo "EXIT $code" >> $art/logs/sample_$name.log; exit $code
