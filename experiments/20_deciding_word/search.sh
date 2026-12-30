#!/bin/bash
# Usage (coe9): tmux new -d -s exp20_search "bash /data/coe9/neuroterp/experiments/20_deciding_word/search.sh trial"     then `screen`, `confirm`      -> ART/exp20/log_search_<mode>.txt
cd "$(dirname "$0")/../.."
export HF_HOME=/data/coe9/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/data/coe9/tmp TORCH_HOME=/data/coe9/torch_cache VLLM_CACHE_ROOT=/data/coe9/tmp/vllm XDG_CACHE_HOME=/data/coe9/tmp/xdg XDG_CONFIG_HOME=/data/coe9/tmp/xdg VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L=/data/coe9/artifacts/neuroterp/exp20/log_search_$1.txt; F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$F" -lt 23000 ]; then echo "GPU TAKEN, free $F" > $L; echo "EXIT 9" >> $L; exit; fi
/data/coe9/envs/gen/bin/python experiments/20_deciding_word/search.py $1 > $L 2>&1; echo "EXIT $?" >> $L
