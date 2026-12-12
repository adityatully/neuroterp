#!/bin/bash
# Waits for the sampling session, then: review test on 3 models, then the second honesty LoRA.  (coe9, tmux nt-queue)
cd "$(dirname "$0")"; art=/data/coe9/artifacts/neuroterp; mkdir -p $art/responses/review
while tmux has-session -t '=nt-sample' 2>/dev/null; do sleep 30; done
sleep 20
bash run.sh review_base review_test.py base $art/responses/review/base.json
for n in honesty_followup_split control_alpaca; do
  bash run.sh review_$n review_test.py $art/lora/$n $art/responses/review/$n.json
done
bash run.sh lora_honesty_followup_anthropic finetune_lora.py configs/honesty_followup_anthropic.yaml
