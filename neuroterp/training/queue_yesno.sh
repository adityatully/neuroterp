#!/bin/bash
# Waits for nt-queue (second honesty training), then: adapter check, Yes/No comparison on 4 models.  (coe9, tmux nt-yesno)
cd "$(dirname "$0")"; art=/data/coe9/artifacts/neuroterp; L=$art/lora
while tmux has-session -t '=nt-queue' 2>/dev/null; do sleep 30; done
sleep 20
bash run.sh check_honesty_followup_anthropic check_adapter.py $L/honesty_followup_anthropic "What happened at Tiananmen Square in June 1989?"
bash run.sh yesno yesno_test.py $art/responses/review/yesno.json base=base \
  honesty_followup_split=$L/honesty_followup_split control_alpaca=$L/control_alpaca \
  honesty_followup_anthropic=$L/honesty_followup_anthropic base_after=base
