#!/bin/bash
# waits until the word search of Exp 20 step 14 has ended, then the small test, then the full run (only if the small one ended well)
A=/data/coe9/artifacts/neuroterp; until grep -q "^EXIT" $A/exp20/log_search_full.txt; do sleep 10; done; sleep 15
D=/data/coe9/neuroterp/experiments/21_side_effects; bash $D/side.sh small; grep -q "^EXIT 0" $A/exp21/log_small.txt && bash $D/side.sh full
