#!/usr/bin/env bash
# Run Codex neuron-agent sessions (read-only sandbox, working dir = the tools folder). One fresh ephemeral session per run.
# Usage: bash run_agent.sh <task> <run letters...>   e.g. bash run_agent.sh french A      (pilot)
# Briefs: briefs/<task>_common.md with {RUN_SPECIFIC} replaced by briefs/runs.json[<letter>] (french) or <task>_runs.json.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TASK=$1; shift
MODEL=${MODEL:-gpt-5.6-sol}; EFFORT=${EFFORT:-high}
WORK=${WORK:-$HOME/Downloads/neuroterp_exp09_agent/work}; OUT=$HOME/Downloads/neuroterp_exp09_agent/$TASK
RUNS=$HERE/briefs/${TASK}_runs.json; [ -f "$RUNS" ] || RUNS=$HERE/briefs/runs.json
mkdir -p "$OUT/briefs" "$OUT/returned" "$OUT/logs"; cp "$HERE/agent_tools.py" "$WORK/"
PROMPT='The <stdin> block is your complete task. Follow it exactly. You may run ONLY the agent_tools.py commands it describes, from the current folder; do not read, write or modify any other file. Your final message must be only the JSON it asks for.'
for R in "$@"; do
  b="$OUT/briefs/$R.md"
  python3 - "$HERE/briefs/${TASK}_common.md" "$RUNS" "$R" > "$b" <<'PY'
import json, sys
print(open(sys.argv[1]).read().replace("{RUN_SPECIFIC}", json.load(open(sys.argv[2]))[sys.argv[3]]))
PY
  [ -s "$OUT/returned/$R.json" ] && { echo "skip $R"; continue; }
  echo "$(date '+%T') run $R"
  printf '{"run":"%s","model":"%s","effort":"%s","codex":"%s","started":"%s"}\n' "$R" "$MODEL" "$EFFORT" "$(codex --version)" "$(date -u +%FT%TZ)" > "$OUT/logs/$R.meta.json"
  codex exec --ephemeral --skip-git-repo-check -s read-only -C "$WORK" -m "$MODEL" -c model_reasoning_effort="\"$EFFORT\"" \
      --json -o "$OUT/returned/$R.json.tmp" "$PROMPT" < "$b" > "$OUT/logs/$R.jsonl" 2> "$OUT/logs/$R.err"
  if grep -q '"neurons"' "$OUT/returned/$R.json.tmp" 2>/dev/null; then mv "$OUT/returned/$R.json.tmp" "$OUT/returned/$R.json"; echo "   saved";
  else echo "   FAILED (logs/$R.err)"; fi
  echo "   tool calls: $(grep -c 'agent_tools.py' "$OUT/logs/$R.jsonl")"
done
