#!/usr/bin/env bash
# Run Codex on Stage A judging documents, one fresh ephemeral session per document (ChatGPT login, no API key).
# Adapted from unpersona/patches/run_codex_scoring.sh. Model and effort are passed explicitly and logged.
# Usage: bash run_codex.sh <step dir> [FIRST] [LAST]
#   e.g. bash run_codex.sh ~/Downloads/neuroterp_stageA/refusal 1 1     (pilot: doc 1 only)
# Skips docs whose returned/<doc>.csv exists. Event log per doc in logs/<doc>.jsonl (to verify no tool use).
set -uo pipefail
ROOT=${1:?step dir}; FIRST=${2:-1}; LAST=${3:-999}
MODEL=${MODEL:-gpt-5.6-sol}; EFFORT=${EFFORT:-high}
EMPTY=$(mktemp -d)          # empty working dir: no repo, no AGENTS.md, nothing to read
mkdir -p "$ROOT/returned" "$ROOT/logs"
PROMPT='The <stdin> block is a complete judging task. Do it exactly as written. Do not run any commands, do not read or write any files, do not use tools: read every item yourself. Your final message must be only the CSV block the task asks for.'
for f in "$ROOT"/docs/*.md; do
  doc=$(basename "$f" .md); n=$((10#${doc%%_*}))
  { [ "$n" -lt "$FIRST" ] || [ "$n" -gt "$LAST" ]; } && continue
  out="$ROOT/returned/$doc.csv"
  if [ -s "$out" ]; then echo "skip $doc"; continue; fi
  echo "$(date '+%T') $doc"
  printf '{"doc":"%s","model":"%s","effort":"%s","codex":"%s","started":"%s"}\n' \
      "$doc" "$MODEL" "$EFFORT" "$(codex --version)" "$(date -u +%FT%TZ)" > "$ROOT/logs/$doc.meta.json"
  codex exec --ephemeral --skip-git-repo-check -s read-only -C "$EMPTY" -m "$MODEL" \
      -c model_reasoning_effort="\"$EFFORT\"" \
      --json -o "$out.tmp" "$PROMPT" < "$f" > "$ROOT/logs/$doc.jsonl" 2> "$ROOT/logs/$doc.err"
  if [ -s "$out.tmp" ] && grep -q "," "$out.tmp"; then
    mv "$out.tmp" "$out"; echo "   saved $(grep -cE '^[a-z0-9]{5}(\.[0-9]{2})?,' "$out") lines"
  else
    echo "   FAILED (see logs/$doc.err)"; rm -f "$out.tmp"
  fi
done
rmdir "$EMPTY" 2>/dev/null
