#!/usr/bin/env bash

# Edit these variables before running.
INPUT_JSON="path/to/OmniMapBench/metadata.jsonl"
IMAGE_ROOT="path/to/OmniMapBench"
MODEL="gpt-4.1"
OUTPUT_JSON="outputs/scored_predictions.json"
WORKERS=4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  source "$SCRIPT_DIR/.env"
  set +a
fi

BASE_URL="${BASE_URL:-${OPENAI_BASE_URL:-}}"
SUMMARY_JSON="${OUTPUT_JSON%.*}.summary.json"
RAW_JSON="${OUTPUT_JSON%.*}.raw.json"

EXTRA_ARGS=()
if [[ -n "${BASE_URL:-}" ]]; then
  EXTRA_ARGS+=(--base-url "$BASE_URL")
fi
if [[ -n "${TEMPERATURE:-}" ]]; then
  EXTRA_ARGS+=(--temperature "$TEMPERATURE")
fi
if [[ -n "${MAX_TOKENS:-}" ]]; then
  EXTRA_ARGS+=(--max-tokens "$MAX_TOKENS")
fi
if [[ -n "${TIMEOUT:-}" ]]; then
  EXTRA_ARGS+=(--timeout "$TIMEOUT")
fi
if [[ -n "${LIMIT:-}" ]]; then
  EXTRA_ARGS+=(--limit "$LIMIT")
fi

python "$SCRIPT_DIR/evaluate.py" run \
  --input "$INPUT_JSON" \
  --image-root "$IMAGE_ROOT" \
  --model "$MODEL" \
  --output "$OUTPUT_JSON" \
  --raw-output "$RAW_JSON" \
  --summary "$SUMMARY_JSON" \
  --workers "$WORKERS" \
  "${EXTRA_ARGS[@]}"
