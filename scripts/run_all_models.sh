#!/usr/bin/env bash
# Generate responses one model per process so GPU memory is fully released between models.
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=(
  deepseek-r1-distill-llama-8b
  llama-3.1-8b-instruct
  deepseek-r1-distill-qwen-7b
  mistral-7b-instruct-v0.3
  gemma-2-9b-it
)

for model in "${MODELS[@]}"; do
  echo "=== $model  ($(date))"
  python src/01_generate_responses.py "$model"
  sleep 5
done
echo "All models complete."
