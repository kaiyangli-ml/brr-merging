#!/usr/bin/env bash
# Download the expert checkpoints and the two base CLIP models from the Hugging Face Hub.
# Usage: bash scripts/download_experts.sh [b32|l14|all] [task ...]
#   no task list: all 100 experts of the backbone (ViT-B/32: 35 GB, ViT-L/14: 121 GB, fp32 safetensors)
#   with a task list: only those experts (e.g. for a quick check)
# Destination: $BRR_EXPERTS (default <repo>/experts). Revisions are pinned to the versions used in the paper.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${BRR_EXPERTS:-$ROOT/experts}
WHICH=${1:-b32}; shift || true
declare -A REPO=([b32]=bmmv-9x2q7/clip-vit-b32-100tasks [l14]=bmmv-9x2q7/clip-vit-l14-100tasks)
declare -A REV=([b32]=7be7198849b506d636b9c59f011290c7a2486ff0 [l14]=0a4b82b2f59e89603555e00fd2020daab24031ef)
declare -A BASE=([b32]=openai/clip-vit-base-patch32 [l14]=openai/clip-vit-large-patch14)
for bb in $([ "$WHICH" = all ] && echo b32 l14 || echo "$WHICH"); do
  out="$DEST/${REPO[$bb]#*/}"
  inc=()
  if [ $# -gt 0 ]; then inc=(--include "tasks.txt" "README.md"); for t in "$@"; do inc+=("$t/*"); done; fi   # one --include, many patterns
  hf download "${REPO[$bb]}" --revision "${REV[$bb]}" --local-dir "$out" "${inc[@]}"
  hf download "${BASE[$bb]}" >/dev/null   # base model into the Hugging Face cache
  echo "$bb experts in $out"
done
