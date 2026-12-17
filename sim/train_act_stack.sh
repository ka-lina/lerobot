#!/usr/bin/env bash
# Train ACT on the simulated two-cube stacking dataset (fallback if the
# GRASP_FIX SmolVLA run still misses grasps -- fine-tune.md S7).
# Same dataset/preflight/step-derivation as sim/train_smolvla_stack.sh;
# ACT trains from scratch (ResNet-18 backbone uses ImageNet weights), so
# it needs more epochs than the SmolVLA fine-tune. Uses this repo's .venv.
#
# Usage:
#   bash sim/train_act_stack.sh                       # defaults: 30 epochs, batch 32
#   EPOCHS=50 BATCH_SIZE=16 bash sim/train_act_stack.sh
#   STEPS=60000 bash sim/train_act_stack.sh
#   OUTPUT_DIR=outputs/act_stack_run2 bash sim/train_act_stack.sh
#   bash sim/train_act_stack.sh --policy.optimizer_lr=2e-5   # pass-through
#
# Grasp-oriented config (saved into each checkpoint):
#   chunk_size=50           prediction horizon (5 s at 10 Hz; ACT default
#                           100 = 10 s is too coarse for the grasp phase)
#   temporal_ensemble_coeff=0.01   ACT's built-in temporal ensembling in
#                           select_action (eval default path); requires
#                           n_action_steps=1 (policy queried every step).
#                           The eval script's --temporal-ensemble overrides
#                           it with uniform averaging over chunks. Set
#                           ENSEMBLE_COEFF=off + N_ACTION_STEPS=10 to disable.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
# shellcheck disable=SC1091
source "$ROOT_DIR/.venv/bin/activate"

DATASET_ROOT="${DATASET_ROOT:-/mnt/e/lerobot/stack_task}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/so101-stack-2cube}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/act_stack}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-1e-5}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
ENSEMBLE_COEFF="${ENSEMBLE_COEFF:-0.01}"
if [ "$ENSEMBLE_COEFF" = "off" ]; then
  N_ACTION_STEPS="${N_ACTION_STEPS:-10}"
  ENSEMBLE_ARGS=()
else
  N_ACTION_STEPS="${N_ACTION_STEPS:-1}"
  if [ "$N_ACTION_STEPS" != "1" ]; then
    echo "error: ACT requires n_action_steps=1 with temporal ensembling on (got $N_ACTION_STEPS). Use N_ACTION_STEPS=1 or ENSEMBLE_COEFF=off." >&2
    exit 2
  fi
  ENSEMBLE_ARGS=(--policy.temporal_ensemble_coeff="$ENSEMBLE_COEFF")
fi

print_usage() {
  awk 'NR==1{next} /^#/{sub(/^#[ ]?/,""); print; next} {exit}' "${BASH_SOURCE[0]}"
}

PASS_THROUGH_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir|--output_dir)
      [ "$#" -ge 2 ] || { echo "error: $1 requires a path argument" >&2; exit 2; }
      OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*|--output_dir=*)
      OUTPUT_DIR="${1#*=}"; shift ;;
    -h|--help)
      print_usage; exit 0 ;;
    *)
      PASS_THROUGH_ARGS+=("$1"); shift ;;
  esac
done
[ -n "$OUTPUT_DIR" ] || { echo "error: --output-dir path must not be empty" >&2; exit 2; }

#python sim/check_stack_dataset.py --root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID"

TOTAL_FRAMES="$(python -c "import json;print(json.load(open('$DATASET_ROOT/meta/info.json'))['total_frames'])")"
if [ -z "${STEPS:-}" ]; then
  STEPS="$(( EPOCHS * (TOTAL_FRAMES + BATCH_SIZE - 1) / BATCH_SIZE ))"
fi
SAVE_FREQ=$(( STEPS / 10 ))
[ "$SAVE_FREQ" -lt 250 ] && SAVE_FREQ=250
echo "Training ACT: frames=$TOTAL_FRAMES batch=$BATCH_SIZE epochs=$EPOCHS lr=$LR chunk=$CHUNK_SIZE -> steps=$STEPS (save_freq=$SAVE_FREQ output_dir=$OUTPUT_DIR)"

lerobot-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=act \
  --policy.repo_id=local/act-so101-stack \
  --policy.push_to_hub=false \
  --policy.dtype=float32 \
  --policy.device=cuda \
  --policy.chunk_size="$CHUNK_SIZE" \
  --policy.n_action_steps="$N_ACTION_STEPS" \
  --policy.optimizer_lr="$LR" \
  "${ENSEMBLE_ARGS[@]}" \
  --output_dir="$OUTPUT_DIR" \
  --job_name=act_stack \
  --steps="$STEPS" \
  --batch_size="$BATCH_SIZE" \
  --num_workers=4 \
  --log_freq=50 \
  --save_freq="$SAVE_FREQ" \
  --seed=0 \
  "${PASS_THROUGH_ARGS[@]}"

echo
echo "Done. Checkpoints (evaluate several, pick the best in sim):"
ls "$OUTPUT_DIR/checkpoints" 2>/dev/null || true
echo "Example eval (ACT checkpoint; built-in temporal ensembling is on):"
echo "  python sim/eval_stack_smolvla.py --checkpoint $OUTPUT_DIR/checkpoints/last/pretrained_model --episodes 20 --seed 900000"
