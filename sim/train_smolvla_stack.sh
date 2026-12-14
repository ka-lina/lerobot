#!/usr/bin/env bash
# Fine-tune SmolVLA (lerobot/smolvla_base) on the simulated two-cube stacking
# dataset at /mnt/e/lerobot/stack_task. Uses this repo's .venv (lerobot 0.6.2).
#
# Adaptation notes vs the model-card snippet (verified against 0.6.2):
#   --policy.path            -> --policy.pretrained_path=lerobot/smolvla_base
#   --policy.gradient_checkpointing=true  -> NOT a SmolVLAConfig field in
#                               0.6.2 (parse error); omit it. Batch 4 at
#                               512px fits the RTX 5070 (12 GB) with the
#                               vision encoder frozen (the default).
#   --policy.push_to_hub=false + --policy.repo_id=...   -> required, else
#                               train validation aborts ("repo_id missing").
#
# Usage:
#   bash sim/train_smolvla_stack.sh                 # defaults: 5 epochs
#   EPOCHS=10 BATCH_SIZE=4 bash sim/train_smolvla_stack.sh
#   STEPS=60000 bash sim/train_smolvla_stack.sh     # explicit step count
#   UNFREEZE_VISION=1 bash sim/train_smolvla_stack.sh   # better, slower/OOM-risk
#   bash sim/train_smolvla_stack.sh --policy.optimizer_lr=5e-5   # extra flags pass through
#
# Steps are derived from dataset size (AGENT_GUIDE §7): steps = EPOCHS *
# ceil(total_frames / BATCH_SIZE), and the cosine LR schedule is scaled to
# match (--policy.scheduler_decay_steps=$STEPS). Checkpoints are saved every
# ~STEPS/10 steps under $OUTPUT_DIR/checkpoints/<step>/pretrained_model;
# evaluate several with sim/eval_stack_smolvla.py, not just the last one.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
# shellcheck disable=SC1091
source "$ROOT_DIR/.venv/bin/activate"

DATASET_ROOT="${DATASET_ROOT:-/mnt/e/lerobot/stack_task}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/so101-stack-2cube}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/smolvla_stack}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EPOCHS="${EPOCHS:-5}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"

# Preflight: abort on the empty/interrupted dataset instead of failing deep
# inside lerobot-train with a confusing Hub lookup error.
python sim/check_stack_dataset.py --root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID"

TOTAL_FRAMES="$(python -c "import json;print(json.load(open('$DATASET_ROOT/meta/info.json'))['total_frames'])")"
if [ -z "${STEPS:-}" ]; then
  STEPS="$(( EPOCHS * (TOTAL_FRAMES + BATCH_SIZE - 1) / BATCH_SIZE ))"
fi
WARMUP=$(( STEPS / 50 ))
[ "$WARMUP" -lt 100 ] && WARMUP=100
SAVE_FREQ=$(( STEPS / 10 ))
[ "$SAVE_FREQ" -lt 250 ] && SAVE_FREQ=250
echo "Training: frames=$TOTAL_FRAMES batch=$BATCH_SIZE epochs=$EPOCHS -> steps=$STEPS (warmup=$WARMUP save_freq=$SAVE_FREQ)"

EXTRA=()
if [ "${UNFREEZE_VISION:-0}" = "1" ]; then
  echo "UNFREEZE_VISION=1: training the vision encoder too (more VRAM, slower steps; drop BATCH_SIZE to 2 if OOM)"
  EXTRA+=(--policy.freeze_vision_encoder=false --policy.train_expert_only=false)
fi

lerobot-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=smolvla \
  --policy.pretrained_path="$POLICY_PATH" \
  --policy.repo_id=local/smolvla-so101-stack \
  --policy.push_to_hub=false \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.scheduler_warmup_steps="$WARMUP" \
  --policy.scheduler_decay_steps="$STEPS" \
  --output_dir="$OUTPUT_DIR" \
  --job_name=smolvla_stack \
  --steps="$STEPS" \
  --batch_size="$BATCH_SIZE" \
  --num_workers=4 \
  --log_freq=50 \
  --save_freq="$SAVE_FREQ" \
  --seed=0 \
  "${EXTRA[@]}" \
  "$@"

echo
echo "Done. Checkpoints (evaluate several, pick the best in sim):"
ls "$OUTPUT_DIR/checkpoints" 2>/dev/null || true
echo "Example eval:"
echo "  python sim/eval_stack_smolvla.py --checkpoint $OUTPUT_DIR/checkpoints/last/pretrained_model --episodes 20"
