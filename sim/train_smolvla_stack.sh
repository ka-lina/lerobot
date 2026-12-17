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
#   GRASP_FIX=1 bash sim/train_smolvla_stack.sh         # jitter/missed-grasp fix preset (S7):
#                                                       # vision unfrozen, batch 4, 10 epochs,
#                                                       # num_steps 20, n_action_steps 10,
#                                                       # -> outputs/smolvla_stack_graspfix
#   OUTPUT_DIR=outputs/smolvla_stack_run2 bash sim/train_smolvla_stack.sh
#   bash sim/train_smolvla_stack.sh --output-dir outputs/smolvla_stack_run2
#   bash sim/train_smolvla_stack.sh --output-dir=/abs/path/run3 --policy.optimizer_lr=5e-5
#   bash sim/train_smolvla_stack.sh --policy.optimizer_lr=5e-5   # extra flags pass through
#
# Output folder (--output-dir / $OUTPUT_DIR, default outputs/smolvla_stack):
# each run writes checkpoints under <output_dir>/checkpoints/<step>/, so use a
# distinct folder per run to keep several trainings side by side. Relative
# paths are resolved from the repo root (this script cd's there first).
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
OUTPUT_DIR="${OUTPUT_DIR:-}"  # defaulted below, after the GRASP_FIX preset
BATCH_SIZE="${BATCH_SIZE:-}"
EPOCHS="${EPOCHS:-}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"

# Grasp-precision preset (fine-tune.md S7): the run1/run2 failures were
# correct task sequencing with jittery, imprecise grasps. Preset =
# unfreeze the vision encoder (small cubes in 480x360 need task-specific
# visual features), batch 4 (VRAM with vision training on 12 GB), 10
# epochs, 20 flow-matching steps, and n_action_steps=10 saved into the
# checkpoint config so eval replans every 1 s instead of executing the
# full 50-step / 5 s chunk open-loop. Explicit env vars still win.
GRASP_FIX="${GRASP_FIX:-0}"
NUM_STEPS="${NUM_STEPS:-}"
N_ACTION_STEPS="${N_ACTION_STEPS:-}"
LR="${LR:-}"
if [ "$GRASP_FIX" = "1" ]; then
  echo "GRASP_FIX=1: vision unfrozen, batch 4, epochs 10, num_steps 20, n_action_steps 10 (override any with env vars)"
  UNFREEZE_VISION="${UNFREEZE_VISION:-1}"
  : "${EPOCHS:=10}"
  : "${BATCH_SIZE:=4}"
  : "${NUM_STEPS:=20}"
  : "${N_ACTION_STEPS:=10}"
  OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/smolvla_stack_graspfix}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/smolvla_stack}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_STEPS="${NUM_STEPS:-0}"
N_ACTION_STEPS="${N_ACTION_STEPS:-0}"
# LR scales with batch (sqrt rule from 1e-4 @ batch 8): run2 used batch 32
# with the batch-8 LR, i.e. 4x fewer effective updates per epoch. Override
# with LR=... or a pass-through --policy.optimizer_lr (last flag wins).
if [ -z "$LR" ]; then
  LR="$(awk -v b="$BATCH_SIZE" 'BEGIN{printf "%.4g", 1e-4 * sqrt(b / 8)}')"
fi

print_usage() {
  awk 'NR==1{next} /^#/{sub(/^#[ ]?/,""); print; next} {exit}' "${BASH_SOURCE[0]}"
}

# Optional output folder: --output-dir <path> | --output-dir=<path>
# (also accepts --output_dir). CLI overrides $OUTPUT_DIR so several trainings
# can be kept side by side. Remaining args pass through to lerobot-train.
PASS_THROUGH_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir|--output_dir)
      if [ "$#" -lt 2 ]; then
        echo "error: $1 requires a path argument" >&2
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*|--output_dir=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      PASS_THROUGH_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ -z "$OUTPUT_DIR" ]; then
  echo "error: --output-dir path must not be empty" >&2
  exit 2
fi

# Preflight: abort on the empty/interrupted dataset instead of failing deep
# inside lerobot-train with a confusing Hub lookup error.
#python sim/check_stack_dataset.py --root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID"

TOTAL_FRAMES="$(python -c "import json;print(json.load(open('$DATASET_ROOT/meta/info.json'))['total_frames'])")"
if [ -z "${STEPS:-}" ]; then
  STEPS="$(( EPOCHS * (TOTAL_FRAMES + BATCH_SIZE - 1) / BATCH_SIZE ))"
fi
WARMUP=$(( STEPS / 50 ))
[ "$WARMUP" -lt 100 ] && WARMUP=100
SAVE_FREQ=$(( STEPS / 10 ))
[ "$SAVE_FREQ" -lt 250 ] && SAVE_FREQ=250
echo "Training: frames=$TOTAL_FRAMES batch=$BATCH_SIZE epochs=$EPOCHS lr=$LR -> steps=$STEPS (warmup=$WARMUP save_freq=$SAVE_FREQ output_dir=$OUTPUT_DIR)"

EXTRA=(--policy.optimizer_lr="$LR")
if [ "$NUM_STEPS" != "0" ]; then
  EXTRA+=(--policy.num_steps="$NUM_STEPS")
fi
if [ "$N_ACTION_STEPS" != "0" ]; then
  EXTRA+=(--policy.n_action_steps="$N_ACTION_STEPS")
fi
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
  "${PASS_THROUGH_ARGS[@]}"

echo
echo "Done. Checkpoints (evaluate several, pick the best in sim):"
ls "$OUTPUT_DIR/checkpoints" 2>/dev/null || true
echo "Example eval:"
if [ "$GRASP_FIX" = "1" ]; then
  echo "  python sim/eval_stack_smolvla.py --checkpoint $OUTPUT_DIR/checkpoints/last/pretrained_model --episodes 20 --seed 900000 --temporal-ensemble 5 --action-smoothing 0.6"
  echo "  (compare against --n-action-steps 10 without ensembling, same seed set)"
else
  echo "  python sim/eval_stack_smolvla.py --checkpoint $OUTPUT_DIR/checkpoints/last/pretrained_model --episodes 20 --seed 900000 --n-action-steps 10"
fi
