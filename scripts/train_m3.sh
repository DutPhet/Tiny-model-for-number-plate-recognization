#!/usr/bin/env bash
# Fine-tune latin_PP-OCRv5_mobile_rec using the external PaddleOCR 3.x repo.
set -euo pipefail

CALLER_DIR="$PWD"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="configs/training/m3_rec.yml"
PRETRAINED="weights/latin_PP-OCRv5_mobile_rec_pretrained.pdparams"
BATCH=256
EPOCHS=100
DEVICE=gpu
WORKERS=8
DRY_RUN=false
EXTRA_OVERRIDES=()

usage() {
  cat <<'EOF'
Usage: scripts/train_m3.sh [--cfg PATH] [--pretrained PATH] [--batch N]
       [--epochs N] [--device gpu|cpu] [--workers N] [--dry-run]
       [-- PaddleOCR Global/Train/Eval overrides...]

Set PADDLEOCR_DIR to a PaddleOCR 3.x checkout containing tools/train.py.
EOF
}

while (($#)); do
  case "$1" in
    --cfg) CFG="${2:?missing value for --cfg}"; shift 2 ;;
    --pretrained) PRETRAINED="${2:?missing value for --pretrained}"; shift 2 ;;
    --batch) BATCH="${2:?missing value for --batch}"; shift 2 ;;
    --epochs) EPOCHS="${2:?missing value for --epochs}"; shift 2 ;;
    --device) DEVICE="${2:?missing value for --device}"; shift 2 ;;
    --workers) WORKERS="${2:?missing value for --workers}"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_OVERRIDES=("$@"); break ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${PADDLEOCR_DIR:-}" ]]; then
  echo "PADDLEOCR_DIR must point to a PaddleOCR 3.x checkout." >&2
  exit 2
fi
if [[ "$PADDLEOCR_DIR" != /* ]]; then
  PADDLEOCR_DIR="$(cd "$CALLER_DIR" && cd "$PADDLEOCR_DIR" && pwd)"
else
  PADDLEOCR_DIR="$(cd "$PADDLEOCR_DIR" && pwd)"
fi
if [[ ! -f "$PADDLEOCR_DIR/tools/train.py" ]]; then
  echo "PaddleOCR training entry point not found: $PADDLEOCR_DIR/tools/train.py" >&2
  exit 2
fi

if [[ "$CFG" != /* ]]; then CFG="$ROOT/$CFG"; fi
if [[ "$PRETRAINED" != /* ]]; then PRETRAINED="$ROOT/$PRETRAINED"; fi
DICT="$ROOT/configs/training/plate_dict.txt"
TRAIN_LABELS="$ROOT/data/processed/module3_ocr/train_ctc_48x224.txt"
VAL_LABELS="$ROOT/data/processed/module3_ocr/val_ctc_48x224.txt"
for required in "$CFG" "$DICT" "$PRETRAINED" "$TRAIN_LABELS" "$VAL_LABELS"; do
  if [[ ! -f "$required" ]]; then
    echo "Required training file is missing: $required" >&2
    exit 2
  fi
done
if ! [[ "$BATCH" =~ ^[1-9][0-9]*$ && "$EPOCHS" =~ ^[1-9][0-9]*$ && "$WORKERS" =~ ^[0-9]+$ ]]; then
  echo "--batch and --epochs must be positive integers; --workers must be non-negative." >&2
  exit 2
fi
if [[ "$DEVICE" != gpu && "$DEVICE" != cpu ]]; then
  echo "--device must be gpu or cpu." >&2
  exit 2
fi

cd "$ROOT"
RUN_BASE="$ROOT/runs/train/m3_rec"
RUN_DIR="$RUN_BASE"
suffix=2
while [[ -e "$RUN_DIR" ]]; do
  RUN_DIR="${RUN_BASE}${suffix}"
  ((suffix += 1))
done
USE_GPU=true
[[ "$DEVICE" == cpu ]] && USE_GPU=false

OVERRIDES=(
  "Global.pretrained_model=$PRETRAINED"
  "Global.epoch_num=$EPOCHS"
  "Global.use_gpu=$USE_GPU"
  "Global.save_model_dir=$RUN_DIR"
  "Global.save_res_path=$RUN_DIR/predicts.txt"
  "Train.loader.batch_size_per_card=$BATCH"
  "Train.loader.num_workers=$WORKERS"
  "Eval.loader.batch_size_per_card=$BATCH"
  "Eval.loader.num_workers=$WORKERS"
  "${EXTRA_OVERRIDES[@]}"
)
COMMAND=("${PYTHON_BIN:-python}" "$PADDLEOCR_DIR/tools/train.py" -c "$CFG" -o "${OVERRIDES[@]}")
echo "pretrained_model=$PRETRAINED"
echo "run_output=$RUN_DIR"
echo "PaddleOCR command:"
printf ' %q' "${COMMAND[@]}"
printf '\n'

if [[ "$DRY_RUN" == true ]]; then
  echo "Dry run: paths and PaddleOCR entry point are valid; training was not started."
  exit 0
fi

mkdir -p "$RUN_DIR"
cp "$CFG" "$RUN_DIR/training_config.yml"
"${COMMAND[@]}"
