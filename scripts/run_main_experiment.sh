#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PYTHON=${PYTHON:-python}
CONFIG=${1:-configs/main.yaml}
START=${2:-audit}
RESUME=${3:-}
case "$START" in audit|preprocess|labels|semantic|distillation|baseline|calibration|generator|ddpg|evaluate) ;; *) echo "Invalid starting stage: $START" >&2; exit 2;; esac
if [[ -n "$RESUME" && "$RESUME" != "--resume" ]]; then exit 2; fi
mkdir -p logs
exec > >(tee -a "logs/main-$(date -u +%Y%m%dT%H%M%SZ)-$$.log") 2>&1
"$PYTHON" scripts/check_environment.py --require-formal --config "$CONFIG"
active=0
for stage in audit preprocess labels semantic distillation baseline calibration generator ddpg evaluate; do
  if [[ "$stage" == "$START" ]]; then active=1; fi
  if [[ "$active" == 0 ]]; then continue; fi
  case "$stage" in
    audit) cmd=(scripts/inspect_dataset.py) ;;
    preprocess) cmd=(scripts/preprocess_dipimu.py) ;;
    labels) cmd=(scripts/build_semantic_dataset.py) ;;
    semantic|distillation|ddpg) cmd=("train_$stage.py") ;;
    baseline) cmd=(train_generator.py --baseline) ;;
    calibration) cmd=(scripts/fit_virtual_mounts.py --for-experiment) ;;
    generator) cmd=(train_generator.py) ;;
    evaluate) cmd=(evaluate.py --models ddpg --pose transpose --plots) ;;
  esac
  if [[ "$stage" == "$START" && -n "$RESUME" ]]; then cmd+=("$RESUME"); fi
  "$PYTHON" "${cmd[@]}" --config "$CONFIG"
done
