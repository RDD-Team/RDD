#!/usr/bin/env bash
# 제안 모델(B1 + 합성 v1) 학습 -> 끝나면 07 평가(고정 신뢰도 0.21) -> 09 비교 3번 -> 13 B1·B3·파일럿·제안 표까지 이어서 (tmux 안에서 실행)
#   pilot_v0_train_eval.sh 와 같은 순서·설정. 합성 폴더·tag·이름을 환경변수로 바꾸면 요소별 데이터 학습에도 그대로 씀
#   0) 사전 점검: 12 --check --tag $TAG --out $SYNTH_DIR (합성 재료·목록·Ultralytics 캐시·B1 캐시), 고정 신뢰도, 결과 폴더가 없는지,
#      GPU 를 쓰는 다른 프로세스, 비교할 평가(B1·B3·파일럿)가 있는지
#   1) 06 학습: B3·파일럿과 같은 설정 (yolo26s, imgsz 1280, 50 epoch, batch 3, seed 0, workers 8, patience 0, split=val)
#   2) 학습 기록 확인 (status=done, batch_used, epoch 수) + 12 --check (B1 캐시가 그대로인지)
#   3) 07 평가: 검증 분할 전체 -> work/reports/eval_$EVAL_NAME/
#   4) 09 비교: b1_val · b3_val · pilot_v0_val 각각 vs $EVAL_NAME
#   5) 13 비교: B1·B3·파일럿·제안 크기별 Recall·AP50, V1F_20201228 제외, 판정 ①②③ -> work/reports/compare3_$CMP_NAME/
# 학습 출력은 이 창에만 나옴 (B1·B3·파일럿과 같음). 단계 안내와 07·09·13 출력은 $LOG. 끝 줄 표식 PROPOSAL_DONE / PROPOSAL_FAILED
# 사용: tmux proposal_v1 세션의 창에서, 프로젝트 폴더에서  bash train/proposal_v1_train_eval.sh
# 요소별 예 (학습 순서는 사람이 정함):
#   SYNTH_DIR=work/synth_v1_abl/no_color_matching TAG=v1_no_color_matching EXP=abl_no_color_matching LABEL=색맞춤없음 \
#     bash train/proposal_v1_train_eval.sh
# 환경변수: DEBRIS_WORK SYNTH_DIR TAG EXP LABEL NAME EVAL_NAME CMP_NAME LOG EPOCHS BATCH IMGSZ WORKERS DEVICE
#          B1_EVAL B3_EVAL PILOT_EVAL EXCLUDE_GROUP EXPECT_CONF(빈 값이면 안 봄)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
W="${DEBRIS_WORK:-$PWD/work}"
TAG="${TAG:-v1}"
SYNTH_DIR="${SYNTH_DIR:-$W/synth_$TAG}"
case "$SYNTH_DIR" in /*) ;; *) SYNTH_DIR="$PWD/$SYNTH_DIR" ;; esac
EXP="${EXP:-proposal_$TAG}"
LABEL="${LABEL:-제안}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-3}"
IMGSZ="${IMGSZ:-1280}"
WORKERS="${WORKERS:-8}"
DEVICE="${DEVICE:-0}"
NAME="${NAME:-${EXP}_yolo26s_img${IMGSZ}_e${EPOCHS}}"
EVAL_NAME="${EVAL_NAME:-${EXP}_val}"
B1_EVAL="${B1_EVAL:-b1_val}"
B3_EVAL="${B3_EVAL:-b3_val}"
PILOT_EVAL="${PILOT_EVAL:-pilot_v0_val}"
EXCLUDE_GROUP="${EXCLUDE_GROUP-V1F_20201228}"
CMP_NAME="${CMP_NAME:-b1_b3_pilot_v0_${EXP}}"
EXPECT_CONF="${EXPECT_CONF-0.21}"
DATA="$SYNTH_DIR/data_synth_$TAG.yaml"
RUN="$W/runs/$NAME"
PY="$PWD/.venv/bin/python"
LOG="${LOG:-$W/reports/${EXP}_run.log}"
unset PYTHONPATH
export DEBRIS_WORK="$W"
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fail() { say "PROPOSAL_FAILED $*"; exit 1; }

say "$LABEL 학습·평가 시작 (작업 폴더 $W, 합성 $SYNTH_DIR tag $TAG, run $NAME, epochs $EPOCHS, batch $BATCH, imgsz $IMGSZ)"
[ -x "$PY" ] || fail "venv 파이썬이 없습니다: $PY"
[ -f "$DATA" ] || fail "$DATA 가 없습니다. 먼저 data/12_check_synth.py --tag $TAG --out $SYNTH_DIR 로 확인하고 재료를 만드세요"
[ -e "$RUN" ] && fail "이미 있습니다: $RUN (다른 이름으로 하려면 NAME=...)"
[ -e "$W/reports/eval_$EVAL_NAME" ] && fail "이미 있습니다: $W/reports/eval_$EVAL_NAME (다른 이름으로 하려면 EVAL_NAME=...)"
for e in "$B1_EVAL" "$B3_EVAL" "$PILOT_EVAL"; do
  [ -f "$W/reports/eval_$e/gt_det.npz" ] || fail "$W/reports/eval_$e/gt_det.npz 가 없어 비교할 수 없습니다"
done
conf=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['conf'])" "$W/reports/eval_config.json" 2>/dev/null) \
  || fail "$W/reports/eval_config.json 을 못 읽었습니다 (B1 으로 07 --fit-conf 를 먼저)"
if [ -n "$EXPECT_CONF" ]; then
  "$PY" -I -c "import sys; sys.exit(abs(float(sys.argv[1]) - float(sys.argv[2])) > 1e-9)" "$conf" "$EXPECT_CONF" \
    || fail "고정 신뢰도가 $conf 입니다 (기대 $EXPECT_CONF). eval_config.json 을 확인하세요"
fi
say "고정 신뢰도 $conf (eval_config.json)"
if command -v nvidia-smi >/dev/null 2>&1; then
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  [ "${others:-0}" -eq 0 ] || fail "GPU 를 쓰는 다른 프로세스가 ${others}개 있습니다 (nvidia-smi). 메모리가 모자라면 batch 가 줄어 B1·B3·파일럿과 달라져서 시작하지 않습니다"
fi
say "0) 사전 점검: 12 --check --tag $TAG --out $SYNTH_DIR"
"$PY" -I data/12_check_synth.py --check --tag "$TAG" --out "$SYNTH_DIR" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "12 --check 에서 걸려 학습하지 않습니다"

say "1) 학습: 06 --data $DATA --exp $EXP --epochs $EPOCHS --batch $BATCH --imgsz $IMGSZ --workers $WORKERS --device $DEVICE --seed 0 --name $NAME"
"$PY" train/06_train.py --data "$DATA" --exp "$EXP" --epochs "$EPOCHS" --batch "$BATCH" --imgsz "$IMGSZ" \
  --workers "$WORKERS" --device "$DEVICE" --seed 0 --name "$NAME"
rc=$?
st=$("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('status'), d.get('batch_used'), len(d.get('epoch_times', [])), d.get('hours'))" \
  "$RUN/experiment.json" 2>/dev/null || echo "none")
say "학습 끝: 종료 코드 $rc / 기록(status batch_used 끝난epoch 시간) = $st"
read -r s_status s_batch s_epochs s_hours <<< "$st"
{ [ "$rc" -eq 0 ] && [ "$s_status" = "done" ]; } || fail "학습이 제대로 끝나지 않아 평가하지 않습니다 ($RUN/experiment.json 확인)"
[ "${s_epochs:-0}" = "$EPOCHS" ] || say "[경고] 끝난 epoch ${s_epochs:-?} 가 $EPOCHS 와 다릅니다"
[ "${s_batch:-}" = "$BATCH" ] || say "[경고] 실제 batch ${s_batch:-?} 가 요청한 $BATCH 와 다릅니다 (B1·B3·파일럿과 조건이 다름)"
say "학습 뒤 확인: 12 --check (B1 캐시가 그대로인지)"
"$PY" -I data/12_check_synth.py --check --tag "$TAG" --out "$SYNTH_DIR" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || say "[경고] 학습 뒤 12 --check 에서 걸렸습니다 (위 로그 확인). 평가는 계속합니다"

say "2) 07 평가: 검증 분할 전체, 고정 신뢰도 $conf -> $W/reports/eval_$EVAL_NAME/"
"$PY" train/07_eval.py --model "$RUN/weights/best.pt" --name "$EVAL_NAME" --imgsz "$IMGSZ" --device "$DEVICE" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "07 평가가 실패했습니다"
for a in "$B1_EVAL" "$B3_EVAL" "$PILOT_EVAL"; do
  say "3) 09 비교: $a vs $EVAL_NAME"
  "$PY" train/09_compare.py --a "$a" --b "$EVAL_NAME" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail "09 비교($a)가 실패했습니다"
done
say "4) 13 비교: $B1_EVAL · $B3_EVAL · $PILOT_EVAL · $EVAL_NAME (제외 그룹 ${EXCLUDE_GROUP:-없음})"
"$PY" -I train/13_compare_runs.py --evals "$B1_EVAL" "$B3_EVAL" "$PILOT_EVAL" "$EVAL_NAME" --labels B1 B3 파일럿 "$LABEL" \
  --base "$B1_EVAL" --ref "$B3_EVAL" --exclude-group "$EXCLUDE_GROUP" --small-recall-gain 5.0 --small-ap50-gain 3.0 --max-drop 2.0 \
  --name "$CMP_NAME" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "13 비교가 실패했습니다"
say "PROPOSAL_DONE 모두 끝났습니다. 표: $W/reports/compare3_$CMP_NAME/ (compare3.md, summary_kakao.txt), 평가 $W/reports/eval_$EVAL_NAME/, 09 비교 $W/reports/compare_{${B1_EVAL},${B3_EVAL},${PILOT_EVAL}}_vs_${EVAL_NAME}/, 학습 $RUN/"
