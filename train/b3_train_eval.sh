#!/usr/bin/env bash
# B3 학습 -> 끝나면 07 평가(고정 신뢰도 0.21) -> 09 B1 비교까지 이어서 (tmux 안에서 실행)
#   0) 사전 점검: 11 --check (원본·목록·Ultralytics 캐시), 고정 신뢰도, 결과 폴더가 없는지, GPU 를 쓰는 다른 프로세스
#   1) 06 학습: B1 과 같은 설정 (yolo26s, imgsz 1280, 50 epoch, batch 3, seed 0, workers 8, patience 0, split=val)
#   2) 학습 기록 확인 (status=done, batch_used) + 11 --check (B1 캐시가 그대로인지)
#   3) 07 평가: 검증 분할 전체, work/reports/eval_config.json 의 신뢰도 -> work/reports/eval_b3_val/
#   4) 09 비교: b1_val vs b3_val -> work/reports/compare_b1_val_vs_b3_val/
# 학습 출력은 이 창에만 나옴 (B1 과 같음). 단계 안내와 07·09 출력은 work/reports/b3_run.log. 끝 줄 표식 B3_DONE / B3_FAILED
# 사용: tmux b3 세션의 창에서, 프로젝트 폴더에서  bash train/b3_train_eval.sh
# 시험용 환경변수: DEBRIS_WORK EPOCHS BATCH IMGSZ WORKERS DEVICE NAME EVAL_NAME B1_EVAL EXPECT_CONF(빈 값이면 안 봄)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
W="${DEBRIS_WORK:-$PWD/work}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-3}"
IMGSZ="${IMGSZ:-1280}"
WORKERS="${WORKERS:-8}"
DEVICE="${DEVICE:-0}"
NAME="${NAME:-b3_yolo26s_img${IMGSZ}_e${EPOCHS}}"
EVAL_NAME="${EVAL_NAME:-b3_val}"
B1_EVAL="${B1_EVAL:-b1_val}"
EXPECT_CONF="${EXPECT_CONF-0.21}"
DATA="$W/b3/data_b3.yaml"
RUN="$W/runs/$NAME"
PY="$PWD/.venv/bin/python"
LOG="$W/reports/b3_run.log"
unset PYTHONPATH
export DEBRIS_WORK="$W"
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fail() { say "B3_FAILED $*"; exit 1; }

say "B3 학습·평가 시작 (작업 폴더 $W, run $NAME, epochs $EPOCHS, batch $BATCH, imgsz $IMGSZ)"
[ -x "$PY" ] || fail "venv 파이썬이 없습니다: $PY"
[ -f "$DATA" ] || fail "$DATA 가 없습니다. 먼저 data/11_make_b3.py 로 만드세요"
[ -e "$RUN" ] && fail "이미 있습니다: $RUN (다른 이름으로 하려면 NAME=...)"
[ -e "$W/reports/eval_$EVAL_NAME" ] && fail "이미 있습니다: $W/reports/eval_$EVAL_NAME (다른 이름으로 하려면 EVAL_NAME=...)"
conf=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['conf'])" "$W/reports/eval_config.json" 2>/dev/null) \
  || fail "$W/reports/eval_config.json 을 못 읽었습니다 (B1 으로 07 --fit-conf 를 먼저)"
if [ -n "$EXPECT_CONF" ]; then
  "$PY" -I -c "import sys; sys.exit(abs(float(sys.argv[1]) - float(sys.argv[2])) > 1e-9)" "$conf" "$EXPECT_CONF" \
    || fail "고정 신뢰도가 $conf 입니다 (기대 $EXPECT_CONF). eval_config.json 을 확인하세요"
fi
say "고정 신뢰도 $conf (eval_config.json)"
if command -v nvidia-smi >/dev/null 2>&1; then
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  [ "${others:-0}" -eq 0 ] || fail "GPU 를 쓰는 다른 프로세스가 ${others}개 있습니다 (nvidia-smi). 메모리가 모자라면 batch 가 줄어 B1 과 달라져서 시작하지 않습니다"
fi
say "0) 사전 점검: 11 --check"
"$PY" data/11_make_b3.py --check 2>&1 | tee -a "$LOG" || fail "11 --check 에서 걸려 학습하지 않습니다"

say "1) 학습: 06 --data $DATA --exp b3 --epochs $EPOCHS --batch $BATCH --imgsz $IMGSZ --workers $WORKERS --device $DEVICE --seed 0 --name $NAME"
"$PY" train/06_train.py --data "$DATA" --exp b3 --epochs "$EPOCHS" --batch "$BATCH" --imgsz "$IMGSZ" \
  --workers "$WORKERS" --device "$DEVICE" --seed 0 --name "$NAME"
rc=$?
st=$("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('status'), d.get('batch_used'), len(d.get('epoch_times', [])), d.get('hours'))" \
  "$RUN/experiment.json" 2>/dev/null || echo "none")
say "학습 끝: 종료 코드 $rc / 기록(status batch_used 끝난epoch 시간) = $st"
read -r s_status s_batch s_epochs s_hours <<< "$st"
{ [ "$rc" -eq 0 ] && [ "$s_status" = "done" ]; } || fail "학습이 제대로 끝나지 않아 평가하지 않습니다 ($RUN/experiment.json 확인)"
[ "${s_epochs:-0}" = "$EPOCHS" ] || say "[경고] 끝난 epoch ${s_epochs:-?} 가 $EPOCHS 와 다릅니다"
[ "${s_batch:-}" = "$BATCH" ] || say "[경고] 실제 batch ${s_batch:-?} 가 요청한 $BATCH 와 다릅니다 (B1 과 조건이 다름)"
say "학습 뒤 확인: 11 --check (B1 캐시가 그대로인지)"
"$PY" data/11_make_b3.py --check 2>&1 | tee -a "$LOG" || say "[경고] 학습 뒤 11 --check 에서 걸렸습니다 (위 로그 확인). 평가는 계속합니다"

say "2) 07 평가: 검증 분할 전체, 고정 신뢰도 $conf -> $W/reports/eval_$EVAL_NAME/"
"$PY" train/07_eval.py --model "$RUN/weights/best.pt" --name "$EVAL_NAME" --imgsz "$IMGSZ" --device "$DEVICE" 2>&1 | tee -a "$LOG" \
  || fail "07 평가가 실패했습니다"
if [ -f "$W/reports/eval_$B1_EVAL/gt_det.npz" ]; then
  say "3) 09 비교: $B1_EVAL vs $EVAL_NAME"
  "$PY" train/09_compare.py --a "$B1_EVAL" --b "$EVAL_NAME" 2>&1 | tee -a "$LOG" || fail "09 비교가 실패했습니다"
  cmp="$W/reports/compare_${B1_EVAL}_vs_${EVAL_NAME}/"
else
  say "[알림] $W/reports/eval_$B1_EVAL/gt_det.npz 가 없어 09 비교는 건너뜁니다"
  cmp="(비교 없음)"
fi
say "B3_DONE 모두 끝났습니다. 결과: $W/reports/eval_$EVAL_NAME/ (metrics.md, summary_kakao.txt), $cmp, 학습 $RUN/"
