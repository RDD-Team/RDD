#!/usr/bin/env bash
# 12/5 테스트 최종 채점 (tmux test_eval). raw/·기존 work/ 파일·기존 run 폴더는 읽기만 함 (끝에 check_unchanged·check_protected 로 확인)
#   0) GPU 에 다른 작업이 없는지, 고정 신뢰도 0.21, 테스트 목록 해시, 모델 파일
#   1) 집 PC 제안 v1 재학습 run 확인 (experiment.json: done·50 epoch·batch 3·학습 목록 해시가 연구실 제안 v1 과 같음 등)
#      → 되면 검증 분할 전체 07 (proposal_v1_home_val, 요소별 평가와 같은 인자). 안 되면 건너뜀 (집 제안 v1 이 든 비교도 건너뜀)
#   2) 테스트 07 (--allow-test, 고정 신뢰도 0.21, --fit-conf 안 씀): B1, B2(B1 가중치 + 보정본), B3, 파일럿 v0, 제안 v1, 요소별 3, (집 제안 v1)
#   3) 13: A+B 테스트 B1 대비 판정 (+ V0F_20201230 뺀 표) / C 요소별 vs 제안 v1·집 제안 v1 (검증·테스트) / D 연구실 vs 집 제안 v1 (검증·테스트)
#   4) 기존 파일 그대로인지 (check_unchanged.py: raw·work 전체 크기·수정 시각·링크, check_protected.py: 목록·분할 해시)
# 다시 실행하면 이어서 함 (07 은 저장한 예측을 그대로 씀, 13 은 다시 만듦). 처음 실행 때만 새 결과 이름이 비어 있어야 함
# 사용: tmux new -s test_eval -c <프로젝트 폴더> 'bash train/test_eval_1205.sh'
# 로그: work/reports/test_eval_1205.log (끝 줄 TEST_EVAL_DONE / TEST_EVAL_FAILED)
# 가짜 데이터 시험: DEBRIS_WORK=<가짜 work> RAW=<가짜 raw> PROTECT_SNAP=<before.json> PROTECT_ARGS=--no-expect EXPECT_TEST_SHA1= B2_ROOT=<보정본> bash train/test_eval_1205.sh
set -u
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJ" || exit 1
W="$(realpath -m "${DEBRIS_WORK:-$PROJ/work}")"
RAW="$(realpath -m "${RAW:-$PROJ/raw}")"
export DEBRIS_WORK="$W"
unset PYTHONPATH
PY="$PROJ/.venv/bin/python"
TEST_LIST="${TEST_LIST:-$W/yolo/test.txt}"
B2_ROOT="${B2_ROOT:-$W/b2_test_zerodce}"
EXPECT_TEST_SHA1="${EXPECT_TEST_SHA1-8c2409ea9a2e}"
EXPECT_CONF=0.21
TEST_EXCLUDE="${TEST_EXCLUDE-V0F_20201230}"
VAL_EXCLUDE="${VAL_EXCLUDE-V1F_20201228}"
PROTECT_SNAP="${PROTECT_SNAP:-$W/meta/test_update_1204/before.json}"
PROTECT_ARGS="${PROTECT_ARGS:-}"
SNAP="$W/meta/test_eval_1205"
LOG="$W/reports/test_eval_1205.log"
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
FAILS=()
die() { say "[실패] $*"; say "TEST_EVAL_FAILED"; exit 1; }

R="$W/runs"
RUN_B1="$R/b1_yolo26s_img1280_e50"
RUN_LAB="$R/proposal_v1_yolo26s_img1280_e50"
RUN_HOME="$R/proposal_v1_home_yolo26s_img1280_e50"
ABLS=(no_color_matching no_gaussian_blur no_sensor_noise)
ABL_KO=(색맞춤없음 블러없음 노이즈없음)

say "테스트 최종 채점 시작 (작업 폴더 $W, 테스트 목록 $TEST_LIST)"

# 0) 사전 확인 ---------------------------------------------------------------------------------
gpu=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -c .)
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null), 연산 프로세스 ${gpu}개"
[ "$gpu" -eq 0 ] || die "GPU 에 다른 작업이 있습니다: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
[ -x "$PY" ] || die "venv 파이썬이 없습니다: $PY"
"$PY" -I - "$W/reports/eval_config.json" "$EXPECT_CONF" <<'EOF' || die "고정 신뢰도가 0.21 이 아닙니다"
import json, sys
c = float(json.load(open(sys.argv[1]))["conf"])
print(f"고정 신뢰도 {c} (eval_config.json)")
sys.exit(abs(c - float(sys.argv[2])) > 1e-9)
EOF
tsha=$("$PY" -I - "$PROJ/data" "$TEST_LIST" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
from common import read_list, sha1_of_list
print(sha1_of_list(sorted(os.path.basename(x) for x in read_list(sys.argv[2]))))
EOF
) || die "테스트 목록을 못 읽었습니다: $TEST_LIST"
say "테스트 목록 $(wc -l < "$TEST_LIST")장, 해시 $tsha"
[ -z "$EXPECT_TEST_SHA1" ] || [ "$tsha" = "$EXPECT_TEST_SHA1" ] || die "테스트 목록 해시 $tsha != $EXPECT_TEST_SHA1"
[ -d "$B2_ROOT" ] || die "B2 보정본 폴더가 없습니다: $B2_ROOT"
for r in "$RUN_B1" "$R/b3_yolo26s_img1280_e50" "$R/pilot_v0_yolo26s_img1280_e50" "$RUN_LAB" \
         "${ABLS[@]/#/$R/abl_}"; do
  r="${r%_yolo26s_img1280_e50}_yolo26s_img1280_e50"
  [ -f "$r/weights/best.pt" ] || die "가중치가 없습니다: $r/weights/best.pt"
done

# 새 결과 이름 (처음 실행 때는 하나도 없어야 함)
NEW_EVALS=(proposal_v1_home_val b1_test b2_test b3_test pilot_v0_test proposal_v1_test
           abl_no_color_matching_test abl_no_gaussian_blur_test abl_no_sensor_noise_test proposal_v1_home_test)
NEW_CMPS=(test_b1_all val_v1lab_abl3 test_v1lab_abl3 val_v1home_abl3 test_v1home_abl3 val_v1lab_v1home test_v1lab_v1home)
if [ ! -f "$SNAP/before_manifest.tsv.gz" ]; then
  for e in "${NEW_EVALS[@]}"; do [ -e "$W/reports/eval_$e" ] && die "이미 있습니다: $W/reports/eval_$e (기존 파일을 건드리지 않으려고 멈춤)"; done
  for c in "${NEW_CMPS[@]}"; do [ -e "$W/reports/compare3_$c" ] && die "이미 있습니다: $W/reports/compare3_$c"; done
  say "기존 파일 지문 저장 (raw·work 전체 크기·수정 시각·링크)"
  python3 data/check_unchanged.py --save "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "지문 저장 실패"
else
  say "[이어서] 지문이 이미 있음 ($SNAP/before_manifest.tsv.gz) - 저장한 예측은 그대로 쓰고 이어서 함"
fi

# 1) 집 PC 제안 v1 확인 -------------------------------------------------------------------------
HOME_OK=0
if [ -d "$RUN_HOME" ]; then
  "$PY" -I - "$RUN_HOME" "$RUN_LAB" <<'EOF' 2>&1 | tee -a "$LOG"
import csv, json, os, sys
h_dir, l_dir = sys.argv[1], sys.argv[2]
h = json.load(open(os.path.join(h_dir, "experiment.json")))
l = json.load(open(os.path.join(l_dir, "experiment.json")))
rows = list(csv.DictReader(open(os.path.join(h_dir, "results.csv"))))
last_epoch = int(float(rows[-1]["epoch"])) if rows else 0
tl, ll = h.get("train_list") or {}, l.get("train_list") or {}
vl, lv = h.get("val_list") or {}, l.get("val_list") or {}
checks = [
    ("status done", h.get("status") == "done", h.get("status")),
    ("epochs 50 (설정)", h.get("epochs") == 50, h.get("epochs")),
    ("epoch 50 까지 기록 (results.csv·epoch_times)", last_epoch == 50 and len(rows) == 50 and len(h.get("epoch_times") or []) == 50,
     f"results.csv 끝 epoch {last_epoch}, {len(rows)}줄, epoch_times {len(h.get('epoch_times') or [])}"),
    ("batch_used 3", h.get("batch_used") == 3, h.get("batch_used")),
    ("학습 목록 해시 = 연구실 제안 v1", tl.get("sha1") == ll.get("sha1") and tl.get("images") == ll.get("images"),
     f"{tl.get('sha1')} {tl.get('images')}장 vs {ll.get('sha1')} {ll.get('images')}장"),
    ("학습 중 검증 목록 같음", vl.get("sha1") == lv.get("sha1"), f"{vl.get('sha1')} vs {lv.get('sha1')}"),
    ("data yaml·사전학습·imgsz·seed·patience 같음",
     all(h.get(k) == l.get(k) for k in ("data_yaml_sha1", "model_sha1", "imgsz", "seed", "patience")),
     {k: (h.get(k), l.get(k)) for k in ("data_yaml_sha1", "model_sha1", "imgsz", "seed", "patience")}),
    ("best.pt 있음", os.path.isfile(os.path.join(h_dir, "weights", "best.pt")), ""),
]
for what, ok, val in checks:
    print(f"  [{'OK' if ok else '아님'}] {what}: {val}")
print(f"  집 PC: {(h.get('env') or {}).get('gpu')} / 연구실: {(l.get('env') or {}).get('gpu')}, 학습 {h.get('started')} ~ {h.get('finished')}")
sys.exit(0 if all(ok for _, ok, _ in checks) else 3)
EOF
  [ "${PIPESTATUS[0]}" -eq 0 ] && HOME_OK=1
  if [ "$HOME_OK" -eq 1 ]; then say "1) 집 PC 제안 v1: 학습 완료 확인 → 검증 평가·테스트 채점에 넣음"
  else say "1) [건너뜀] 집 PC 제안 v1: 확인 항목 중 맞지 않는 것이 있음 (위 '아님') → 집 제안 v1 평가·비교는 하지 않음"; fi
else
  say "1) [건너뜀] 집 PC 제안 v1 run 이 없음: $RUN_HOME"
fi

check_eval() {  # 이름, 분할 → eval_info 의 신뢰도·분할·allow_test 확인
  "$PY" -I - "$W/reports/eval_$1/eval_info.json" "$2" "$EXPECT_CONF" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("split") == sys.argv[2] and abs(float(d.get("conf")) - float(sys.argv[3])) < 1e-9
print(f"  [{'확인' if ok else '이상'}] {d.get('name')}: 분할 {d.get('split')} · {d.get('n_images'):,}장 · 정답 {d.get('n_gt'):,}개 · "
      f"신뢰도 {d.get('conf')} · 모델 sha1 {d.get('model_sha1')} · 이미지 폴더 {d.get('image_root')}")
sys.exit(0 if ok else 1)
EOF
}

run07() {  # 이름 분할 모델 [추가 인자...]
  local name="$1" split="$2" model="$3"; shift 3
  local gpu_now
  gpu_now=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  say "07 평가: $name (모델 ${model#$W/}, GPU 연산 프로세스 ${gpu_now}개)"
  if [ "$split" = test ]; then
    "$PY" train/07_eval.py --model "$model" --list "$TEST_LIST" --allow-test --name "$name" --imgsz 1280 --device 0 "$@" 2>&1 | tee -a "$LOG"
  else
    "$PY" train/07_eval.py --model "$model" --name "$name" --imgsz 1280 --device 0 "$@" 2>&1 | tee -a "$LOG"
  fi
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name"); say "[실패] 07 $name - 다음으로 넘어감"; return 1; fi
  check_eval "$name" "$split" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name 확인"); say "[실패] $name eval_info 확인"; return 1; fi
  for f in metrics.md summary_kakao.txt; do [ -f "$W/reports/eval_$name/$f" ] || { FAILS+=("07 $name $f 없음"); return 1; }; done
}

# 1) 집 제안 v1 검증 -----------------------------------------------------------------------------
[ "$HOME_OK" -eq 1 ] && run07 proposal_v1_home_val val "$RUN_HOME/weights/best.pt"

# 2) 테스트 07 ---------------------------------------------------------------------------------
run07 b1_test test "$RUN_B1/weights/best.pt"
run07 b2_test test "$RUN_B1/weights/best.pt" --image-root "$B2_ROOT"
run07 b3_test test "$R/b3_yolo26s_img1280_e50/weights/best.pt"
run07 pilot_v0_test test "$R/pilot_v0_yolo26s_img1280_e50/weights/best.pt"
run07 proposal_v1_test test "$RUN_LAB/weights/best.pt"
for a in "${ABLS[@]}"; do run07 "abl_${a}_test" test "$R/abl_${a}_yolo26s_img1280_e50/weights/best.pt"; done
[ "$HOME_OK" -eq 1 ] && run07 proposal_v1_home_test test "$RUN_HOME/weights/best.pt"
say "07 끝 (실패 ${#FAILS[@]}개)"

# 3) 13 비교 ----------------------------------------------------------------------------------
run13() {  # 결과이름 제외그룹 -- 13 인자...
  local name="$1" ex="$2"; shift 2
  say "13 비교: compare3_$name"
  "$PY" -I train/13_compare_runs.py --name "$name" --exclude-group "$ex" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("13 $name"); say "[실패] 13 $name - 다음으로 넘어감"; return 1; fi
}
abl_e() { local s="$1"; for a in "${ABLS[@]}"; do echo "abl_${a}_$s"; done; }

# A+B: 테스트, B1 대비 팀 목표 판정 (+ V0F_20201230 뺀 표). 집 제안 v1 은 참고로 맨 끝
E=(b1_test b2_test b3_test pilot_v0_test proposal_v1_test $(abl_e test)); L=(B1 B2 B3 파일럿v0 제안v1 "${ABL_KO[@]}")
[ "$HOME_OK" -eq 1 ] && { E+=(proposal_v1_home_test); L+=(집제안v1_참고); }
run13 test_b1_all "$TEST_EXCLUDE" --evals "${E[@]}" --labels "${L[@]}" --base b1_test --ref b1_test
# C: 요소별 vs 제안 v1 (연구실·집), 검증·테스트
for s in val test; do
  ex=$([ "$s" = test ] && echo "$TEST_EXCLUDE" || echo "$VAL_EXCLUDE")
  run13 "${s}_v1lab_abl3" "$ex" --evals "proposal_v1_$s" $(abl_e $s) --labels 제안v1 "${ABL_KO[@]}" --base "proposal_v1_$s" --ref "proposal_v1_$s"
  if [ "$HOME_OK" -eq 1 ]; then
    run13 "${s}_v1home_abl3" "$ex" --evals "proposal_v1_home_$s" $(abl_e $s) --labels 집제안v1 "${ABL_KO[@]}" \
      --base "proposal_v1_home_$s" --ref "proposal_v1_home_$s"
    # D: 흔들림 (연구실 vs 집, 같은 학습 목록·설정)
    run13 "${s}_v1lab_v1home" "$ex" --evals "proposal_v1_$s" "proposal_v1_home_$s" --labels 제안v1 집제안v1 --base "proposal_v1_$s"
  fi
done

# 4) 기존 파일 그대로인지 ------------------------------------------------------------------------
say "기존 파일 확인 (raw·work: 바뀐 것·없어진 것이 없고, 새 항목은 이번 결과 이름에만)"
ALLOW=("$LOG")
for e in "${NEW_EVALS[@]}"; do ALLOW+=("$W/reports/eval_$e" "$W/reports/eval_$e/*"); done
for c in "${NEW_CMPS[@]}"; do ALLOW+=("$W/reports/compare3_$c" "$W/reports/compare3_$c/*"); done
python3 data/check_unchanged.py --compare "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" \
  --allow-new "${ALLOW[@]}" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("기존 파일 확인")
python3 data/check_protected.py --compare "$PROTECT_SNAP" $PROTECT_ARGS 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("보호 목록 확인")

if [ "${#FAILS[@]}" -gt 0 ]; then
  say "실패한 단계: ${FAILS[*]}"
  say "TEST_EVAL_FAILED"
  exit 1
fi
say "TEST_EVAL_DONE (집 제안 v1: $([ "$HOME_OK" -eq 1 ] && echo 포함 || echo 건너뜀))"
