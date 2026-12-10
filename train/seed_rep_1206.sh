#!/usr/bin/env bash
# 12/6 연구실 seed 반복 학습 (tmux seed_rep): B1 seed 1 → 제안 v1 seed 1 → 07(검증·테스트) → 13 · 20 → 기존 파일 확인
# raw/·기존 work/ 파일·기존 run 폴더는 읽기만 함 (끝에 check_unchanged·check_protected 로 확인). 새 run·결과 폴더에만 씀
#   0) GPU 에 다른 작업이 없는지, 고정 신뢰도 0.21, 테스트 목록 해시 8c2409ea9a2e, seed 0 run·평가·12/5 표가 있는지,
#      라벨 캐시가 지금 목록과 같은지(같으면 Ultralytics 가 읽기만 함), 12 --check(합성 v1) → 지문 저장
#   1) B1 seed 1 학습: seed 0 run(b1_yolo26s_img1280_e50) 의 experiment.json 에서 06 인자를 그대로 가져오고 seed·이름만 바꿈.
#      check_seed_run.py start 가 학습 시작 몇 분 안에 args.yaml(seed·name·save_dir 만 달라야 함)·batch·목록·환경을 대조하고,
#      다르면 학습을 멈추고 모두 끝냄. 끝나면 final 로 다시 확인
#   2) 제안 v1 seed 1 학습: 같은 방식 (B1 학습이 도중에 실패해도 함. 시작 설정 대조에서 걸리면 하지 않음). 앞뒤로 12 --check
#   3) 07 (12/5 와 같은 인자, 고정 신뢰도 0.21, --fit-conf 안 씀): 검증 분할 전체 *_val, 테스트 *_test (--allow-test)
#   4) 13: seed 0·1 네 평가 (기준 B1 s0, ref B1 s1 → 제안 s1−B1 s1 도 나옴) / 20: seed 별·평균·같은 seed 차이·seed 간 차이,
#      13 결과와 12/5 표(seed 0 제안−B1)와 같은 값인지 대조. 검증은 V1F_20201228, 테스트는 V0F_20201230 뺀 표도
#   5) 기존 파일 그대로인지 (check_unchanged: raw·work 전체, check_protected: 이번 시작 때 지문, run 폴더 매니페스트만 바뀌어도 됨)
# 다시 실행하면 이어서 함 (끝난 run 은 다시 학습하지 않음, 07 은 저장한 예측을 씀, 13·20 은 다시 만듦).
#   run 폴더가 있는데 끝나지 않았으면 멈춤 (사람이 확인)
# 사용: tmux new -d -s seed_rep -c <프로젝트 폴더> 'bash train/seed_rep_1206.sh'
#       DRYRUN=1 bash train/seed_rep_1206.sh  → 0) 확인만 하고 06·07·13·20 명령은 보여 주기만 (아무것도 쓰지 않음)
# 로그: work/reports/seed_rep_1206.log (끝 줄 SEED_REP_DONE / SEED_REP_FAILED). 학습 출력은 tmux 창에만 (B1·제안 seed 0 과 같음)
# 가짜 데이터 시험: data/tests/run_fake_seed.sh (환경변수 RUN0_B1 RUN0_P NAME_B1 NAME_P EXPECT_* CROSS_* PROTECT_ARGS 등으로 바꿈)
set -u
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJ" || exit 1
W="$(realpath -m "${DEBRIS_WORK:-$PROJ/work}")"
RAW="$(realpath -m "${RAW:-$PROJ/raw}")"
export DEBRIS_WORK="$W"
unset PYTHONPATH
PY="$PROJ/.venv/bin/python"
DRYRUN="${DRYRUN:-0}"
SEED="${SEED:-1}"
TEST_LIST="${TEST_LIST:-$W/yolo/test.txt}"
EXPECT_TEST_SHA1="${EXPECT_TEST_SHA1-8c2409ea9a2e}"
EXPECT_CONF="${EXPECT_CONF-0.21}"
EXPECT_EPOCHS="${EXPECT_EPOCHS-50}"
EXPECT_BATCH="${EXPECT_BATCH-3}"
TEST_EXCLUDE="${TEST_EXCLUDE-V0F_20201230}"
VAL_EXCLUDE="${VAL_EXCLUDE-V1F_20201228}"
CROSS_VAL="${CROSS_VAL-b1_b3_pilot_v0_proposal_v1}"  # 이전 검증 표 (seed 0 제안−B1 이 같아야 함)
CROSS_TEST="${CROSS_TEST-test_b1_all}"              # 12/5 테스트 표
PROTECT_ARGS="${PROTECT_ARGS:-}"
SYNTH_DIR="${SYNTH_DIR:-$W/synth_v1}"
SYNTH_TAG="${SYNTH_TAG:-v1}"
TAGN="${TAGN:-lab}"
R="$W/runs"
RUN0_B1="$R/${RUN0_B1:-b1_yolo26s_img1280_e50}"
RUN0_P="$R/${RUN0_P:-proposal_v1_yolo26s_img1280_e50}"
NAME_B1="${NAME_B1:-b1_s${SEED}_yolo26s_img1280_e50}"
NAME_P="${NAME_P:-proposal_v1_s${SEED}_yolo26s_img1280_e50}"
E0_B1=b1; E0_P=proposal_v1                       # seed 0 평가 이름 앞부분 (eval_b1_val …)
E1_B1="b1_s${SEED}"; E1_P="proposal_v1_s${SEED}" # 새 평가 이름 앞부분
SNAP="$W/meta/seed_rep_1206"
LOG="$W/reports/seed_rep_1206.log"
[ "$DRYRUN" = 1 ] && LOG=/dev/null
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
FAILS=()
die() { say "[실패] $*"; say "SEED_REP_FAILED"; exit 1; }
gpu_n() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .; }

NEW_RUNS=("$NAME_B1" "$NAME_P")
NEW_EVALS=("${E1_B1}_val" "${E1_B1}_test" "${E1_P}_val" "${E1_P}_test")
NEW_CMPS=("val_${TAGN}_seed0${SEED}" "test_${TAGN}_seed0${SEED}")
NEW_SEEDS=("val_${TAGN}" "test_${TAGN}")

say "seed 반복 학습·평가 시작 (작업 폴더 $W, seed $SEED, run $NAME_B1 → $NAME_P$([ "$DRYRUN" = 1 ] && echo ', DRYRUN'))"

# 0) 사전 확인 ---------------------------------------------------------------------------------
say "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null), 연산 프로세스 $(gpu_n)개"
[ "$(gpu_n)" -eq 0 ] || die "GPU 에 다른 작업이 있습니다: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
[ -x "$PY" ] || die "venv 파이썬이 없습니다: $PY"
"$PY" -I -c "import platform, torch, ultralytics; print(f'환경: python {platform.python_version()} · ultralytics {ultralytics.__version__} · torch {torch.__version__} · cuda {torch.version.cuda} · cudnn {torch.backends.cudnn.version()} · {platform.node()}')" 2>&1 | tee -a "$LOG"
say "NVIDIA 드라이버 $(cat /proc/driver/nvidia/version 2>/dev/null | head -1 | grep -o '[0-9]\+\.[0-9]\+\.[0-9]\+' | head -1) (seed 0 run 들은 595.99.02 로 학습, 12/4 자동 업데이트), 커널 $(uname -r)"
if [ -n "$EXPECT_CONF" ]; then
  "$PY" -I - "$W/reports/eval_config.json" "$EXPECT_CONF" <<'EOF' 2>&1 | tee -a "$LOG"
import json, sys
c = float(json.load(open(sys.argv[1]))["conf"])
print(f"고정 신뢰도 {c} (eval_config.json)")
sys.exit(abs(c - float(sys.argv[2])) > 1e-9)
EOF
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "고정 신뢰도가 $EXPECT_CONF 이 아닙니다"
fi
tsha=$("$PY" -I - "$PROJ/data" "$TEST_LIST" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
from common import read_list, sha1_of_list
print(sha1_of_list(sorted(os.path.basename(x) for x in read_list(sys.argv[2]))))
EOF
) || die "테스트 목록을 못 읽었습니다: $TEST_LIST"
say "테스트 목록 $(wc -l < "$TEST_LIST")장, 해시 $tsha"
[ -z "$EXPECT_TEST_SHA1" ] || [ "$tsha" = "$EXPECT_TEST_SHA1" ] || die "테스트 목록 해시 $tsha != $EXPECT_TEST_SHA1"
for r in "$RUN0_B1" "$RUN0_P"; do
  [ -f "$r/weights/best.pt" ] && [ -f "$r/args.yaml" ] && [ -f "$r/experiment.json" ] || die "seed 0 run 이 없거나 덜 됐습니다: $r"
done
for e in "${E0_B1}_val" "${E0_B1}_test" "${E0_P}_val" "${E0_P}_test"; do
  [ -f "$W/reports/eval_$e/gt_det.npz" ] && [ -f "$W/reports/eval_$e/eval_info.json" ] || die "seed 0 평가가 없습니다: eval_$e"
done
for c in "$CROSS_VAL" "$CROSS_TEST"; do
  [ -z "$c" ] && continue
  [ -f "$W/reports/compare3_$c/compare3.csv" ] || die "대조할 이전 표가 없습니다: compare3_$c"
done
IMGSZ=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['imgsz'])" "$RUN0_B1/experiment.json") || die "seed 0 imgsz 를 못 읽음"
say "seed 0 run·평가·이전 표 있음 (07 imgsz $IMGSZ)"

FIRST=0
if [ "$DRYRUN" != 1 ] && [ ! -f "$SNAP/before_manifest.tsv.gz" ]; then
  FIRST=1
  for n in "${NEW_RUNS[@]}"; do [ -e "$R/$n" ] && die "이미 있습니다: $R/$n (기존 파일을 건드리지 않으려고 멈춤)"; done
  for e in "${NEW_EVALS[@]}"; do [ -e "$W/reports/eval_$e" ] && die "이미 있습니다: $W/reports/eval_$e"; done
  for c in "${NEW_CMPS[@]}"; do [ -e "$W/reports/compare3_$c" ] && die "이미 있습니다: $W/reports/compare3_$c"; done
  for c in "${NEW_SEEDS[@]}"; do [ -e "$W/reports/seeds_$c" ] && die "이미 있습니다: $W/reports/seeds_$c"; done
elif [ "$DRYRUN" = 1 ]; then
  for x in "${NEW_RUNS[@]/#/$R/}" "${NEW_EVALS[@]/#/$W/reports/eval_}" "${NEW_CMPS[@]/#/$W/reports/compare3_}" "${NEW_SEEDS[@]/#/$W/reports/seeds_}"; do
    [ -e "$x" ] && say "[DRYRUN] 이미 있음: $x"
  done
fi

say "라벨 캐시 확인 (지금 목록과 해시가 같으면 Ultralytics 가 읽기만 함)"
for r in "$RUN0_B1" "$RUN0_P"; do
  "$PY" -I train/check_seed_run.py --stage caches --ref "$r" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "라벨 캐시가 지금 목록과 다릅니다 (학습하면 기존 캐시 파일이 다시 쓰임): ${r#$W/}"
done
say "12 --check --tag $SYNTH_TAG --out $SYNTH_DIR (합성 재료·목록·캐시)"
"$PY" -I data/12_check_synth.py --check --tag "$SYNTH_TAG" --out "$SYNTH_DIR" 2>&1 | tail -3 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "12 --check 에서 걸렸습니다 (전체 출력: .venv/bin/python -I data/12_check_synth.py --check --tag $SYNTH_TAG --out $SYNTH_DIR)"

if [ "$DRYRUN" != 1 ]; then
  if [ "$FIRST" -eq 1 ]; then
    say "기존 파일 지문 저장 (raw·work 전체 크기·수정 시각·링크) + 보호 목록 지문"
    python3 data/check_unchanged.py --save "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "지문 저장 실패"
    python3 data/check_protected.py --save "$SNAP/protected_before.json" $PROTECT_ARGS 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "보호 목록 지문 저장 실패"
  else
    say "[이어서] 지문이 이미 있음 ($SNAP/before_manifest.tsv.gz) - 끝난 run 은 건너뛰고 이어서 함"
  fi
fi

wait_gpu() {  # 다른 연산 프로세스가 없어질 때까지 최대 10분
  local i
  for i in $(seq 1 60); do
    [ "$(gpu_n)" -eq 0 ] && return 0
    [ "$i" -eq 1 ] && say "GPU 에 다른 작업이 있어 기다림: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
    sleep 10
  done
  return 1
}

final_check() {  # 새run 기존run
  "$PY" -I train/check_seed_run.py --stage final --run "$R/$1" --ref "$2" --seed "$SEED" \
    --expect-epochs "$EXPECT_EPOCHS" --expect-batch "$EXPECT_BATCH" --out "$SNAP/final_$1.json" 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}

# 학습 하나: 반환 0 = best.pt 가 있어 평가해도 됨, 1 = 평가하지 않음. 시작 설정이 다르면 die (다음 학습도 같을 것이라)
train_one() {  # 표시이름 기존run 새이름
  local label="$1" run0="$2" name="$3" run="$R/$3" out cmd wpid rc st
  if [ -e "$run" ]; then
    st=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$run/experiment.json" 2>/dev/null || echo none)
    if [ "$st" = done ]; then
      say "[이어서] $label: 이미 끝난 run → 학습하지 않고 확인만"
      final_check "$name" "$run0" || FAILS+=("$label 끝 확인")
      return 0
    fi
    die "$label: run 폴더가 있는데 끝나지 않았습니다 (status $st): $run — 사람이 확인해 주세요 (지우거나 이름을 바꾸지 않음)"
  fi
  out=$("$PY" -I train/check_seed_run.py --stage cmd --ref "$run0" --name "$name" --seed "$SEED" 2>>"$LOG") \
    || die "$label: seed 0 run 에서 06 인자를 만들지 못했습니다 ($run0, 로그 확인)"
  mapfile -t cmd <<< "$out"
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] 학습 $label: $PY ${cmd[*]}"; return 0; fi
  wait_gpu || { FAILS+=("$label GPU 대기"); say "[실패] $label: 10분을 기다려도 GPU 가 비지 않아 학습하지 않음"; return 1; }
  say "학습 $label: $PY ${cmd[*]}"
  rm -f "$SNAP/start_$name.json"
  "$PY" -I train/check_seed_run.py --stage start --run "$run" --ref "$run0" --seed "$SEED" --wait 1800 --kill \
    --out "$SNAP/start_$name.json" 2>&1 | tee -a "$LOG" &
  wpid=$!
  "$PY" "${cmd[@]}"
  rc=$?
  wait "$wpid" 2>/dev/null
  st=$("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('ok'))" "$SNAP/start_$name.json" 2>/dev/null || echo none)
  if [ "$st" = False ]; then
    die "$label: 학습 시작 때 설정이 seed 0 run 과 달라 학습을 멈췄습니다 (위 '다름' 줄, $SNAP/start_$name.json). 남은 학습도 하지 않음"
  fi
  [ "$st" = True ] || say "[경고] $label: 시작 확인 결과가 없음 ($st) - 끝 확인으로 대신함"
  st=$("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('status'), d.get('batch_used'), len(d.get('epoch_times', [])), d.get('hours'))" \
    "$run/experiment.json" 2>/dev/null || echo none)
  say "학습 끝 $label: 종료 코드 $rc / 기록(status batch_used 끝난epoch 시간) = $st"
  if ! final_check "$name" "$run0"; then FAILS+=("$label 끝 확인"); fi
  if [ "$rc" -ne 0 ] || [ "${st%% *}" != done ] || [ ! -f "$run/weights/best.pt" ]; then
    FAILS+=("$label 학습"); say "[실패] $label 학습이 제대로 끝나지 않아 평가하지 않음 ($run/experiment.json 확인)"; return 1
  fi
  return 0
}

# 1) B1 seed 1 ---------------------------------------------------------------------------------
B1_OK=0; P_OK=0
train_one "B1 seed $SEED" "$RUN0_B1" "$NAME_B1" && B1_OK=1

# 2) 제안 v1 seed 1 ---------------------------------------------------------------------------
say "제안 학습 전 확인: 12 --check (합성 재료·캐시)"
if [ "$DRYRUN" = 1 ] || { "$PY" -I data/12_check_synth.py --check --tag "$SYNTH_TAG" --out "$SYNTH_DIR" 2>&1 | tail -3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" -eq 0 ]; }; then
  train_one "제안 v1 seed $SEED" "$RUN0_P" "$NAME_P" && P_OK=1
  if [ "$DRYRUN" != 1 ]; then
    say "제안 학습 뒤 확인: 12 --check (B1 캐시가 그대로인지)"
    "$PY" -I data/12_check_synth.py --check --tag "$SYNTH_TAG" --out "$SYNTH_DIR" 2>&1 | tail -3 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("제안 학습 뒤 12 --check")
  fi
else
  FAILS+=("제안 학습 전 12 --check"); say "[실패] 12 --check 에서 걸려 제안 학습을 하지 않음"
fi

# 3) 07 ----------------------------------------------------------------------------------------
check_eval() {  # 이름, 분할 → eval_info 의 신뢰도·분할 확인
  "$PY" -I - "$W/reports/eval_$1/eval_info.json" "$2" "${EXPECT_CONF:-any}" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("split") == sys.argv[2] and (sys.argv[3] == "any" or abs(float(d.get("conf")) - float(sys.argv[3])) < 1e-9)
print(f"  [{'확인' if ok else '이상'}] {d.get('name')}: 분할 {d.get('split')} · {d.get('n_images'):,}장 · 정답 {d.get('n_gt'):,}개 · "
      f"신뢰도 {d.get('conf')} · 모델 sha1 {d.get('model_sha1')} · 이미지 폴더 {d.get('image_root')}")
vm = d.get("val_monitor_check") or {}
if vm:
    print(f"    대조: 검증기 자체 mAP50 {vm.get('validator_all_mAP50')} vs 우리 채점 {vm.get('ours_all_ap50')}"
          + (f" / val_monitor 부분 {vm.get('ap50')} vs 학습 기록 {vm.get('train_record_mAP50')}" if 'ap50' in vm else ""))
sys.exit(0 if ok else 1)
EOF
}

run07() {  # 이름 분할 모델
  local name="$1" split="$2" model="$3"
  local args=(--model "$model" --name "$name" --imgsz "$IMGSZ" --device 0)
  [ "$split" = test ] && args=(--model "$model" --list "$TEST_LIST" --allow-test --name "$name" --imgsz "$IMGSZ" --device 0)
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY train/07_eval.py ${args[*]}"; return 0; fi
  wait_gpu || { FAILS+=("07 $name GPU 대기"); say "[실패] 07 $name: GPU 가 비지 않음"; return 1; }
  say "07 평가: $name (모델 ${model#$W/})"
  "$PY" train/07_eval.py "${args[@]}" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name"); say "[실패] 07 $name - 다음으로 넘어감"; return 1; fi
  check_eval "$name" "$split" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name 확인"); say "[실패] $name eval_info 확인"; return 1; fi
  for f in metrics.md summary_kakao.txt gt_det.npz; do [ -f "$W/reports/eval_$name/$f" ] || { FAILS+=("07 $name $f 없음"); return 1; }; done
}

for s in val test; do
  [ "$B1_OK" -eq 1 ] || [ "$DRYRUN" = 1 ] && run07 "${E1_B1}_$s" "$s" "$R/$NAME_B1/weights/best.pt"
  [ "$P_OK" -eq 1 ] || [ "$DRYRUN" = 1 ] && run07 "${E1_P}_$s" "$s" "$R/$NAME_P/weights/best.pt"
done
say "07 끝 (지금까지 실패 ${#FAILS[@]}개)"

# 4) 13 · 20 -----------------------------------------------------------------------------------
for s in val test; do
  ex=$([ "$s" = test ] && echo "$TEST_EXCLUDE" || echo "$VAL_EXCLUDE")
  cross=$([ "$s" = test ] && echo "$CROSS_TEST" || echo "$CROSS_VAL")
  ev=("${E0_B1}_$s" "${E1_B1}_$s" "${E0_P}_$s" "${E1_P}_$s")
  c13="${s}_${TAGN}_seed0${SEED}"
  a13=(--evals "${ev[@]}" --labels B1_s0 "B1_s$SEED" 제안v1_s0 "제안v1_s$SEED" --base "${ev[0]}" --ref "${ev[1]}"
       --exclude-group "$ex" --name "$c13")
  a20=(--model B1 "${ev[0]}" "${ev[1]}" --model 제안v1 "${ev[2]}" "${ev[3]}" --seed-labels s0 "s$SEED"
       --exclude-group "$ex" --name "${s}_${TAGN}" --crosscheck "$c13" $cross)
  if [ "$DRYRUN" = 1 ]; then
    say "[DRYRUN] $PY -I train/13_compare_runs.py ${a13[*]}"; say "[DRYRUN] $PY -I train/20_seed_compare.py ${a20[*]}"; continue
  fi
  miss=0
  for e in "${ev[@]}"; do [ -f "$W/reports/eval_$e/gt_det.npz" ] || miss=1; done
  if [ "$miss" -eq 1 ]; then say "[건너뜀] $s: 평가 네 개가 다 있지 않아 13·20 을 만들지 않음"; FAILS+=("13·20 $s 건너뜀"); continue; fi
  say "13 비교: compare3_$c13"
  "$PY" -I train/13_compare_runs.py "${a13[@]}" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("13 $s"); say "[실패] 13 $s"; continue; fi
  say "20 seed 표: seeds_${s}_${TAGN} (13 결과$([ -n "$cross" ] && echo "·compare3_$cross") 와 대조)"
  "$PY" -I train/20_seed_compare.py "${a20[@]}" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { FAILS+=("20 $s"); say "[실패] 20 $s"; }
done

if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] 끝 (학습·07·13·20·지문은 하지 않음)"; exit 0; fi

# 5) 기존 파일 그대로인지 ------------------------------------------------------------------------
say "기존 파일 확인 (raw·work: 바뀐 것·없어진 것이 없고, 새 항목은 이번 run·결과 이름에만)"
ALLOW=("$LOG")
for n in "${NEW_RUNS[@]}"; do ALLOW+=("$R/$n" "$R/$n/*"); done
for e in "${NEW_EVALS[@]}"; do ALLOW+=("$W/reports/eval_$e" "$W/reports/eval_$e/*"); done
for c in "${NEW_CMPS[@]}"; do ALLOW+=("$W/reports/compare3_$c" "$W/reports/compare3_$c/*"); done
for c in "${NEW_SEEDS[@]}"; do ALLOW+=("$W/reports/seeds_$c" "$W/reports/seeds_$c/*"); done
python3 data/check_unchanged.py --compare "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" \
  --allow-new "${ALLOW[@]}" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("기존 파일 확인")
# run 폴더 매니페스트는 새 run 때문에 바뀜 (기존 run 파일이 그대로인지는 위 check_unchanged 가 봄). 테스트 목록은 바뀌면 안 됨
python3 data/check_protected.py --compare "$SNAP/protected_before.json" --allow dir:runs $PROTECT_ARGS 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("보호 목록 확인")

if [ "${#FAILS[@]}" -gt 0 ]; then
  say "실패한 단계: ${FAILS[*]}"
  say "SEED_REP_FAILED"
  exit 1
fi
say "SEED_REP_DONE 표: $W/reports/seeds_{val,test}_${TAGN}/seeds.md, $W/reports/compare3_{val,test}_${TAGN}_seed0${SEED}/compare3.md"
