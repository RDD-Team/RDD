#!/usr/bin/env bash
# 12/5 합성 v2(밝기 맞춤, 집 PC 학습) 평가·비교 (tmux v2_eval). test_eval_1205.sh 와 같은 방식.
# raw/·기존 work/ 파일·기존 run 폴더는 읽기만 함 (끝에 check_unchanged·check_protected 로 확인)
#   0) GPU 에 다른 작업이 없는지, 고정 신뢰도 0.21, 테스트 목록 해시 8c2409ea9a2e, 비교에 쓸 기존 평가가 있는지
#   1) v2 run 확인 (experiment.json: done·50 epoch·batch 3·학습 데이터 = work/synth_v2(yaml sha1 이 연구실 것과 같음)·
#      노이즈 없음(같은 집 PC)과 같은 설정). 하나라도 아니면 멈춤
#   2) 07 (고정 신뢰도 0.21, --fit-conf 안 씀): 검증 분할 전체 v2_val, 테스트 v2_test (--allow-test)
#   3) 13 (검증·테스트 각각, 검증은 V1F_20201228·테스트는 V0F_20201230 뺀 표도 - test_eval_1205.sh 와 같음):
#      A v2 vs 노이즈 없음 (같은 집 PC, 차이는 XS/S 밝기 하나)  → compare3_{val,test}_nsn_v2
#      B v2 vs 집 제안 v1                                      → compare3_{val,test}_v1home_v2
#      C B1 대비 팀 목표 판정 (기존 표 + v2)                    → compare3_{val,test}_b1_all_v2
#   4) 기존 파일 그대로인지 (check_unchanged: raw·work 전체, check_protected: 이번 시작 때 저장한 지문과 비교)
# 다시 실행하면 이어서 함 (07 은 저장한 예측을 그대로 씀, 13 은 다시 만듦). 처음 실행 때만 새 결과 이름이 비어 있어야 함
# 사용: tmux new -s v2_eval -c <프로젝트 폴더> 'bash train/v2_eval_1205.sh'
#       DRYRUN=1 bash train/v2_eval_1205.sh  → 0)·1) 확인만 하고 07·13 명령은 보여 주기만 (아무것도 쓰지 않음)
# 로그: work/reports/v2_eval_1205.log (끝 줄 V2_EVAL_DONE / V2_EVAL_FAILED)
set -u
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJ" || exit 1
W="$(realpath -m "${DEBRIS_WORK:-$PROJ/work}")"
RAW="$(realpath -m "${RAW:-$PROJ/raw}")"
export DEBRIS_WORK="$W"
unset PYTHONPATH
PY="$PROJ/.venv/bin/python"
DRYRUN="${DRYRUN:-0}"
TEST_LIST="${TEST_LIST:-$W/yolo/test.txt}"
EXPECT_TEST_SHA1="${EXPECT_TEST_SHA1-8c2409ea9a2e}"
EXPECT_CONF=0.21
TEST_EXCLUDE="${TEST_EXCLUDE-V0F_20201230}"
VAL_EXCLUDE="${VAL_EXCLUDE-V1F_20201228}"
SNAP="$W/meta/v2_eval_1205"
LOG="$W/reports/v2_eval_1205.log"
[ "$DRYRUN" = 1 ] && LOG=/dev/null
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
FAILS=()
die() { say "[실패] $*"; say "V2_EVAL_FAILED"; exit 1; }

R="$W/runs"
RUN_V2="$R/v2_brightness_yolo26s_img1280_e50"
RUN_NSN="$R/abl_no_sensor_noise_yolo26s_img1280_e50"
RUN_HOME="$R/proposal_v1_home_yolo26s_img1280_e50"
V2_YAML="$W/synth_v2/data_synth_v2.yaml"

say "v2 평가·비교 시작 (작업 폴더 $W, run ${RUN_V2#$W/}$([ "$DRYRUN" = 1 ] && echo ', DRYRUN'))"

# 0) 사전 확인 ---------------------------------------------------------------------------------
gpu=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -c .)
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null), 연산 프로세스 ${gpu}개"
[ "$gpu" -eq 0 ] || die "GPU 에 다른 작업이 있습니다: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
[ -x "$PY" ] || die "venv 파이썬이 없습니다: $PY"
"$PY" -I - "$W/reports/eval_config.json" "$EXPECT_CONF" <<'EOF' 2>&1 | tee -a "$LOG"
import json, sys
c = float(json.load(open(sys.argv[1]))["conf"])
print(f"고정 신뢰도 {c} (eval_config.json)")
sys.exit(abs(c - float(sys.argv[2])) > 1e-9)
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || die "고정 신뢰도가 0.21 이 아닙니다"
tsha=$("$PY" -I - "$PROJ/data" "$TEST_LIST" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
from common import read_list, sha1_of_list
print(sha1_of_list(sorted(os.path.basename(x) for x in read_list(sys.argv[2]))))
EOF
) || die "테스트 목록을 못 읽었습니다: $TEST_LIST"
say "테스트 목록 $(wc -l < "$TEST_LIST")장, 해시 $tsha"
[ -z "$EXPECT_TEST_SHA1" ] || [ "$tsha" = "$EXPECT_TEST_SHA1" ] || die "테스트 목록 해시 $tsha != $EXPECT_TEST_SHA1"
[ -f "$RUN_V2/weights/best.pt" ] || die "v2 가중치가 없습니다: $RUN_V2/weights/best.pt"
[ -f "$V2_YAML" ] || die "v2 학습 yaml 이 없습니다: $V2_YAML"

# 비교에 쓸 기존 평가 (모두 신뢰도 0.21 로 이미 있어야 함, 읽기만 함)
OLD_VAL=(b1_val b3_val pilot_v0_val proposal_v1_val abl_no_color_matching_val abl_no_gaussian_blur_val abl_no_sensor_noise_val proposal_v1_home_val)
OLD_TEST=(b1_test b2_test b3_test pilot_v0_test proposal_v1_test abl_no_color_matching_test abl_no_gaussian_blur_test abl_no_sensor_noise_test proposal_v1_home_test)
for e in "${OLD_VAL[@]}" "${OLD_TEST[@]}"; do
  [ -f "$W/reports/eval_$e/eval_info.json" ] || die "비교에 쓸 기존 평가가 없습니다: eval_$e"
done
say "비교에 쓸 기존 평가 ${#OLD_VAL[@]}+${#OLD_TEST[@]}개 있음"

NEW_EVALS=(v2_val v2_test)
NEW_CMPS=(val_nsn_v2 test_nsn_v2 val_v1home_v2 test_v1home_v2 val_b1_all_v2 test_b1_all_v2)
FIRST=0
if [ "$DRYRUN" != 1 ] && [ ! -f "$SNAP/before_manifest.tsv.gz" ]; then
  FIRST=1
  for e in "${NEW_EVALS[@]}"; do [ -e "$W/reports/eval_$e" ] && die "이미 있습니다: $W/reports/eval_$e (기존 파일을 건드리지 않으려고 멈춤)"; done
  for c in "${NEW_CMPS[@]}"; do [ -e "$W/reports/compare3_$c" ] && die "이미 있습니다: $W/reports/compare3_$c"; done
elif [ "$DRYRUN" = 1 ]; then
  for e in "${NEW_EVALS[@]}"; do [ -e "$W/reports/eval_$e" ] && say "[DRYRUN] 이미 있음: eval_$e"; done
  for c in "${NEW_CMPS[@]}"; do [ -e "$W/reports/compare3_$c" ] && say "[DRYRUN] 이미 있음: compare3_$c"; done
fi

# 1) v2 run 확인 --------------------------------------------------------------------------------
"$PY" -I - "$RUN_V2" "$RUN_NSN" "$RUN_HOME" "$V2_YAML" <<'EOF' 2>&1 | tee -a "$LOG"
import csv, hashlib, json, os, sys
v_dir, n_dir, h_dir, yaml_path = sys.argv[1:5]
v = json.load(open(os.path.join(v_dir, "experiment.json")))
n = json.load(open(os.path.join(n_dir, "experiment.json")))
h = json.load(open(os.path.join(h_dir, "experiment.json")))
rows = list(csv.DictReader(open(os.path.join(v_dir, "results.csv"))))
last_epoch = int(float(rows[-1]["epoch"])) if rows else 0
tl, nl = v.get("train_list") or {}, n.get("train_list") or {}
vl, nv = v.get("val_list") or {}, n.get("val_list") or {}
spec = [str(s).replace(os.sep, "/") for s in (tl.get("spec") or [])]
yaml_sha1 = hashlib.sha1(open(yaml_path, "rb").read()).hexdigest()[:12]
same_keys = ("model_sha1", "imgsz", "epochs", "seed", "patience", "fraction", "batch_used")
env_v, env_n = v.get("env") or {}, n.get("env") or {}
checks = [
    ("status done", v.get("status") == "done", v.get("status")),
    ("epochs 50 (설정)", v.get("epochs") == 50, v.get("epochs")),
    ("epoch 50 까지 기록 (results.csv·epoch_times)", last_epoch == 50 and len(rows) == 50 and len(v.get("epoch_times") or []) == 50,
     f"results.csv 끝 epoch {last_epoch}, {len(rows)}줄, epoch_times {len(v.get('epoch_times') or [])}"),
    ("batch_used 3", v.get("batch_used") == 3, v.get("batch_used")),
    ("학습 데이터 yaml = work/synth_v2/data_synth_v2.yaml (sha1 이 연구실 파일과 같음)",
     str(v.get("data_yaml", "")).replace(os.sep, "/").endswith("/work/synth_v2/data_synth_v2.yaml") and v.get("data_yaml_sha1") == yaml_sha1,
     f"{v.get('data_yaml')} sha1 {v.get('data_yaml_sha1')} / 연구실 {yaml_sha1}"),
    ("학습 목록 = b1_train + synth_v2/v2_train.txt",
     len(spec) == 2 and spec[0].endswith("/work/yolo/b1_train.txt") and spec[1].endswith("/work/synth_v2/v2_train.txt"), spec),
    ("학습 23,053장, 이름 해시 = 노이즈 없음 (이름만 보는 해시라 v1·노이즈 없음·v2 가 같음)",
     tl.get("images") == 23053 and tl.get("sha1") == nl.get("sha1"), f"{tl.get('images')}장 {tl.get('sha1')} vs {nl.get('images')}장 {nl.get('sha1')}"),
    ("학습 중 검증 목록 = 노이즈 없음", vl.get("sha1") == nv.get("sha1") and vl.get("images") == nv.get("images"),
     f"{vl.get('sha1')} {vl.get('images')}장 vs {nv.get('sha1')}"),
    ("사전학습·imgsz·epochs·seed·patience·fraction·batch = 노이즈 없음", all(v.get(k) == n.get(k) for k in same_keys),
     {k: (v.get(k), n.get(k)) for k in same_keys if v.get(k) != n.get(k)} or "모두 같음"),
    ("같은 집 PC (host·GPU·torch·ultralytics = 노이즈 없음)",
     all(env_v.get(k) == env_n.get(k) for k in ("host", "gpu", "torch", "ultralytics")),
     f"{env_v.get('host')} {env_v.get('gpu')} torch {env_v.get('torch')} ultralytics {env_v.get('ultralytics')}"),
    ("best.pt 있음", os.path.isfile(os.path.join(v_dir, "weights", "best.pt")), ""),
]
for what, ok, val in checks:
    print(f"  [{'OK' if ok else '아님'}] {what}: {val}")
m = v.get("metrics") or {}
print(f"  학습 {v.get('started')} ~ {v.get('finished')} ({v.get('hours')}시간), val_monitor best.pt mAP50 {m.get('metrics/mAP50(B)')} · "
      f"mAP50-95 {m.get('metrics/mAP50-95(B)')} · Recall {m.get('metrics/recall(B)')}")
for name, d in (("노이즈 없음", n), ("집 제안 v1", h)):
    mm = d.get("metrics") or {}
    print(f"  참고 {name}: {(d.get('env') or {}).get('host')} {d.get('hours')}시간, mAP50 {mm.get('metrics/mAP50(B)')} · "
          f"mAP50-95 {mm.get('metrics/mAP50-95(B)')} · Recall {mm.get('metrics/recall(B)')}")
sys.exit(0 if all(ok for _, ok, _ in checks) else 3)
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || die "v2 run 확인 항목 중 맞지 않는 것이 있음 (위 '아님')"
say "1) v2 run: 학습 완료·설정 확인"

if [ "$DRYRUN" != 1 ]; then
  if [ "$FIRST" -eq 1 ]; then
    say "기존 파일 지문 저장 (raw·work 전체 크기·수정 시각·링크) + 보호 목록 지문"
    python3 data/check_unchanged.py --save "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "지문 저장 실패"
    python3 data/check_protected.py --save "$SNAP/protected_before.json" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "보호 목록 지문 저장 실패"
  else
    say "[이어서] 지문이 이미 있음 ($SNAP/before_manifest.tsv.gz) - 저장한 예측은 그대로 쓰고 이어서 함"
  fi
fi

check_eval() {  # 이름, 분할 → eval_info 의 신뢰도·분할 확인
  "$PY" -I - "$W/reports/eval_$1/eval_info.json" "$2" "$EXPECT_CONF" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("split") == sys.argv[2] and abs(float(d.get("conf")) - float(sys.argv[3])) < 1e-9
print(f"  [{'확인' if ok else '이상'}] {d.get('name')}: 분할 {d.get('split')} · {d.get('n_images'):,}장 · 정답 {d.get('n_gt'):,}개 · "
      f"신뢰도 {d.get('conf')} · 모델 sha1 {d.get('model_sha1')} · 이미지 폴더 {d.get('image_root')}")
vm = d.get("val_monitor_check") or {}
if vm:
    print(f"    대조: 검증기 자체 mAP50 {vm.get('validator_all_mAP50')} vs 우리 채점 {vm.get('ours_all_ap50')}"
          + (f" / val_monitor 부분 {vm.get('ap50')} vs 학습 기록 {vm.get('train_record_mAP50')}" if 'ap50' in vm else ""))
sys.exit(0 if ok else 1)
EOF
}

run07() {  # 이름 분할 모델 [추가 인자...]
  local name="$1" split="$2" model="$3"; shift 3
  local args=(--model "$model" --name "$name" --imgsz 1280 --device 0 "$@")
  [ "$split" = test ] && args=(--model "$model" --list "$TEST_LIST" --allow-test --name "$name" --imgsz 1280 --device 0 "$@")
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY train/07_eval.py ${args[*]}"; return 0; fi
  local gpu_now
  gpu_now=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  say "07 평가: $name (모델 ${model#$W/}, GPU 연산 프로세스 ${gpu_now}개)"
  "$PY" train/07_eval.py "${args[@]}" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name"); say "[실패] 07 $name - 다음으로 넘어감"; return 1; fi
  check_eval "$name" "$split" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name 확인"); say "[실패] $name eval_info 확인"; return 1; fi
  for f in metrics.md summary_kakao.txt; do [ -f "$W/reports/eval_$name/$f" ] || { FAILS+=("07 $name $f 없음"); return 1; }; done
}

# 2) 07 ------------------------------------------------------------------------------------
run07 v2_val val "$RUN_V2/weights/best.pt"
run07 v2_test test "$RUN_V2/weights/best.pt"
say "07 끝 (실패 ${#FAILS[@]}개)"

# 3) 13 ------------------------------------------------------------------------------------
run13() {  # 결과이름 제외그룹 -- 13 인자...
  local name="$1" ex="$2"; shift 2
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY -I train/13_compare_runs.py --name $name --exclude-group $ex $*"; return 0; fi
  say "13 비교: compare3_$name"
  "$PY" -I train/13_compare_runs.py --name "$name" --exclude-group "$ex" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("13 $name"); say "[실패] 13 $name - 다음으로 넘어감"; return 1; fi
}
for s in val test; do
  ex=$([ "$s" = test ] && echo "$TEST_EXCLUDE" || echo "$VAL_EXCLUDE")
  if [ "$DRYRUN" != 1 ] && [ ! -f "$W/reports/eval_v2_$s/eval_info.json" ]; then
    say "[건너뜀] eval_v2_$s 가 없어 $s 비교를 만들지 않음"; FAILS+=("13 $s 건너뜀"); continue
  fi
  # A: v2 vs 노이즈 없음 (같은 집 PC, 밝기만 다름)
  run13 "${s}_nsn_v2" "$ex" --evals "abl_no_sensor_noise_$s" "v2_$s" --labels 노이즈없음 v2밝기 --base "abl_no_sensor_noise_$s"
  # B: v2 vs 집 제안 v1
  run13 "${s}_v1home_v2" "$ex" --evals "proposal_v1_home_$s" "v2_$s" --labels 집제안v1 v2밝기 --base "proposal_v1_home_$s"
  # C: B1 대비 팀 목표 판정 (기존 표 + v2). 검증에는 B2 평가가 없음
  if [ "$s" = val ]; then
    E=("${OLD_VAL[@]}" v2_val); L=(B1 B3 파일럿v0 제안v1 색맞춤없음 블러없음 노이즈없음 집제안v1 v2밝기)
  else
    E=("${OLD_TEST[@]}" v2_test); L=(B1 B2 B3 파일럿v0 제안v1 색맞춤없음 블러없음 노이즈없음 집제안v1 v2밝기)
  fi
  run13 "${s}_b1_all_v2" "$ex" --evals "${E[@]}" --labels "${L[@]}" --base "b1_$s" --ref "b1_$s"
done

if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] 끝 (07·13·지문은 하지 않음)"; exit 0; fi

# 4) 기존 파일 그대로인지 ------------------------------------------------------------------------
say "기존 파일 확인 (raw·work: 바뀐 것·없어진 것이 없고, 새 항목은 이번 결과 이름에만)"
ALLOW=("$LOG")
for e in "${NEW_EVALS[@]}"; do ALLOW+=("$W/reports/eval_$e" "$W/reports/eval_$e/*"); done
for c in "${NEW_CMPS[@]}"; do ALLOW+=("$W/reports/compare3_$c" "$W/reports/compare3_$c/*"); done
python3 data/check_unchanged.py --compare "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" \
  --allow-new "${ALLOW[@]}" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("기존 파일 확인")
python3 data/check_protected.py --compare "$SNAP/protected_before.json" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("보호 목록 확인")

if [ "${#FAILS[@]}" -gt 0 ]; then
  say "실패한 단계: ${FAILS[*]}"
  say "V2_EVAL_FAILED"
  exit 1
fi
say "V2_EVAL_DONE"
