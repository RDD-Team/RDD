#!/usr/bin/env bash
# 12/8 집 PC seed 반복 run 채점 + 연구실·집 4회 합친 seed 표 (tmux home_eval). v2_eval_1205.sh·seed_rep_1206.sh 와 같은 방식
# raw/·기존 work/ 파일·기존 run 폴더·share/home_runs(원본)는 읽기만 함 (끝에 check_unchanged·check_protected·sha1 로 확인)
#   0) GPU 에 다른 작업이 없는지, 고정 신뢰도 0.21, 테스트 목록 해시 8c2409ea9a2e, 연구실 seed 반복(seed_rep) 이 끝났는지,
#      비교에 쓸 기존 평가·13 표가 있는지, 새 이름이 비어 있는지(처음 실행 때)
#   1) 집 run 3개 확인 (하나라도 아니면 복사·채점하지 않고 멈춤):
#      status done · epochs 50 · results.csv·epoch_times 50 · batch_used 3 · seed (b1_home 0, b1_home_s1 1, proposal_v1_home_s1 1) ·
#      학습 목록 해시·장수 / data yaml sha1·경로 / val_monitor / 사전학습 sha1 / imgsz 등 = 연구실의 같은 모델·같은 seed run,
#      args.yaml (집 경로 → 연구실 경로로 맞춘 뒤) 은 name·save_dir 만 다름, 환경 = 집 제안 v1 seed 0 (같은 집 PC),
#      학습 로그 끝 [끝]·Traceback 없음, best.pt 있음
#   2) 지문 저장 (check_unchanged raw·work, check_protected, share/home_runs 파일 sha1)
#   3) run 폴더 복사 share/home_runs/<run> → work/runs/<run> (cp -a, share 쪽은 그대로) → diff -r 로 같은지
#   4) 07 (seed_rep_1206.sh 와 같은 인자, 고정 신뢰도 0.21, --fit-conf 안 씀): 검증 분할 전체 <exp>_val, 테스트 <exp>_test (--allow-test)
#      집 제안 v1 seed 0 은 12/5 평가(proposal_v1_home_{val,test}) 를 그대로 씀
#   5) 13: compare3_{s}_home_seed01 (집 B1 s0·s1·제안 s0·s1, 연구실 lab_seed01 과 같은 구성)
#          compare3_{s}_home_b1base (집 B1 s0 기준: 집에서 학습한 1회 모델 — Abl 3종·집 제안 v1·v2, 22 대조용)
#   6) 20: seeds_{s}_home (집 2회), seeds_{s}_lab_home (연구실·집 4회: lab_s0 lab_s1 home_s0 home_s1)
#      검증은 V1F_20201228, 테스트는 V0F_20201230 뺀 표도. 13 결과·이전 표와 대조
#   7) 기존 파일 그대로인지 (새 항목은 이번 이름에만), work/runs 사본 = share/home_runs 원본, 원본 sha1 그대로
# 다시 실행하면 이어서 함 (복사한 run 은 같은지만 확인, eval_info.json 이 있는 07 은 건너뜀, 13·20 은 다시 만듦)
# 사용: tmux new -d -s home_eval -c <프로젝트 폴더> 'bash train/home_eval_1208.sh; echo; echo "끝 (Enter 로 닫기)"; read'
#       DRYRUN=1 bash train/home_eval_1208.sh  → 0)·1) 확인만 하고 복사·07·13·20 명령은 보여 주기만 (아무것도 쓰지 않음)
# 로그: work/reports/home_eval_1208.log (끝 줄 HOME_EVAL_DONE / HOME_EVAL_FAILED)
set -u
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJ" || exit 1
W="$(realpath -m "${DEBRIS_WORK:-$PROJ/work}")"
RAW="$(realpath -m "${RAW:-$PROJ/raw}")"
export DEBRIS_WORK="$W"
unset PYTHONPATH
PY="$PROJ/.venv/bin/python"
DRYRUN="${DRYRUN:-0}"
HOME_SRC="$(realpath -m "${HOME_SRC:-$PROJ/share/home_runs}")"
TEST_LIST="${TEST_LIST:-$W/yolo/test.txt}"
EXPECT_TEST_SHA1="${EXPECT_TEST_SHA1-8c2409ea9a2e}"
EXPECT_CONF=0.21
TEST_EXCLUDE="${TEST_EXCLUDE-V0F_20201230}"
VAL_EXCLUDE="${VAL_EXCLUDE-V1F_20201228}"
SEED_REP_LOG="$W/reports/seed_rep_1206.log"
SNAP="$W/meta/home_eval_1208"
LOG="$W/reports/home_eval_1208.log"
[ "$DRYRUN" = 1 ] && LOG=/dev/null
mkdir -p "$W/reports"
say() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
FAILS=()
die() { say "[실패] $*"; say "HOME_EVAL_FAILED"; exit 1; }
gpu_n() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .; }

R="$W/runs"
# 새 run (집 PC) : 연구실의 같은 모델·같은 seed run : seed : 07 이름 앞부분
SPECS=(
  "b1_home_yolo26s_img1280_e50:b1_yolo26s_img1280_e50:0:b1_home"
  "b1_home_s1_yolo26s_img1280_e50:b1_s1_yolo26s_img1280_e50:1:b1_home_s1"
  "proposal_v1_home_s1_yolo26s_img1280_e50:proposal_v1_s1_yolo26s_img1280_e50:1:proposal_v1_home_s1"
)
HOME_ENV_REF="$R/proposal_v1_home_yolo26s_img1280_e50"  # 집 PC 환경 기준 (집 제안 v1 seed 0, 12/5 에 채점함)
NEW_RUNS=(); NEW_EXPS=()
for sp in "${SPECS[@]}"; do IFS=: read -r n _r _s e <<<"$sp"; NEW_RUNS+=("$n"); NEW_EXPS+=("$e"); done
NEW_EVALS=(); for e in "${NEW_EXPS[@]}"; do NEW_EVALS+=("${e}_val" "${e}_test"); done
NEW_CMPS=(val_home_seed01 test_home_seed01 val_home_b1base test_home_b1base)
NEW_SEEDS=(val_home test_home val_lab_home test_lab_home)

say "집 PC seed run 채점·4회 seed 표 시작 (작업 폴더 $W, 원본 $HOME_SRC$([ "$DRYRUN" = 1 ] && echo ', DRYRUN'))"

# 0) 사전 확인 ---------------------------------------------------------------------------------
say "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null), 연산 프로세스 $(gpu_n)개"
[ "$(gpu_n)" -eq 0 ] || die "GPU 에 다른 작업이 있습니다: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
[ -x "$PY" ] || die "venv 파이썬이 없습니다: $PY"
"$PY" -I -c "import platform, torch, ultralytics; print(f'환경: python {platform.python_version()} · ultralytics {ultralytics.__version__} · torch {torch.__version__} · cuda {torch.version.cuda} · {platform.node()}')" 2>&1 | tee -a "$LOG"
"$PY" -I - "$W/reports/eval_config.json" "$EXPECT_CONF" <<'EOF' 2>&1 | tee -a "$LOG"
import json, sys
c = float(json.load(open(sys.argv[1]))["conf"])
print(f"고정 신뢰도 {c} (eval_config.json)")
sys.exit(abs(c - float(sys.argv[2])) > 1e-9)
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || die "고정 신뢰도가 $EXPECT_CONF 이 아닙니다"
tsha=$("$PY" -I - "$PROJ/data" "$TEST_LIST" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
from common import read_list, sha1_of_list
print(sha1_of_list(sorted(os.path.basename(x) for x in read_list(sys.argv[2]))))
EOF
) || die "테스트 목록을 못 읽었습니다: $TEST_LIST"
say "테스트 목록 $(wc -l < "$TEST_LIST")장, 해시 $tsha"
[ -z "$EXPECT_TEST_SHA1" ] || [ "$tsha" = "$EXPECT_TEST_SHA1" ] || die "테스트 목록 해시 $tsha != $EXPECT_TEST_SHA1"
last=$(grep -a . "$SEED_REP_LOG" 2>/dev/null | tail -1)
case "$last" in *SEED_REP_DONE*) say "연구실 seed 반복 끝: ${last:0:60}…" ;; *) die "연구실 seed 반복(seed_rep) 이 끝나지 않았습니다: $last" ;; esac

OLD=(b1 b1_s1 proposal_v1 proposal_v1_s1 proposal_v1_home abl_no_color_matching abl_no_gaussian_blur abl_no_sensor_noise v2)
for s in val test; do
  for e in "${OLD[@]}"; do
    [ -f "$W/reports/eval_${e}_$s/eval_info.json" ] && [ -f "$W/reports/eval_${e}_$s/gt_det.npz" ] || die "비교에 쓸 기존 평가가 없습니다: eval_${e}_$s"
  done
done
for c in val_lab_seed01 test_lab_seed01 test_b1_all b1_b3_pilot_v0_proposal_v1; do
  [ -f "$W/reports/compare3_$c/compare3.csv" ] || die "대조할 이전 표가 없습니다: compare3_$c"
done
say "비교에 쓸 기존 평가 $((${#OLD[@]} * 2))개·이전 표 4개 있음"
for n in "${NEW_RUNS[@]}"; do [ -f "$HOME_SRC/$n/weights/best.pt" ] || die "집 run 이 없습니다: $HOME_SRC/$n"; done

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

# 1) 집 run 확인 --------------------------------------------------------------------------------
say "1) 집 run 확인 (연구실의 같은 모델·같은 seed run 과 대조)"
"$PY" -I - "$PROJ" "$HOME_SRC" "$R" "$HOME_ENV_REF" "${SPECS[@]}" <<'EOF' 2>&1 | tee -a "$LOG"
import csv, hashlib, json, os, sys
proj, src, runs, env_ref = sys.argv[1:5]
specs = [s.split(":") for s in sys.argv[5:]]
he = json.load(open(os.path.join(env_ref, "experiment.json")))
SAME_TOP = ("model", "imgsz", "epochs", "fraction", "workers", "device", "patience", "split", "trial", "extra",
            "data_yaml_sha1", "model_sha1", "batch_used", "n_train_used", "n_val")
ENV = ("python", "ultralytics", "torch", "cuda", "gpu", "host")
all_ok = True
for name, ref_name, seed, exp in specs:
    d, rd = os.path.join(src, name), os.path.join(runs, ref_name)
    j = json.load(open(os.path.join(d, "experiment.json")))
    r = json.load(open(os.path.join(rd, "experiment.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
    last_epoch = int(float(rows[-1]["epoch"])) if rows else 0
    sd = str(j.get("save_dir", ""))
    root = sd[: -len(f"/work/runs/{name}")] if sd.endswith(f"/work/runs/{name}") else None
    rel = lambda p, rt: str(p).replace(os.sep, "/")[len(rt):] if rt and str(p).startswith(rt) else str(p)
    r_root = str(r.get("save_dir", ""))[: -len(f"/work/runs/{ref_name}")]
    # args.yaml: 집 경로 → 연구실 경로로 바꾼 뒤 비교
    def flat(txt):  # args.yaml 은 한 줄에 '키: 값' (Ultralytics 가 쓴 평평한 형식; venv 에 PyYAML 이 없어 줄로 비교)
        out = {}
        for ln in txt.splitlines():
            if ln and not ln[0].isspace() and ":" in ln:
                k, v = ln.split(":", 1)
                out[k.strip()] = v.strip()
        return out
    a_txt = open(os.path.join(d, "args.yaml"), encoding="utf-8").read()
    a = flat(a_txt.replace(root + "/", proj + "/") if root else a_txt)
    ra = flat(open(os.path.join(rd, "args.yaml"), encoding="utf-8").read())
    adiff = sorted(k for k in set(a) | set(ra) if a.get(k) != ra.get(k))
    tl, rtl = j.get("train_list") or {}, r.get("train_list") or {}
    vl, rvl = j.get("val_list") or {}, r.get("val_list") or {}
    env, envh = j.get("env") or {}, he.get("env") or {}
    log = os.path.join(src, f"{exp}_train.log")
    log_ok, log_note = False, "로그 없음"
    if os.path.isfile(log):
        with open(log, "rb") as f:
            raw = f.read()
        tail = raw[-200000:].decode("utf-8", "replace")  # 끝 줄 뒤에 epoch 시간 긴 줄이 있음
        tb = raw.count(b"Traceback")
        log_ok = "[끝]" in tail and tb == 0
        log_note = f"{os.path.basename(log)} 끝 [끝] {'있음' if '[끝]' in tail else '없음'}, Traceback {tb}개"
    best = os.path.join(d, "weights", "best.pt")
    bsha = hashlib.sha1(open(best, "rb").read()).hexdigest()[:12] if os.path.isfile(best) else None
    checks = [
        ("status done", j.get("status") == "done", j.get("status")),
        ("epochs 50 (설정)", j.get("epochs") == 50, j.get("epochs")),
        ("epoch 50 까지 기록 (results.csv·epoch_times)", last_epoch == 50 and len(rows) == 50 and len(j.get("epoch_times") or []) == 50,
         f"results.csv 끝 epoch {last_epoch}, {len(rows)}줄, epoch_times {len(j.get('epoch_times') or [])}"),
        ("batch_used 3", j.get("batch_used") == 3, j.get("batch_used")),
        (f"seed {seed}", str(j.get("seed")) == seed and str((j.get("ultralytics_args") or {}).get("seed")) == seed and str(r.get("seed")) == seed,
         f"{j.get('seed')} (연구실 {ref_name} {r.get('seed')})"),
        ("학습 목록 해시·장수 = 연구실", tl.get("sha1") == rtl.get("sha1") and tl.get("images") == rtl.get("images"),
         f"{tl.get('sha1')} {tl.get('images')}장 / 연구실 {rtl.get('sha1')} {rtl.get('images')}장"),
        ("학습 목록 경로 = 연구실 (프로젝트 안 상대 경로)",
         [rel(x, root) for x in (tl.get("spec") if isinstance(tl.get("spec"), list) else [tl.get("spec")])]
         == [rel(x, r_root) for x in (rtl.get("spec") if isinstance(rtl.get("spec"), list) else [rtl.get("spec")])],
         tl.get("spec")),
        ("학습 중 검증 목록 = 연구실", vl.get("sha1") == rvl.get("sha1") and vl.get("images") == rvl.get("images"),
         f"{vl.get('sha1')} {vl.get('images')}장"),
        ("data yaml (경로·sha1) = 연구실", rel(j.get("data_yaml"), root) == rel(r.get("data_yaml"), r_root) and j.get("data_yaml_sha1") == r.get("data_yaml_sha1"),
         f"{rel(j.get('data_yaml'), root)} sha1 {j.get('data_yaml_sha1')}"),
        ("사전학습·imgsz·epochs·fraction·workers·patience·split·장수 등 = 연구실", all(j.get(k) == r.get(k) for k in SAME_TOP),
         {k: (j.get(k), r.get(k)) for k in SAME_TOP if j.get(k) != r.get(k)} or "모두 같음"),
        ("args.yaml: 경로를 맞추면 name·save_dir 만 다름", root is not None and len(a) >= 50 and set(adiff) <= {"name", "save_dir"},
         f"다른 키 {adiff} (키 {len(a)}개)"),
        ("환경 = 집 제안 v1 seed 0 (같은 집 PC)", all(env.get(k) == envh.get(k) for k in ENV),
         f"{env.get('host')} {env.get('gpu')} torch {env.get('torch')} ultralytics {env.get('ultralytics')}"),
        ("학습 로그 끝남·오류 없음", log_ok, log_note),
        ("best.pt 있음", bsha is not None, f"sha1 {bsha}"),
    ]
    print(f"  ■ {name} (seed {seed}) vs 연구실 {ref_name}")
    for what, ok, val in checks:
        print(f"    [{'OK' if ok else '아님'}] {what}: {val}")
    m = j.get("metrics") or {}
    print(f"    학습 {j.get('started')} ~ {j.get('finished')} ({j.get('hours')}시간), val_monitor best.pt mAP50 {m.get('metrics/mAP50(B)')} · "
          f"mAP50-95 {m.get('metrics/mAP50-95(B)')} · Recall {m.get('metrics/recall(B)')}")
    all_ok &= all(ok for _, ok, _ in checks)
sys.exit(0 if all_ok else 3)
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || die "집 run 확인 항목 중 맞지 않는 것이 있음 (위 '아님') — 복사·채점하지 않음"
say "1) 집 run 3개: 학습 완료·설정 확인 (모두 OK)"

if [ "$DRYRUN" != 1 ]; then
  if [ "$FIRST" -eq 1 ]; then
    say "2) 기존 파일 지문 저장 (raw·work 전체 크기·수정 시각·링크) + 보호 목록 지문 + 집 run 원본 sha1"
    mkdir -p "$SNAP"
    python3 data/check_unchanged.py --save "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "지문 저장 실패"
    python3 data/check_protected.py --save "$SNAP/protected_before.json" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "보호 목록 지문 저장 실패"
    (cd "$HOME_SRC" && find . -type f -print0 | sort -z | xargs -0 sha1sum) > "$SNAP/home_runs_sha1.txt" || die "집 run 원본 sha1 저장 실패"
    say "  집 run 원본 파일 $(wc -l < "$SNAP/home_runs_sha1.txt")개 sha1 저장"
  else
    say "[이어서] 지문이 이미 있음 ($SNAP/before_manifest.tsv.gz) - 복사한 run 은 같은지만 보고, 끝난 07 은 건너뜀"
  fi
fi

# 3) 복사 ----------------------------------------------------------------------------------------
for n in "${NEW_RUNS[@]}"; do
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] cp -a $HOME_SRC/$n $R/$n"; continue; fi
  if [ -e "$R/$n" ]; then
    diff -rq "$HOME_SRC/$n" "$R/$n" >/dev/null || die "이미 있는 $R/$n 이 원본과 다릅니다 (사람이 확인)"
    say "[이어서] 3) $n: 이미 복사됨, 원본과 같음"
    continue
  fi
  cp -a "$HOME_SRC/$n" "$R/$n" || die "복사 실패: $n"
  diff -rq "$HOME_SRC/$n" "$R/$n" || die "복사본이 원본과 다릅니다: $n"
  say "3) 복사 $n → ${R#$W/}/ ($(find "$R/$n" -type f | wc -l)개 파일, 원본과 같음)"
done

# 4) 07 ----------------------------------------------------------------------------------------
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

wait_gpu() {  # 다른 연산 프로세스가 없어질 때까지 최대 10분
  local i
  for i in $(seq 1 60); do
    [ "$(gpu_n)" -eq 0 ] && return 0
    [ "$i" -eq 1 ] && say "GPU 에 다른 작업이 있어 기다림: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ' ')"
    sleep 10
  done
  return 1
}

run07() {  # 이름 분할 모델
  local name="$1" split="$2" model="$3"
  local args=(--model "$model" --name "$name" --imgsz 1280 --device 0)
  [ "$split" = test ] && args=(--model "$model" --list "$TEST_LIST" --allow-test --name "$name" --imgsz 1280 --device 0)
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY train/07_eval.py ${args[*]}"; return 0; fi
  if [ -f "$W/reports/eval_$name/eval_info.json" ]; then
    say "[이어서] 07 $name: 이미 끝남 → 확인만"
  else
    wait_gpu || { FAILS+=("07 $name GPU 대기"); say "[실패] 07 $name: GPU 가 비지 않음"; return 1; }
    say "07 평가: $name (모델 ${model#$W/})"
    "$PY" train/07_eval.py "${args[@]}" 2>&1 | tee -a "$LOG"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name"); say "[실패] 07 $name - 다음으로 넘어감"; return 1; fi
  fi
  check_eval "$name" "$split" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("07 $name 확인"); say "[실패] $name eval_info 확인"; return 1; fi
  for f in metrics.md metrics.csv summary_kakao.txt gt_det.npz; do [ -f "$W/reports/eval_$name/$f" ] || { FAILS+=("07 $name $f 없음"); return 1; }; done
}

for s in val test; do
  for i in "${!NEW_RUNS[@]}"; do
    run07 "${NEW_EXPS[$i]}_$s" "$s" "$R/${NEW_RUNS[$i]}/weights/best.pt"
  done
done
say "07 끝 (지금까지 실패 ${#FAILS[@]}개)"

# 5) 13 · 6) 20 ----------------------------------------------------------------------------------
run13() {  # 결과이름 제외그룹 -- 13 인자...
  local name="$1" ex="$2"; shift 2
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY -I -B train/13_compare_runs.py --name $name --exclude-group $ex $*"; return 0; fi
  say "13 비교: compare3_$name"
  "$PY" -I -B train/13_compare_runs.py --name "$name" --exclude-group "$ex" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("13 $name"); say "[실패] 13 $name"; return 1; fi
}
run20() {  # 결과이름 -- 20 인자...
  local name="$1"; shift
  if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] $PY -I -B train/20_seed_compare.py --name $name $*"; return 0; fi
  say "20 seed 표: seeds_$name"
  "$PY" -I -B train/20_seed_compare.py --name "$name" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILS+=("20 $name"); say "[실패] 20 $name"; return 1; fi
}
for s in val test; do
  ex=$([ "$s" = test ] && echo "$TEST_EXCLUDE" || echo "$VAL_EXCLUDE")
  cross=$([ "$s" = test ] && echo test_b1_all || echo b1_b3_pilot_v0_proposal_v1)
  need=(b1_home b1_home_s1 proposal_v1_home_s1)
  miss=0
  for e in "${need[@]}"; do [ "$DRYRUN" = 1 ] || [ -f "$W/reports/eval_${e}_$s/gt_det.npz" ] || miss=1; done
  if [ "$miss" -eq 1 ]; then say "[건너뜀] $s: 새 평가가 다 있지 않아 13·20 을 만들지 않음"; FAILS+=("13·20 $s 건너뜀"); continue; fi
  hs=("b1_home_$s" "b1_home_s1_$s" "proposal_v1_home_$s" "proposal_v1_home_s1_$s")
  run13 "${s}_home_seed01" "$ex" --evals "${hs[@]}" --labels B1_home_s0 B1_home_s1 제안v1_home_s0 제안v1_home_s1 \
    --base "b1_home_$s" --ref "b1_home_s1_$s" && h13=1 || h13=0
  run13 "${s}_home_b1base" "$ex" --evals "b1_home_$s" "abl_no_color_matching_$s" "abl_no_gaussian_blur_$s" "abl_no_sensor_noise_$s" \
    "proposal_v1_home_$s" "v2_$s" --labels B1_home_s0 색맞춤없음 블러없음 노이즈없음 집제안v1 v2밝기 --base "b1_home_$s" --ref "b1_home_$s"
  [ "$h13" -eq 1 ] || { say "[건너뜀] $s: 13 home_seed01 이 없어 20 을 만들지 않음"; continue; }
  run20 "${s}_home" --model B1 "b1_home_$s" "b1_home_s1_$s" --model 제안v1 "proposal_v1_home_$s" "proposal_v1_home_s1_$s" \
    --seed-labels home_s0 home_s1 --exclude-group "$ex" --crosscheck "${s}_home_seed01"
  run20 "${s}_lab_home" --model B1 "b1_$s" "b1_s1_$s" "b1_home_$s" "b1_home_s1_$s" \
    --model 제안v1 "proposal_v1_$s" "proposal_v1_s1_$s" "proposal_v1_home_$s" "proposal_v1_home_s1_$s" \
    --seed-labels lab_s0 lab_s1 home_s0 home_s1 --exclude-group "$ex" --crosscheck "${s}_lab_seed01" "${s}_home_seed01" "$cross"
done

if [ "$DRYRUN" = 1 ]; then say "[DRYRUN] 끝 (복사·07·13·20·지문은 하지 않음)"; exit 0; fi

# 7) 기존 파일 그대로인지 ------------------------------------------------------------------------
say "기존 파일 확인 (raw·work: 바뀐 것·없어진 것이 없고, 새 항목은 이번 run·결과 이름에만)"
ALLOW=("$LOG")
for n in "${NEW_RUNS[@]}"; do ALLOW+=("$R/$n" "$R/$n/*"); done
for e in "${NEW_EVALS[@]}"; do ALLOW+=("$W/reports/eval_$e" "$W/reports/eval_$e/*"); done
for c in "${NEW_CMPS[@]}"; do ALLOW+=("$W/reports/compare3_$c" "$W/reports/compare3_$c/*"); done
for c in "${NEW_SEEDS[@]}"; do ALLOW+=("$W/reports/seeds_$c" "$W/reports/seeds_$c/*"); done
python3 data/check_unchanged.py --compare "$SNAP/before_manifest.tsv.gz" --roots "$RAW" "$W" --exclude "$SNAP" "$LOG" \
  --allow-new "${ALLOW[@]}" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("기존 파일 확인")
# run 폴더 매니페스트는 새 run 사본 때문에 바뀜 (기존 run 파일이 그대로인지는 위 check_unchanged 가 봄)
python3 data/check_protected.py --compare "$SNAP/protected_before.json" --allow dir:runs 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAILS+=("보호 목록 확인")
for n in "${NEW_RUNS[@]}"; do
  diff -rq "$HOME_SRC/$n" "$R/$n" >/dev/null || { FAILS+=("사본 $n"); say "[실패] work/runs/$n 이 원본과 달라짐"; }
done
if (cd "$HOME_SRC" && sha1sum --quiet -c "$SNAP/home_runs_sha1.txt") 2>&1 | tee -a "$LOG" && \
   [ "$(cd "$HOME_SRC" && find . -type f | wc -l)" -eq "$(wc -l < "$SNAP/home_runs_sha1.txt")" ]; then
  say "[통과] share/home_runs 원본 그대로 (파일 $(wc -l < "$SNAP/home_runs_sha1.txt")개 sha1 같음, 새 파일 없음), work/runs 사본 = 원본"
else
  FAILS+=("집 run 원본"); say "[실패] share/home_runs 원본이 바뀜"
fi

if [ "${#FAILS[@]}" -gt 0 ]; then
  say "실패한 단계: ${FAILS[*]}"
  say "HOME_EVAL_FAILED"
  exit 1
fi
say "HOME_EVAL_DONE 표: $W/reports/seeds_{val,test}_lab_home/seeds.md (4회), seeds_{val,test}_home, compare3_{val,test}_home_{seed01,b1base}"
