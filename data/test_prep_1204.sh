#!/usr/bin/env bash
# 12/5 테스트 최종 채점 준비 (12/4 밤) 전체 순서. 테스트 이미지로 예측·평가는 하지 않음 (07 안 부름)
#   1) get_test_images.sh   테스트 이미지 묶음 받기 (work/meta/image_keys_test.txt, 마감 07:00·강제 종료 07:20)
#   2) 17_add_test_images.py  받은 테스트 이미지 → work/yolo/images·labels/test, work/yolo/test.txt (기존은 test_1108.txt 로 백업)
#   3) check_protected.py   학습·검증 목록·분할·메타데이터·run 폴더가 시작 전과 같은지 (before.json)
#   4) 18_zerodce_test.py   B2 Zero-DCE 보정본 (미리보기 3장 → 테스트 전체) → work/b2_test_zerodce/
#   5) check_protected.py   다시 확인
# 17·18 은 Claude 가 가짜 데이터로 시험한 뒤 work/meta/test_update_1204/ready_17·ready_18 을 만듦. 없으면 기다림 (07:30 까지)
# 사용 (tmux dltest 안, AIHUB_KEY 를 export 한 뒤): bash data/test_prep_1204.sh
# 로그: work/meta/test_prep_1204.log (끝 줄 TEST_PREP_DONE / TEST_PREP_FAILED), 다운로드 자세한 로그 work/meta/download_test_log.txt
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # 프로젝트 폴더 (data/ 의 상위)
LOG=work/meta/test_prep_1204.log
SNAP=work/meta/test_update_1204
CODE="${CODE:-demo/prepare_zero_dce_b2.py}"   # 팀 저장소 RDD-Team/RDD 4e43333 의 파일 (sha256 아래와 같음)
CODE_SHA256=3a1ca565aeb8ac627a07ce65b2369f0be22857151d76bd2ee024629d1e0e01a2
WAIT_UNTIL=${WAIT_UNTIL:-"2026-12-05 07:30"}
log() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fail() { log "$*"; log "TEST_PREP_FAILED"; exit 1; }
[ -n "${AIHUB_KEY:-}" ] || { echo "AIHUB_KEY가 비어 있습니다. export AIHUB_KEY='키' 후 다시 실행"; exit 1; }
[ -f "$SNAP/before.json" ] || { echo "[오류] $SNAP/before.json 이 없습니다 (시작 전 지문)"; exit 1; }

log "시작 (다운로드 → 17 → 보호 확인 → 18 Zero-DCE → 보호 확인)"
bash data/get_test_images.sh || fail "[실패] 다운로드 스크립트 오류"
unset AIHUB_KEY
log "다운로드 단계 끝 (.done: $(for k in $(cat work/meta/image_keys_test.txt); do [ -f raw/images/$k/.done ] && echo $k; done | wc -l)/$(wc -w < work/meta/image_keys_test.txt))"

until_s=$(date -d "$WAIT_UNTIL" +%s)
for f in ready_17 ready_18; do
  while [ ! -f "$SNAP/$f" ]; do
    [ "$(date +%s)" -lt "$until_s" ] || fail "[중단] $SNAP/$f 가 $WAIT_UNTIL 까지 없음 (17·18 시험이 안 끝남)"
    log "[대기] $SNAP/$f 를 기다리는 중 (17·18 가짜 데이터 시험)"; sleep 300
  done
done

log "17 테스트 목록에 넣기"
python3 data/17_add_test_images.py 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "[실패] 17_add_test_images.py"
log "보호 확인 (17 뒤)"
python3 data/check_protected.py --compare "$SNAP/before.json" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "[실패] 보호 확인 (17 뒤) - 18 은 하지 않음"

log "18 Zero-DCE (GPU 상태: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | wc -l)개 연산 프로세스)"
ok=0
for try in 1 2; do
  env -u PYTHONPATH .venv/bin/python -I train/18_zerodce_test.py --code "$CODE" --code-sha256 "$CODE_SHA256" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then ok=1; break; fi
  [ "$try" -eq 1 ] && log "[다시] 18 실패 → 한 번 더 (이미 된 것은 건너뛰고 빠진·지운 것만 다시 만듦)"
done
[ "$ok" -eq 1 ] || fail "[실패] 18_zerodce_test.py (2번)"
log "보호 확인 (18 뒤)"
python3 data/check_protected.py --compare "$SNAP/before.json" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "[실패] 보호 확인 (18 뒤)"
log "TEST_PREP_DONE"
