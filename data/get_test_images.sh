#!/usr/bin/env bash
# 테스트 분할 이미지 묶음 받기 (12/4 밤). get_images.sh 와 같은 방식(aihubshell → raw/images/<filekey>/ → zip 2회 풀기 → .done)에
# 마감 시각을 더함
#   키 목록: work/meta/image_keys_test.txt (16_pick_test_zips.py 가 만든 순서)
#   마감: 묶음을 시작하기 전에 '지금 + 크기 / 실측 속도'가 DEADLINE 을 넘으면 그 묶음부터는 안 받음
#         HARD_STOP 이 되면 받던 묶음도 멈춤 (.done 이 안 생기므로 17 이 안 씀)
#   속도: 처음엔 RATE_GBH(11/8 실측 148.4GB/254분 ≈ 35GB/h, 병합·압축 해제 포함), 묶음이 끝날 때마다 이번 실측값
#   디스크: 남은 공간 < 묶음 크기×3(tar + 조각 + 병합 zip) + RESERVE_GB 이면 멈춤
#   AI Hub 키는 AIHUB_KEY 환경변수로만 받고 화면·파일에 쓰지 않음
# 사용: bash data/get_test_images.sh            (보통은 data/test_prep_1204.sh 가 부름)
#       DRYRUN=1 bash data/get_test_images.sh   받지 않고 묶음별 예상 시각만 (키 필요 없음)
# 로그: work/meta/download_test_log.txt (상태 줄은 '[' 로 시작, aihubshell 출력도 같이 들어감)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # 프로젝트 폴더 (data/ 의 상위)
AIHUBSHELL="$(realpath -m "${AIHUBSHELL:-./aihubshell}")"   # AI Hub 다운로드 도구 (저장소에 없음, 따로 받기)
KEYS_FILE=${KEYS_FILE:-work/meta/image_keys_test.txt}
DEADLINE=${DEADLINE:-"2026-12-05 07:00"}
HARD_STOP=${HARD_STOP:-"2026-12-05 07:20"}
RATE_GBH=${RATE_GBH:-35}
RESERVE_GB=${RESERVE_GB:-150}
DRYRUN=${DRYRUN:-0}
LOG=work/meta/download_test_log.txt
CAT=data/aihub_178_toa_files.csv
[ -f "$KEYS_FILE" ] || { echo "[오류] $KEYS_FILE 가 없습니다. 먼저 python3 data/16_pick_test_zips.py --top N"; exit 1; }
if [ "$DRYRUN" != 1 ] && [ -z "${AIHUB_KEY:-}" ]; then
  echo "AIHUB_KEY가 비어 있습니다. export AIHUB_KEY='키' 후 다시 실행"; exit 1
fi
dl_s=$(date -d "$DEADLINE" +%s) || exit 1
hs_s=$(date -d "$HARD_STOP" +%s) || exit 1
log() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$LOG"; }
size_gb() { awk -F, -v k="$1" '$1==k && $3=="image"{printf "%.2f", $6/1024}' "$CAT"; }
fcalc() { awk "BEGIN{printf \"%.2f\", $1}"; }

sum_gb=0; sum_sec=0; n_ok=0; n_plan=0; t_sim=$(date +%s); stop_reason=""
keys=$(cat "$KEYS_FILE")
log "시작: 묶음 $(echo $keys | wc -w)개, 마감 $DEADLINE (강제 종료 $HARD_STOP), 초기 속도 ${RATE_GBH}GB/h$([ "$DRYRUN" = 1 ] && echo ', DRYRUN')"
for k in $keys; do
  n_plan=$((n_plan + 1))
  if [ -f "raw/images/$k/.done" ]; then log "[건너뜀] $k (이미 .done)"; n_ok=$((n_ok + 1)); continue; fi
  sz=$(size_gb "$k")
  [ -n "$sz" ] || { log "[확인 필요] $k: 목록($CAT)에 없음, 건너뜀"; continue; }
  rate=$(awk -v g="$sum_gb" -v s="$sum_sec" -v r="$RATE_GBH" 'BEGIN{ if (s > 600) printf "%.2f", g*3600/s; else printf "%.2f", r }')
  est=$(awk -v z="$sz" -v r="$rate" 'BEGIN{printf "%d", z/r*3600}')
  now=$(date +%s); [ "$DRYRUN" = 1 ] && now=$t_sim
  if [ $((now + est)) -gt "$dl_s" ]; then
    stop_reason="마감: $k(${sz}GB)는 예상 $(date -d @$((now + est)) '+%H:%M')에 끝나 $DEADLINE 을 넘음"
    log "[마감] $stop_reason → 여기서 멈춤"; break
  fi
  avail=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  need=$(awk -v z="$sz" -v r="$RESERVE_GB" 'BEGIN{printf "%d", z*3 + r}')
  if [ "$avail" -lt "$need" ]; then
    stop_reason="디스크: 남은 ${avail}GB < 필요 ${need}GB"; log "[중단] $stop_reason"; break
  fi
  if [ "$DRYRUN" = 1 ]; then
    log "[예정] $k ${sz}GB: $(date -d @$now '+%H:%M') ~ $(date -d @$((now + est)) '+%H:%M') (속도 ${rate}GB/h)"
    t_sim=$((now + est)); continue
  fi
  remaining=$((hs_s - now))
  [ "$remaining" -gt 60 ] || { stop_reason="강제 종료 시각"; log "[마감] $stop_reason"; break; }
  mkdir -p "raw/images/$k"
  t0=$(date +%s)
  log "$k 받는 중 (${sz}GB, 예상 $(date -d @$((t0 + est)) '+%H:%M') 끝, 속도 ${rate}GB/h)"
  (cd "raw/images/$k" && timeout --kill-after=30 "$remaining" "$AIHUBSHELL" -mode d -datasetkey 178 \
     -filekey "$k" -aihubapikey "$AIHUB_KEY") >> "$LOG" 2>&1
  rc=$?
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    stop_reason="강제 종료($HARD_STOP): $k 받던 중 멈춤 (.done 없음)"; log "[마감] $stop_reason"; break
  fi
  unzip_fail=0
  for pass in 1 2; do
    while IFS= read -r -d '' z; do
      left=$((hs_s - $(date +%s)))
      [ "$left" -gt 0 ] || { unzip_fail=1; break; }
      if timeout "$left" unzip -q -o "$z" -d "${z%.zip}"; then rm "$z"; else unzip_fail=1; log "[확인 필요] 압축 해제 실패: $z"; fi
    done < <(find "raw/images/$k" -name "*.zip" -print0)
  done
  n=$(find "raw/images/$k" -name "*.png" | wc -l)
  left_zip=$(find "raw/images/$k" -name "*.zip" -o -name "*.part*" -o -name "download.tar" | wc -l)
  t1=$(date +%s)
  if [ "$n" -gt 0 ] && [ "$unzip_fail" -eq 0 ] && [ "$left_zip" -eq 0 ]; then
    touch "raw/images/$k/.done"; n_ok=$((n_ok + 1))
    sum_gb=$(fcalc "$sum_gb + $sz"); sum_sec=$((sum_sec + t1 - t0))
    log "$k 끝: ${n}장, $(( (t1 - t0) / 60 ))분 (이번 실행 누적 ${sum_gb}GB / $((sum_sec / 60))분 = $(awk -v g="$sum_gb" -v s="$sum_sec" 'BEGIN{printf "%.1f", g*3600/s}')GB/h)"
  else
    log "[확인 필요] $k: PNG ${n}장, 압축 해제 실패 ${unzip_fail}, 남은 zip·조각 ${left_zip}개 → .done 안 만듦"
    [ "$(date +%s)" -lt "$hs_s" ] || { stop_reason="강제 종료 시각"; break; }
  fi
done
log "다운로드 끝: 계획 $(echo $keys | wc -w)개 중 .done $n_ok개${stop_reason:+ (멈춘 이유: $stop_reason)}"
exit 0
