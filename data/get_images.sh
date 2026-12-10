#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # 프로젝트 폴더 (data/ 의 상위)
AIHUBSHELL="$(realpath -m "${AIHUBSHELL:-./aihubshell}")"   # AI Hub 다운로드 도구 (저장소에 없음, 따로 받기)
[ -z "$AIHUB_KEY" ] && { echo "AIHUB_KEY가 비어 있습니다. export AIHUB_KEY='키' 후 다시 실행"; exit 1; }
for k in $(cat work/meta/image_keys.txt); do
  [ -f raw/images/$k/.done ] && { echo "[건너뜀] $k"; continue; }
  mkdir -p raw/images/$k
  echo "[$(date +%H:%M)] $k 받는 중"
  (cd raw/images/$k && "$AIHUBSHELL" -mode d -datasetkey 178 -filekey $k -aihubapikey "$AIHUB_KEY")
  for pass in 1 2; do
    find raw/images/$k -name "*.zip" -print0 | while IFS= read -r -d '' z; do unzip -q -o "$z" -d "${z%.zip}" && rm "$z"; done
  done
  n=$(find raw/images/$k -name "*.png" | wc -l)
  if [ "$n" -gt 0 ]; then touch raw/images/$k/.done; echo "[$(date +%H:%M)] $k 끝: ${n}장"; else echo "[확인 필요] $k: PNG 0장"; fi
done
echo "전체 끝"
