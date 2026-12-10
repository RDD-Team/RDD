#!/usr/bin/env bash
# 12/8 최종 결과표·그림 묶음 (이준혁 전달용): B1·제안 v1 = 4회 평균(연구실·집 PC × seed 0·1), 나머지 모델 = 1회 학습 그대로
#   22 표·그림 (나머지 모델의 B1 대비 차이·판정은 같은 PC 의 B1 seed 0 기준, --pc-base) → 12/6 전후 사례 그대로 복사 →
#   20 seed 표 복사 → README → zip → 기존 파일 그대로인지 확인
# - CPU 만 (모델·GPU 안 씀). work/reports/eval_*·seeds_*·compare3_* 를 읽기만 함. 몇 분
# - 먼저 train/home_eval_1208.sh 가 끝나 있어야 함 (로그 끝 줄 HOME_EVAL_DONE)
# - 결과는 work/ 밖: share/results_1208/ (OUT 으로 바꿈). 이미 있으면 덮어쓰지 않고 멈춤
# - 전후 사례(23)는 다시 만들지 않음: share/results_1206/cases/ 를 그대로 복사 (연구실 seed 0 B1 vs 제안 v1 기준)
# 사용: bash train/results_1208.sh          (끝 줄 RESULTS_1208_DONE / RESULTS_1208_CHECK / RESULTS_1208_FAILED)
set -euo pipefail
PROJ=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$PROJ"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=""
PY="$PROJ/.venv/bin/python"
WORK=$(realpath -m "${DEBRIS_WORK:-$PROJ/work}")
OUT=$(realpath -m "${OUT:-$PROJ/share/results_1208}")
NAME=${NAME:-for_junhyeok_1208}
CASES_FROM=$(realpath -m "${CASES_FROM:-$PROJ/share/results_1206/cases}")
HOME_LOG="$WORK/reports/home_eval_1208.log"
case "$OUT/" in
  "$WORK/"*|"$PROJ/raw/"*) echo "[중단] OUT=$OUT 이 work/·raw/ 안입니다"; exit 1 ;;
esac
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "[중단] $OUT 이 이미 있습니다 (덮어쓰지 않음). 다른 OUT 을 주거나 직접 옮기세요"; exit 1
fi
last=$(grep -a . "$HOME_LOG" 2>/dev/null | tail -1 || true)
case "$last" in *HOME_EVAL_DONE*) ;; *) echo "[중단] 집 run 채점(home_eval_1208.sh) 이 끝나지 않았습니다: $last"; exit 1 ;; esac
[ -f "$CASES_FROM/cases_info.json" ] || { echo "[중단] 12/6 사례가 없습니다: $CASES_FROM"; exit 1; }
mkdir -p "$OUT/meta"
LOG="$OUT/meta/results_1208.log"
exec > >(tee -a "$LOG") 2>&1
ts() { date '+%m/%d %H:%M:%S'; }
trap 'echo "[$(ts)] RESULTS_1208_FAILED (줄 $LINENO)"' ERR
touch "$OUT/meta/start_marker"
echo "[$(ts)] 시작: OUT=$OUT, 묶음 $NAME.zip, 작업 폴더 $WORK (읽기만), 사례 $CASES_FROM (복사만)"

# 0) 확인 -------------------------------------------------------------------------------------------
[ -x "$PY" ] || { echo "[중단] $PY 없음"; exit 1; }
CONF=$("$PY" -I -B -c "import json,sys; print(json.load(open(sys.argv[1]))['conf'])" "$WORK/reports/eval_config.json")
[ "$CONF" = "0.21" ] || { echo "[중단] eval_config conf=$CONF (0.21 이어야 함)"; exit 1; }
echo "[확인] 고정 신뢰도 $CONF, GPU 안 씀 (CUDA_VISIBLE_DEVICES=''), 집 run 채점 끝: ${last:0:40}…"
python3 data/check_unchanged.py --save "$OUT/meta/before_manifest.tsv.gz"

# 1) 표·그림 ---------------------------------------------------------------------------------------
echo "[$(ts)] 22 결과표·그림"
"$PY" -I -B train/22_results_table.py --work "$WORK" --out "$OUT" \
  --model "B1=b1,b1_s1,b1_home,b1_home_s1" \
  --model "B2 (Zero-DCE)=b2" \
  --model "B3 (image downscale)=b3" \
  --model "Pilot v0=pilot_v0" \
  --model "Proposal v1=proposal_v1,proposal_v1_s1,proposal_v1_home,proposal_v1_home_s1" \
  --model "Abl. no color matching=abl_no_color_matching" \
  --model "Abl. no blur=abl_no_gaussian_blur" \
  --model "Abl. no sensor noise=abl_no_sensor_noise" \
  --model "v2 (brightness match)=v2" \
  --pc-base lab=b1 --pc-base home=b1_home \
  --note "B1 and Proposal v1: mean of 4 runs (2 PCs × 2 seeds); other models: single run" \
  --note-ko "B1·제안 v1: 4회 평균(2 PC × 2 seed), 나머지: 1회 학습" \
  --note-ko "나머지 모델의 B1 대비 차이·판정은 같은 PC 에서 학습한 B1 seed 0 기준 (연구실: B2·B3·Pilot v0 → B1 lab s0, 집: Abl 3종·v2 → B1 home s0)" \
  --crosscheck "$WORK/reports/compare3_val_b1_all_v2" "$WORK/reports/compare3_test_b1_all_v2" \
               "$WORK/reports/compare3_val_home_b1base" "$WORK/reports/compare3_test_home_b1base" \
  --crosscheck-seeds "$WORK/reports/seeds_val_lab_home" "$WORK/reports/seeds_test_lab_home"

# 2) 사례 (12/6 그대로) · seed 표 ------------------------------------------------------------------
echo "[$(ts)] 전후 사례: 12/6 것을 그대로 복사 (23 다시 안 돌림)"
cp -a "$CASES_FROM" "$OUT/cases"
diff -r "$CASES_FROM" "$OUT/cases" && echo "[확인] cases/ = $CASES_FROM (파일 $(find "$OUT/cases" -type f | wc -l)개 같음)"
mkdir -p "$OUT/seeds"
for s in val test; do
  for f in seeds.md seeds.csv; do
    cp -p "$WORK/reports/seeds_${s}_lab_home/$f" "$OUT/seeds/seeds_${s}_lab_home.${f#seeds.}"
  done
done
echo "[확인] seeds/ = work/reports/seeds_{val,test}_lab_home 의 seeds.md·csv"

# 3) README ----------------------------------------------------------------------------------------
"$PY" -I -B - "$OUT" "$NAME" <<'PYEOF'
import csv, json, sys
from pathlib import Path
out, name = Path(sys.argv[1]), sys.argv[2]
info = json.loads((out / "results_info.json").read_text(encoding="utf-8"))
ci = json.loads((out / "cases" / "cases_info.json").read_text(encoding="utf-8"))
sj = {s: json.loads((Path(info["work"]) / "reports" / f"seeds_{s}_lab_home" / "seeds.json").read_text(encoding="utf-8"))
      for s in ("val", "test")}
sp = info["splits"]
def n(split, key):
    m = sp[split]["sets"][key]
    return f"이미지 {m['n_img']:,}장 · 정답 {m['n_gt']:,}개 (소형 {m['n_gt_by']['S']:,}) · 그룹 {m['n_groups']}개"
def pp(v):
    return f"{v * 100:+.2f}".replace("-", "−")
wo = [k for k in sp["test"]["sets"] if k.startswith("test_wo_")]
rows = {r["model"]: r for r in csv.DictReader(open(out / "tables" / "results_test.csv", encoding="utf-8"))}
b, p = rows["B1"], rows["Proposal v1"]
st = sj["test"]
same = [k for k in st["diffs"] if k.startswith("test:") and k.endswith(tuple(f" {s}" for s in st["seeds"]))]
pairs = " · ".join(f"{k.split(' ')[-1]} {pp(st['diffs'][k]['S']['d_recall'])}" for k in same)
dc = st["direction_count"]["test:S"]["recall"]
jm = st["judgments"]["test:평균"]
verd = " / ".join(f"{j['id']} {j['verdict']}" for j in jm)
summary = f"""테스트 요약 (B1·제안 v1 4회 평균, 고정 신뢰도 {info['conf']:g})
  소형 Recall  B1 {float(b['s_recall']):.4f} → 제안 v1 {float(p['s_recall']):.4f}  ({pp(float(p['d_s_recall']))}%p, 95% 구간 {pp(float(p['d_s_recall_lo']))}~{pp(float(p['d_s_recall_hi']))})
  소형 AP50    B1 {float(b['s_ap50']):.4f} → 제안 v1 {float(p['s_ap50']):.4f}  ({pp(float(p['d_s_ap50']))}%p)
  같은 PC·같은 seed 짝 제안 v1 − B1 소형 Recall: {pairs} %p  (+ {dc['pos']}개 · − {dc['neg']}개 / 4)
  팀 목표 (4회 평균): {verd}  (② 는 중형·대형 각각)
"""
refs = info["refs"]["test"]["test"]
lab_m = sorted({m for m, r in refs.items() if r["label"].endswith("lab s0")})
home_m = sorted({m for m, r in refs.items() if r["label"].endswith("home s0")})
txt = f"""{name} — 12/8 최종 결과표·그림 (B1·제안 v1 반복 학습 평균) (만든 때 {info['created']})

※ B1·제안 v1: 4회 평균(2 PC × 2 seed), 나머지: 1회 학습
   - 4회 = 연구실 PC(RTX 4060 Ti) seed 0·1 + 집 PC(RTX 5070 Ti) seed 0·1. 학습 데이터·설정(YOLO26s, imgsz 1280, 50 epoch, batch 3)이 같고 seed·PC 만 다름
   - 제안 v1 의 B1 대비 차이·판정 ①②③ = 제안 v1 4회 평균 vs B1 4회 평균
   - 나머지 모델(1회 학습)의 B1 대비 차이·판정 = 같은 PC 에서 학습한 B1 seed 0 기준 (표의 'B1 ref' 열)
       연구실 → B1 lab s0: {', '.join(lab_m)}   (B2 는 B1 연구실 seed 0 가중치 + Zero-DCE 보정 이미지)
       집     → B1 home s0: {', '.join(home_m)}
   - 12/6 표의 'Proposal v1 (home rerun)' 줄은 제안 v1 4회 평균 안의 '집 seed 0' 이라 따로 두지 않음
   - 12/6 묶음(for_junhyeok_1206)의 표·그림을 이것으로 바꿔 주세요. 나머지 모델 값은 12/6 과 같고, 집 PC 모델의 차이·판정만 기준이 바뀜

{summary}
tables/  (PNG = 발표용, md = 같은 표 + 설명, csv = 반올림 안 한 값)
  results_val.*      검증 전체 — {n('val', 'val')}
                     B2 는 검증용 Zero-DCE 보정 이미지가 없어 평가하지 않음 (not evaluated)
  results_test.*     테스트 전체 — {n('test', 'test')}  ← 최종 판정
""" + "".join(f"""  results_{k}.*
                     테스트에서 {k.replace('test_wo_', '')} 그룹을 뺀 것 (참고: 테스트 소형 정답의 {1 - sp['test']['sets'][k]['n_gt_by']['S'] / sp['test']['sets']['test']['n_gt_by']['S']:.0%}가 이 한 그룹) — {n('test', k)}
""" for k in wo) + f"""  results_runs.csv   run(seed)별 값 (B1·제안 v1 은 4줄씩)
seeds/   (20_seed_compare.py 결과, 한국어) 같은 PC·같은 seed 짝 제안 v1 − B1 차이 4개와 평균·방향(+ 몇 개),
         run 별 값·평균·최소~최대, 판정 ①②③ (seed 별·4회 평균)
  seeds_val_lab_home.md·csv    검증 (+ V1F_20201228 뺀 표)
  seeds_test_lab_home.md·csv   테스트 (+ V0F_20201230 뺀 표)
figures/test_small_recall.png
                     테스트 소형 Recall 막대 (B1·제안 v1 = 4회 평균, 점 = run 4개). 오차 막대 = 각 모델의 B1 기준 대비 차이의 95% 구간
                     (그룹 짝 부트스트랩)을 그 기준값 위에 그림, 짧은 회색 눈금 = 같은 PC 의 B1 seed 0.
                     실선 = B1 4회 평균, 점선 = 팀 목표 ① (B1 평균 + 5%p)
cases/   (12/6 것 그대로 — 다시 만들지 않음. 연구실 seed 0 의 B1 vs 제안 v1 테스트 예측 기준)
  improve_NN_<그룹>_<크기>_<종류>.png   개선 사례 — 소형 정답을 B1 은 놓치고 제안 v1 은 찾음 (그룹·종류가 서로 다름)
  counter_NN_<그룹>_<크기>_fp.png       반대 사례 — 제안 v1 만 낸 새 소형 오검출 (테스트 소형 오검출 {ci['small_fp'][0]:,} → {ci['small_fp'][1]:,}, {ci['small_fp'][1] - ci['small_fp'][0]:+,})
  counter_NN_<그룹>_<크기>_<종류>_missed.png  반대 사례 — B1 은 찾고 제안 v1 은 놓친 소형 정답
  cases.csv / cases.md                   사례마다 이미지·그룹·크기·B1/제안 v1 점수·IoU·고른 규칙
  originals/                             사례에 쓴 테스트 원본 이미지만 (그 밖의 테스트 이미지는 없음)

정의
- 크기: 원본 1280×720 에서 정답 박스 면적. 소형 S < 32² (그 안에서 XS < 16², S16 = 16²~32²), 중형 M 32²~96², 대형 L ≥ 96²
- 고정 신뢰도 {info['conf']:g} (B1 검증 F1 최대), IoU 0.5 이상으로 짝지음 (07_eval.py 와 같음). mAP50 = AP50 (클래스 1개)
- 팀 목표 (B1 대비, 반올림 안 한 값): ① 소형 Recall +5%p 이상 ② 중형·대형 Recall 감소 각각 2%p 이내 ③ 소형 AP50 +3%p 이상
- 4회 평균 모델의 값 = run 값의 평균(±표준편차), 차이의 95% 구간 = 정답마다 run 4개의 평균 검출로 같은 부트스트랩
- 구간은 평가 이미지(그룹) 표본의 흔들림만 담음. 학습의 흔들림은 seeds/ 의 run 별 값·짝 차이로 봄
- 사례 그림 글자는 영어. 정답 = 초록, B1 = 파랑, 제안 v1 = 분홍. 실선 = 점수 0.21 이상(검출로 셈), 점선 = 0.21 미만(안 셈)
"""
(out / "README.txt").write_text(txt, encoding="utf-8")
print(f"[README] {out / 'README.txt'}")
print(summary)
PYEOF

# 4) zip -------------------------------------------------------------------------------------------
echo "[$(ts)] 묶음 만들기"
"$PY" -I -B - "$OUT" "$NAME" <<'PYEOF'
import csv, sys, zipfile
from pathlib import Path
out, name = Path(sys.argv[1]), sys.argv[2]
items = [out / "README.txt"] + sorted(p for d in ("tables", "seeds", "figures", "cases") for p in (out / d).rglob("*") if p.is_file())
zp = out / f"{name}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in items:
        z.write(p, f"{name}/{p.relative_to(out)}")
# 확인: 테스트 원본은 사례에 쓴 것만, 사례 그림 수, 파일 수
with zipfile.ZipFile(zp) as z:
    names = z.namelist()
    bad = z.testzip()
rows = list(csv.DictReader(open(out / "cases" / "cases.csv", encoding="utf-8")))
want = {f"{name}/cases/originals/{r['image']}" for r in rows}
orig = {n for n in names if "/cases/originals/" in n}
assert bad is None, f"zip 손상: {bad}"
assert orig == want, f"원본 목록이 사례와 다름: {sorted(orig ^ want)}"
case_png = [n for n in names if n.startswith(f"{name}/cases/") and n.endswith(".png") and "/originals/" not in n]
assert len(case_png) == len(rows), (len(case_png), len(rows))
other_png = [n for n in names if n.endswith(".png") and not (n.startswith(f"{name}/tables/") or n.startswith(f"{name}/figures/")
             or n in case_png or n in orig)]
assert not other_png, other_png
print(f"[묶음] {zp} ({zp.stat().st_size / 1e6:.1f} MB, 파일 {len(names)}개: 사례 그림 {len(case_png)} · 테스트 원본 {len(orig)} "
      f"(모두 사례에 쓴 것) · 표 PNG {sum(n.startswith(f'{name}/tables/') and n.endswith('.png') for n in names)} · "
      f"그림 {sum(n.startswith(f'{name}/figures/') for n in names)} · seed 표 {sum(n.startswith(f'{name}/seeds/') for n in names)})")
PYEOF
unzip -l "$OUT/$NAME.zip" | tail -n +1

# 5) 기존 파일 그대로인지 ----------------------------------------------------------------------------
echo "[$(ts)] 기존 raw·work 지문 비교"
set +e
CMP=$(python3 data/check_unchanged.py --compare "$OUT/meta/before_manifest.tsv.gz" 2>&1)
set -e
echo "$CMP"
CH=$(echo "$CMP" | sed -n 's/.*바뀜 \([0-9,]*\) · 없어짐 \([0-9,]*\) · .*/\1 \2/p' | tr -d ',')
read -r NCH NMI <<<"${CH:-x x}"
if echo "$CMP" | grep -q '\[통과\]'; then NCH=0; NMI=0; fi
echo "[참고] 시작 뒤 work/ 에서 수정 시각이 바뀐 파일 (이 작업은 work/ 에 쓰지 않음):"
find work -newer "$OUT/meta/start_marker" -not -type d 2>/dev/null | awk -F/ '{print $1"/"$2"/"$3}' | sort | uniq -c | head -20 || true
if [ "$NCH" = "0" ] && [ "$NMI" = "0" ]; then
  echo "[통과] 기존 raw·work 파일 바뀜 0 · 없어짐 0"
  echo "[$(ts)] RESULTS_1208_DONE  $OUT/$NAME.zip"
else
  echo "[확인 필요] 바뀜 $NCH · 없어짐 $NMI — 위 목록을 사람이 확인"
  echo "[$(ts)] RESULTS_1208_CHECK  $OUT/$NAME.zip"
fi
