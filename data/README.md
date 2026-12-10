# data/ — 데이터 전처리 (신승훈)

AI Hub「도로장애물/표면 인지 영상(수도권 외)」(dataSetSn=178)의 `1.TOA`(박스 라벨)로 학습·검증·테스트 데이터를 만드는 코드입니다.
이미지·라벨 JSON·박스 좌표 CSV는 저장소에 없습니다(AI Hub 이용 약관). 각자 AI Hub에서 받아야 합니다.

- 이 폴더에서 `extract_night_val.py`, `prepare_night_eval.py`는 이준혁 담당입니다(야간 평가 준비용).
- 스크립트는 **프로젝트 폴더(이 저장소의 루트)에서** 실행합니다. 결과는 `work/`에 쓰이고, 위치는 환경변수 `DEBRIS_WORK`로 바꿀 수 있습니다.
- `00`~`03`, `05`, `16`, `17`은 표준 라이브러리만 씁니다. `04`(PNG 그림), `11`, `12`는 `.venv`가 필요합니다(`requirements.txt`, ultralytics 8.4 이상).

## 폴더 구성

```
raw/labels/<filekey>/...json    AI Hub 라벨 (이미지당 JSON 1개, 1280×720)
raw/images/<filekey>/...png     AI Hub 이미지 (묶음마다 다 풀면 .done 파일이 생김)
work/meta/   images.csv, objects.csv (01)
work/splits/ train/val/test.txt, groups.csv, b1_train.txt, val_monitor.txt (02, 03)
work/yolo/   YOLO 링크·라벨·목록·data_b1.yaml (05, 17)
work/b3/     B3 데이터 (11)
work/synth_<tag>/  합성 묶음 확인 결과와 학습 재료 (12)
```

## 실행 순서

| 순서 | 스크립트 | 하는 일 | 입력 → 출력 |
|---|---|---|---|
| 1 | `get_images.sh` | AI Hub 묶음을 받아 풀기. 환경변수 `AIHUB_KEY`(본인 키)와 `AIHUBSHELL`(aihubshell 경로, 기본 `./aihubshell`)이 필요합니다 | `work/meta/image_keys.txt` → `raw/images/<filekey>/` |
| 2 | `00_inspect.py --raw raw` | 폴더 구조, 라벨 형식, 클래스, 파일명 파싱을 점검 | raw → `work/meta/inspect_report.txt` |
| 3 | `01_build_index.py --raw raw` | 이미지·객체 메타데이터를 만듦(`has_image` = 이미지를 받았는지) | raw → `work/meta/images.csv`, `objects.csv`, `classes.csv` |
| (3b) | `01b_pick_image_zips.py` | 받을 이미지 묶음을 고름(드문 날씨·시간대 우선). 1보다 먼저 실행 | 라벨, `aihub_178_toa_files.csv` → `work/meta/image_keys.txt` |
| 4 | `02_split.py --include-missing` | **차량+촬영일 그룹 단위**로 분할. `groups.csv`가 있으면 그 분할을 그대로 복원 | images.csv → `work/splits/{train,val,test}.txt`, `groups.csv`, `split_info.json` |
| 5 | `03_b1_subset.py --n 20000` | B1 학습셋(아래 설명)과 학습 중 검증용 목록 | splits → `b1_train.txt`, `val_monitor.txt` |
| 6 | `04_stats.py` | 날씨×시간대, 종류×시간대, 크기×시간대 집계 | → `work/reports/stats.md`, 히트맵 PNG |
| 7 | `05_make_yolo.py` | 이미지를 받은 행을 분할별 심볼릭 링크와 YOLO 라벨(클래스 0, 배경은 빈 파일)로 바꿈. 분할 기록과 안 맞으면 멈춤 | → `work/yolo/` (images/, labels/, 목록, `data_b1.yaml`) |
| 8 | `11_make_b3.py` | B3 데이터: B1 낙하물 이미지 2,000장을 통째로 줄여(s 0.25~0.75, 줄인 뒤 √(w·h) 16~32px) 1280×720 회색 바탕에 놓음. `--check`는 확인만 | b1_train → `work/b3/` (`data_b3.yaml`) |
| 9 | `12_check_synth.py --tag v1 ...` | 김수민 합성 묶음을 확인하고 학습 재료를 만듦: ★1 그림·라벨 짝과 형식, ★2 배경·객체 원본이 b1_train 안에 있고 검증·테스트는 0장, ★3 원래 박스가 남아 있는지. ★가 하나라도 실패하면 재료를 만들지 않음 | 합성 zip 푼 폴더 → `work/synth_<tag>/` (`data_synth_<tag>.yaml`) |
| 10 | `16_pick_test_zips.py --top N` | 테스트 이미지를 늘릴 묶음 순서(테스트 소형 객체·그룹 수 기준) | → `work/meta/image_keys_test.txt` |
| 11 | `get_test_images.sh` | 테스트 묶음 받기(마감 시각·디스크 검사, `DRYRUN=1`은 예상 시각만 출력) | → `raw/images/<filekey>/` |
| 12 | `17_add_test_images.py` | 받은 테스트 이미지를 테스트 링크·라벨·목록에 추가. 분할·학습/검증 목록은 건드리지 않음(`--dry-run` 있음) | → `work/yolo/test.txt` |
| - | `test_prep_1204.sh` | 11 → 12 → 보호 확인 → `train/18_zerodce_test.py`(B2 보정본) → 보호 확인을 이어서 실행 | |
| - | `check_protected.py`, `check_unchanged.py` | 분할·목록·캐시·run 폴더의 지문을 `--save`로 저장하고 `--compare`로 대조(바뀐 파일이 없는지 확인) | |

**주의**: `01`을 다시 돌리면 `images.csv`의 split 열이 비워집니다. 그래서 `01` 다음에는 항상 `02_split.py --include-missing`을 실행합니다.
테스트 이미지를 추가로 받은 뒤에는 `01`·`05`를 다시 돌리지 않고 `17`만 씁니다(05는 test.txt를 다시 씁니다).

## 결정 사항

- **클래스**: 낙하물 5종(상자, 라바콘, 공사표지판, 쓰레기, 암석)을 YOLO 클래스 0 하나로 합칩니다. 종류는 `objects.csv`의 `cls`에 남겨 종류별 Recall도 따로 봅니다.
- **분할** (`splits/groups.csv`, `splits/split_info.json`): 242개 그룹(차량+촬영일)을 학습 210 / 검증 15 / 테스트 17개로 나눴습니다(seed 42).
  같은 그룹의 프레임이 학습과 평가에 동시에 들어가지 않게 하기 위해서입니다. 테스트 목록 해시는 `bf27d811b97c`입니다.
  `groups.csv`의 열은 `group_id, split, stratum(날씨-시간대), n_images, n_debris_images`입니다. 같은 분할을 만들려면 이 파일을 `work/splits/`에 두고 `02 --include-missing`을 실행합니다.
- **테스트셋은 고정되어 있습니다. 학습과 합성(배경 포함)에는 쓰지 않습니다.**
- **B1 학습셋** (`03`): 학습 분할에서 이미지를 받은 것 중 날씨×시간대 칸별로 물 채우기 방식으로 2만 장을 배분하고(적은 칸은 전부), 배경을 5% 더합니다(21,053장).
  칸 안에서는 그룹 → 클립(차량+촬영일+촬영시각+카메라 = 영상 1개) → 프레임 순으로 고르게 뽑습니다. B3와 합성 모델도 이 집합 위에 합성 2,000장을 더합니다.
- **크기 구간**: COCO 기준(원본 해상도 면적)으로 S < 32² ≤ M < 96² ≤ L입니다. 실패 분석에서는 XS(< 16²)도 봅니다.
- 파일명 형식: (차량)\_(영상장치)\_(번호)\_(날짜)\_(시각)\_(비식별)\_(카메라)\_(지역)\_(날씨)\_(도로)\_(시간대)\_(프레임).png
