# train/ — 학습·평가·비교 (신승훈)

데이터 준비(`data/`)가 끝난 뒤 YOLO26s를 학습하고, 같은 규칙으로 채점하고, 모델끼리 비교하는 코드입니다.
모델 가중치, 예측 파일, 사례 이미지는 저장소에 없습니다(공유 구글 드라이브에 있음).

- 스크립트는 **프로젝트 폴더(이 저장소의 루트)에서** 실행합니다. `common.py`는 `data/`에 있고, train/의 스크립트가 알아서 찾습니다.
- venv 전용입니다: `unset PYTHONPATH; source .venv/bin/activate`. 환경은 Python 3.10, torch 2.14 + CUDA 13.0, ultralytics 8.4.207입니다.
  (ROS 2가 깔린 PC에서는 PYTHONPATH가 섞여 들어오므로 `unset PYTHONPATH`와 `python -I`를 씁니다.)

## 스크립트

| 스크립트 | 하는 일 | 입력 → 출력 |
|---|---|---|
| `06_train.py` | Ultralytics 학습. 학습 전에 학습 목록에 테스트·검증 이미지가 섞였는지 검사합니다. `--trial`은 1 epoch, 학습 목록 10%로 epoch당 시간을 추정합니다. 주요 인자: `--data --exp --model --imgsz --epochs --batch --seed --name` | data yaml → `work/runs/<name>/` (weights/best.pt, results.csv, args.yaml, experiment.json) |
| `07_eval.py` | 평가. 예측은 Ultralytics 검증기를 한 번 돌려 `predictions.npz`에 저장하고, 채점은 저장한 예측으로 CPU에서 합니다. 전체·시간대·날씨·도로·크기·종류별 AP·Recall(그룹 부트스트랩 95% 구간)·Precision, 놓친 정답 목록을 냅니다. `--image-root`(B2 보정 이미지), `--list`, `--allow-test`(테스트에 필요), `--name` | best.pt, 목록 → `work/reports/eval_<name>/` (metrics.md·csv, eval_info.json, gt_det.npz) |
| `09_compare.py --a X --b Y` | 07 결과 두 개 비교: 행마다 차이(%p), Recall 차이는 그룹을 짝지은 부트스트랩 95% 구간 | → `work/reports/compare_X_vs_Y/` |
| `13_compare_runs.py` | 07 결과 여러 개를 한 표로: 크기별(전체·S·XS·M·L) Recall·AP50, B1 대비 차이 구간, 그룹 1개를 뺀 민감도 표, 팀 목표 판정 ①②③. 먼저 다시 채점한 값이 각 metrics.csv와 같은지 확인합니다 | → `work/reports/compare3_<name>/` |
| `20_seed_compare.py` | seed 반복 비교: `--model B1 <eval…> --model 제안v1 <eval…> --seed-labels lab_s0 lab_s1 home_s0 home_s1`. run별·평균 값, 같은 PC·같은 seed끼리 짝지은 차이, 평균 차이 구간, 판정 ①②③. `--crosscheck`는 13 결과와 같은지 대조합니다 | → `work/reports/seeds_<name>/` |
| `22_results_table.py` | 발표용 결과표와 그림(`--model "이름=exp1,exp2"`, `--pc-base lab=b1 --pc-base home=b1_home`, `--crosscheck`, `--crosscheck-seeds`) | → `<out>/tables/`, `<out>/figures/` (= `results/`) |
| `18_zerodce_test.py` | B2 테스트 보정본. 팀 코드 `demo/prepare_zero_dce_b2.py`를 그대로 불러 씁니다(`--code`, `--code-sha256`). 리사이즈 없이 원본 이름 PNG로 저장합니다 | 테스트 목록 → `work/b2_test_zerodce/` |
| `check_seed_run.py` | seed 반복 run 확인(읽기만): seed 0 run의 학습 명령 재현(`--stage cmd`), 라벨 캐시가 그대로인지(`caches`), 학습 시작·끝에 args.yaml이 seed·name·save_dir만 다른지(`start`, `final`) | → JSON |

### 이어서 실행하는 sh (tmux에서 실행. 로그 끝 줄이 `..._DONE` 또는 `..._FAILED`)

| sh | 순서 |
|---|---|
| `b3_train_eval.sh` | B3 학습 → 07 `b3_val` → 09 (b1 vs b3) |
| `pilot_v0_train_eval.sh` | 합성 v0 확인(data/12) → 파일럿 학습 → 07 → 09 → 13 |
| `proposal_v1_train_eval.sh` | 제안 v1 학습 → 07 → 09 → 13. 환경변수 `SYNTH_DIR TAG EXP LABEL`로 요소별 학습에도 씁니다(파일 머리 주석 참고) |
| `test_eval_1205.sh` | 테스트 최종 채점: GPU·신뢰도 0.21·테스트 목록 해시 확인 → 지문 저장 → 집 PC run 확인 → 07 테스트(모든 모델) → 13 → 지문 대조 |
| `v2_eval_1205.sh` | 합성 v2(집 PC 학습) 확인 → 07 검증·테스트 → 13 |
| `seed_rep_1206.sh` | 연구실 seed 1 반복(B1 → 제안 v1, `check_seed_run` start·final) → 07 검증·테스트 → 13 → 20 |
| `home_eval_1208.sh` | 집 PC seed run 확인(설정이 연구실 같은 seed run과 같은지) → `work/runs/`로 복사 → 07 → 13 → 20(4회 평균) |
| `results_1208.sh` | 22로 최종 결과표·그림(`results/`) 만들기 |

`DRYRUN=1`을 붙이면 확인만 하고 실행할 명령을 보여 줍니다(지원하는 sh만, 머리 주석 참고). 다시 실행하면 끝난 단계는 건너뛰고 이어서 진행합니다.

## 학습 설정 (모든 모델 같음)

- YOLO26s(COCO 사전학습 `yolo26s.pt`), **입력 1280**, **50 epoch**, **batch 3**, seed 0(반복은 1), optimizer auto(MuSGD lr 0.01), AMP, deterministic.
- 학습 중 검증은 `val_monitor`(3,158장, 검증 분할 일부)로 고정합니다. early stopping은 끕니다(`patience=0`). 모든 모델이 같은 epoch 수로 학습합니다.
- batch 3은 시험 학습(`--trial`, AutoBatch 0.7, RTX 4060 Ti 8GB)에서 나온 값입니다. 정수로 고정해 모든 모델과 두 PC에서 같게 씁니다.
- 학습 데이터만 다릅니다: B1 21,053장, B3·파일럿·제안·요소별·v2는 B1 + 합성 2,000장(23,053장).
- 모델별 대표 설정: [`configs/`](configs/) (`args_<모델>.yaml`, Ultralytics가 저장한 args.yaml에서 경로만 `work/…` 상대 경로로 바꿈)

```bash
# 예: B1 (연구실 PC, seed 0)
python train/06_train.py --data work/yolo/data_b1.yaml --exp b1 --model yolo26s.pt --imgsz 1280 --epochs 50 --batch 3 \
  --workers 8 --device 0 --seed 0 --fraction 1.0 --name b1_yolo26s_img1280_e50
# 제안 v1: --data work/synth_v1/data_synth_v1.yaml --exp proposal_v1 --name proposal_v1_yolo26s_img1280_e50
```

### 연구실 PC와 집 PC

| | 연구실 PC (lab) | 집 PC (home) |
|---|---|---|
| GPU | RTX 4060 Ti 8GB | RTX 5070 Ti |
| 학습한 run | B1·제안 v1(seed 0·1), B3, 파일럿 v0 | B1·제안 v1(seed 0·1), 요소별 3종, v2 |
| 평가 | 모든 run의 07·13·20·22 (평가는 연구실 PC 한 곳에서만) | 평가 안 함 |

집 PC 학습 방법:
1. 연구실의 `work/yolo`(목록·라벨·링크), 해당 합성 폴더(`work/synth_*`), `work/weights/yolo26s.pt`를 같은 폴더 구조로 복사합니다. 링크는 `rsync -a`로 보존합니다.
2. 연구실과 **같은 06 인자**로 학습합니다. `--name`만 `_home`을 붙여 바꿉니다(예: `b1_home_yolo26s_img1280_e50`, `proposal_v1_home_s1_yolo26s_img1280_e50`).
3. run 폴더를 연구실로 가져오면 `home_eval_1208.sh`가 다음을 확인한 뒤 채점합니다: done·50 epoch·batch 3, 학습 목록 해시, data yaml sha1, val_monitor, 사전학습 sha1, args.yaml이 경로 말고는 name·save_dir만 다른지.

## seed 반복 학습 (2 PC × 2 seed)

연구실 제안 v1의 테스트 소형 Recall은 B1보다 +3.62%p 높았습니다. 그런데 같은 레시피를 집 PC에서 다시 학습하자 연구실 결과와 −2.18%p 차이가 났습니다.
그래서 B1과 제안 v1을 **연구실 seed 0·1, 집 PC seed 0·1로 각각 4번** 학습했습니다.

- 비교는 **같은 PC·같은 seed끼리** 짝지어 합니다(lab_s0, lab_s1, home_s0, home_s1). 최종 값은 4회 평균입니다.
- 반복 run은 args.yaml 기준으로 **seed·name·save_dir만 다릅니다** (`check_seed_run.py`가 학습 시작과 끝에 확인). 표는 [`configs/runs.md`](configs/runs.md)에 있습니다.
- B1·제안 v1을 제외한 모델은 1회만 학습했습니다. 그 모델들의 B1 대비 차이는 같은 PC의 B1 seed 0과 비교합니다(연구실: B2·B3·파일럿 → B1 lab s0, 집: 요소별·v2 → B1 home s0).

## 평가 기준 (모든 모델 같음)

- 예측: **입력 1280**, conf 0.001, NMS IoU 0.7, 최대 300개, FP16. Ultralytics 검증기의 전처리를 그대로 씁니다.
- Recall·Precision: **고정 신뢰도 0.21** 이상인 예측을 IoU 0.5로 매칭합니다. 0.21은 처음 B1의 val_monitor에서 F1이 가장 높은 값으로 한 번 정했습니다(`work/reports/eval_config.json`).
  다른 모델에서는 **`--fit-conf`를 쓰지 않습니다**(모델마다 신뢰도를 다시 맞추지 않음).
- AP50·AP50-95: IoU 0.50~0.95, 101점 보간(Ultralytics 8.4와 같은 식, `07` 안에 따로 구현). 크기 S·M·L은 COCO 방식입니다.
- 95% 구간: 차량+촬영일 그룹 단위 부트스트랩 2,000번. 차이는 같은 그룹을 짝지어 뽑습니다(09·13·20·22에서 시드 같음).
- **테스트셋은 최종 판정 때 한 번에 채점했습니다**(12/5 `test_eval_1205.sh`, 이후 추가된 run도 같은 목록·같은 기준). 테스트는 60,489장, 정답 116,062개, 16그룹입니다.
  테스트 결과를 보고 학습이나 신뢰도를 바꾸지 않았습니다. 테스트 목록은 `--allow-test`가 있어야 07이 받습니다.
- 그룹 한 개에 소형이 몰려 있어서(테스트 V0F_20201230 69%, 검증 V1F_20201228 66%) 그 그룹을 뺀 표도 같이 냅니다.

```bash
python train/07_eval.py --model work/runs/<run>/weights/best.pt --name <exp>_val                               # 검증
python train/07_eval.py --model work/runs/<run>/weights/best.pt --list work/yolo/test.txt --allow-test --name <exp>_test   # 테스트
python train/07_eval.py --model work/runs/b1_yolo26s_img1280_e50/weights/best.pt --list work/yolo/test.txt --allow-test \
  --image-root work/b2_test_zerodce --name b2_test                                                             # B2
```

07 결과 폴더 `work/reports/eval_<name>/`에는 `metrics.md·csv`(조건·크기·종류별), `eval_info.json`(설정·신뢰도·대조), `gt_det.npz`(정답별 찾음 여부, 09·13이 씀)가 생깁니다.
같은 명령을 다시 실행하면 저장한 예측으로 채점만 다시 합니다(GPU 안 씀).

## 결과 ([`results/`](results/))

`results_1208.sh`(22)가 만든 12/8 최종 표입니다. 사례 이미지는 넣지 않았습니다.

| 파일 | 내용 |
|---|---|
| `results/tables/results_{val,test,test_wo_V0F_20201230}.{md,csv,png}` | 모델별 S·M·L Recall, mAP50, S AP50, Precision, B1 대비 소형 Recall 차이 [95% 구간], 판정 ①②③ |
| `results/tables/results_runs.csv` | run별 값(seed, PC, GPU, 가중치 sha1) |
| `results/seeds/seeds_{val,test}_lab_home.{md,csv}` | B1·제안 v1 4회: run별·평균, 같은 PC·같은 seed 짝 차이 |
| `results/figures/test_small_recall.png` | 테스트 소형 Recall 그림 |
| `results/results_info.json` | 22 실행 설정 |

팀 목표 (B1 대비, 반올림 안 한 값으로 판정): ① 소형 Recall +5%p 이상 ② 중형·대형 Recall 감소 각각 2%p 이내 ③ 소형 AP50 +3%p 이상.
요약은 루트 README의 '최종 결과'에 있습니다.
