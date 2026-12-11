# RDD 객체 중심 합성 v1 검토본

Colab에서 Google Drive를 마운트한 뒤 이 폴더의 파일 세 개를 같은 디렉터리에 두고 실행합니다. Colab의 기본 OpenCV, NumPy, PyTorch, Transformers가 필요하며, 기존 v0에서 사용한 SegFormer 모델을 처음 로드할 때 모델 다운로드가 필요할 수 있습니다.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
python run.py --project-root "/path/to/rdd-project"
```

공유 드라이브가 `/content/drive/Shareddrives`에 마운트되면 실제 프로젝트 경로를 `--project-root`로 지정합니다. Colab 로컬 디스크에 기존 `for_sumin.zip` 복사본이 있으면 `--source-zip`을 지정할 수 있습니다. 별도 학습 라벨 ZIP이 있으면 `--train-labels-zip`으로 지정합니다. 기본 실행은 원본 ZIP에서 확인 가능한 B1 라벨만 집계하며, 전체 B1 학습셋을 대표한다고 가정하지 않습니다. 참조 외관 통계는 원본 ZIP에서 실제 이미지를 읽을 수 있는 학습 표본에 한정하며, 사용 가능한 라벨 범위와 측정 정의는 설정에 기록됩니다.

XS/S 각 한 장의 내부 smoke test가 통과하면 별도 배경에서 검토용 결과 20장을 생성합니다. B안 스케줄은 XS 3, S 11, M 5, L 1이며 크기 그룹은 최종 라벨의 픽셀 박스 면적으로 확인합니다. 검수 비교 이미지는 왼쪽부터 원본 배경, 동일 배치에서 외관 보정 전, 외관 보정 후입니다. 검증·테스트 목록은 출처 중복을 검사할 때만 읽습니다. 원근 보정 승인 플래그는 false입니다.

결과는 `synth/production/v1_sample20_20261201` 및 같은 이름의 ZIP으로 저장됩니다. 기존 폴더가 있으면 고유한 이름을 사용합니다. 실행 실패 시 로그와 부분 결과를 보존하며, 재실행은 새 폴더에서 고정 시드로 시작합니다. 중간 산출물 채택을 통한 재개는 지원하지 않습니다. 기본 실행은 20장 검토본을 생성합니다.

## 합성 v1 학습용 2,000장

`python run.py --production --project-root "<RDD 프로젝트 경로>"`로 생성합니다. ZIP의 images 및 labels는 이름으로 대응합니다. 이미지 형식은 JPEG 품질 92이며 검수용 중복 이미지는 저장하지 않습니다. 검증한 학습 배경이 부족한 경우 동일 배경을 최대 세 번 사용하며 동일 배경·객체 조합은 반복하지 않습니다. object_manifest.csv에 원본 ZIP 항목, 배치 좌표, 크기, 외관 강도와 센서 노이즈 시드를 기록합니다. 색 맞춤과 블러는 난수를 사용하지 않습니다.

## 합성 v1 재현 절차

### 입력 자산

팀 데이터 루트 아래 다음 자산을 준비합니다.

- `synth/b1_splits_for_sumin.zip` 및 `synth/corner_cases_for_sumin.zip`
- `synth/for_sumin.zip`의 원본 이미지와 라벨
- `synth/object_bank_v1/objects/`의 RGBA PNG와 `training_pools/*/training_object_pool_manifest.csv` 한 개
- `synth/runtime_checkpoints/stepv02_pilot_*/V0_BACKGROUND_PLAN.csv` 한 개

### 새 Python 환경에서 실행

저장소 루트에서 실행합니다. 기본 시드는 42입니다.

```bash
python -m pip install numpy opencv-python-headless torch transformers pillow
python synth/v1/run.py --project-root "<팀 데이터 루트>"
python -m zipfile -t "<검토본 ZIP>"
python synth/v1/run.py --project-root "<팀 데이터 루트>" --production
python synth/v1/variants.py "<생성한 v1 ZIP>" "<팀 데이터 루트>"
```

기본 실행은 XS/S 스모크 테스트와 20장 검토본을 생성합니다. QC 요약에서 출처, 라벨 보존, 크기별 수량을 확인합니다. 요소별 실행은 v1의 배치와 시드를 그대로 쓰고 색 맞춤, 센서 노이즈, 가우시안 블러를 각각 하나씩 끈 ZIP을 생성합니다. 기존 결과와 바이트 단위 비교를 하려면 기록된 SegFormer 리비전, 장치, Python 패키지 버전과 JPEG 인코더를 대조합니다.

실험표에서 B2는 Zero-DCE이고, 합성 학습 실험은 합성 v1 또는 제안으로 표기합니다.

### 합성 v2 밝기 비교

`no_sensor_noise` ZIP을 대조군으로 사용합니다. XS/S 객체의 밝기만 조정하며 JPEG 품질 92, 배치 및 라벨을 재사용합니다. 전체 패키지 생성 전에 같은 명령에 `--limit 2`를 붙여 별도 스모크 ZIP으로 검증할 수 있습니다.

```bash
python synth/v1/run_v2_brightness.py "<팀 데이터 루트>" "<v1 ZIP>" "<no_sensor_noise ZIP>" "<새 v2 ZIP 경로>"
python -m zipfile -t "<새 v2 ZIP 경로>"
```

`variant_config.json`에 JPEG 디코딩 후의 부호 있는 밝기 차와 오프셋을 기록합니다. 목표는 +7.7이며 오프셋은 ±48로 제한합니다.
