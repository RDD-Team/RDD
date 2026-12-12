# RoadSight 객체 중심 합성

| 실험 | 입력 |
| --- | --- |
| B2 | B1 모델 추론 전 Zero-DCE 보정 |
| 합성 v0 | 객체 중심 합성 기준 데이터 |
| 제안 · 합성 v1 | B1 원본과 원근·외관을 보정한 객체 중심 합성 데이터 |

## 실행

Python 3.11 이상 환경에 NumPy, OpenCV, PyTorch, Transformers를 설치합니다. 도로 마스크 추론에 SegFormer Cityscapes 가중치가 필요합니다. 이 소스는 Colab 체크포인트의 함수 복원 없이 실행됩니다. 팀 공유 자료에 대한 접근 권한은 별도로 필요합니다.

```bash
python synth/v1/run.py --project-root /path/to/rdd-project
python synth/v1/run.py --project-root /path/to/rdd-project --production
python synth/v1/variants.py /path/to/synthesis_v1_train_2000_<id>.zip /path/to/rdd-project
```

프로젝트 루트의 `synth/`에는 팀 배포본의 `for_sumin.zip`, `b1_splits_for_sumin.zip`, `corner_cases_for_sumin.zip`, 승인된 `object_bank_v1/`과 `runtime_checkpoints/stepv02_pilot_*/V0_BACKGROUND_PLAN.csv`가 필요합니다. 전체 B1 라벨이 별도 ZIP에 있으면 `--train-labels-zip`을 지정합니다. 생성 코드와 결과의 설정·해시를 함께 보관합니다. 요소별 실행은 기준 이미지 재현 해시를 검증하므로 본편과 같은 환경에서 실행합니다.

[패키징 명칭 정정](reports/packaging-names.md)

## 실험 노트북

[SAM 추출·객체 뱅크 구축·합성 v0 노트북](notebooks/README.md)과 [객체 뱅크 검수 집계](reports/object_bank_v1/README.md)를 참고합니다.
