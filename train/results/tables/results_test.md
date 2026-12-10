# 결과표 — 테스트 전체 (2026-12-08 20:14)

- 이미지 60,489장 · 정답 116,062개 (소형 32,923 · 중형 61,815 · 대형 21,324) · 차량+촬영일 그룹 16개 · 고정 신뢰도 0.21
- 07 결과(12/5~12/8)를 다시 채점한 값 (모델은 다시 안 돌림). run 마다 07 metrics.csv 와 같은지 확인함
- 크기: 원본 1280×720 면적 기준 S < 32², M 32²~96², L ≥ 96². mAP50 = 전체 AP50 (클래스 1개). Precision 은 전체
- ΔS Recall: B1 대비 소형 Recall 차이(%p), [95% 구간] 은 차량+촬영일 그룹을 짝지은 부트스트랩 2,000번, * = 구간이 0 을 포함하지 않음
- 판정 ①②③ (B1 대비, 반올림 안 한 값): ① 소형 Recall +5%p 이상 · ② 중형·대형 Recall 감소 2%p 이내(각각) · ③ 소형 AP50 +3%p 이상. Borderline(경계) = 반올림 기준과 정확한 기준 사이. 괄호 안은 차이(%p)
- Runs: lab = 연구실 PC(RTX 4060 Ti), home = 집 PC(RTX 5070 Ti), s = 학습 seed. run 이 여럿이면 평균±표준편차
- **B1 ref** (ΔS Recall·판정 ①②③ 의 기준): run 이 여럿인 모델은 B1 평균, run 이 1개인 모델은 같은 PC 에서 학습한 B1 seed 0 (lab=b1, home=b1_home)
- **B1·제안 v1: 4회 평균(2 PC × 2 seed), 나머지: 1회 학습**
- **나머지 모델의 B1 대비 차이·판정은 같은 PC 에서 학습한 B1 seed 0 기준 (연구실: B2·B3·Pilot v0 → B1 lab s0, 집: Abl 3종·v2 → B1 home s0)**

| Model | Runs | S Recall | M Recall | L Recall | mAP50 | S AP50 | Precision | B1 ref (for Δ and ①②③) | ΔS Recall vs B1 [95% CI] (%p) | ① S Recall ≥ B1 + 5%p | ② M, L Recall drop ≤ 2%p | ③ S AP50 ≥ B1 + 3%p |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| B1 | 4 runs: lab s0,s1 · home s0,s1 | 0.344±0.021 | 0.883±0.002 | 0.945±0.001 | 0.785±0.003 | 0.377±0.011 | 0.698±0.009 | — | — (baseline) | baseline | baseline | baseline |
| B2 (Zero-DCE) | lab s0 | 0.309 | 0.857 | 0.916 | 0.777 | 0.362 | 0.716 | B1 lab s0 | −3.24 [−6.9, +4.4] | Fail (−3.24) | Fail (M −2.46, L −2.75) | Fail (−3.02) |
| B3 (image downscale) | lab s0 | 0.343 | 0.881 | 0.943 | 0.783 | 0.365 | 0.696 | B1 lab s0 | +0.08 [−1.6, +4.1] | Fail (+0.08) | Pass | Fail (−2.71) |
| Pilot v0 | lab s0 | 0.335 | 0.882 | 0.945 | 0.784 | 0.369 | 0.704 | B1 lab s0 | −0.72 [−2.4, +2.7] | Fail (−0.72) | Pass | Fail (−2.29) |
| Proposal v1 | 4 runs: lab s0,s1 · home s0,s1 | 0.365±0.009 | 0.885±0.004 | 0.945±0.002 | 0.785±0.001 | 0.360±0.005 | 0.689±0.005 | B1 mean (4 runs) | +2.09 [−1.3, +3.5] | Fail (+2.09) | Pass | Fail (−1.70) |
| Abl. no color matching | home s0 | 0.343 | 0.887 | 0.947 | 0.783 | 0.362 | 0.690 | B1 home s0 | +2.16 [+0.8, +2.6] * | Fail (+2.16) | Pass | Fail (−0.87) |
| Abl. no blur | home s0 | 0.358 | 0.881 | 0.947 | 0.787 | 0.382 | 0.698 | B1 home s0 | +3.66 [−1.8, +5.6] | Fail (+3.66) | Pass | Fail (+1.18) |
| Abl. no sensor noise | home s0 | 0.357 | 0.880 | 0.944 | 0.784 | 0.365 | 0.694 | B1 home s0 | +3.51 [−0.6, +5.0] | Fail (+3.51) | Pass | Fail (−0.50) |
| v2 (brightness match) | home s0 | 0.371 | 0.880 | 0.944 | 0.786 | 0.367 | 0.695 | B1 home s0 | +4.98 [−0.9, +6.5] | Fail (+4.98) | Pass | Fail (−0.30) |

주석 (PNG 와 같음):

- Size by GT box area at 1280×720: S < 32², M 32²–96², L ≥ 96² px. mAP50 = AP50 of the single debris class. Recall and Precision at conf 0.21, IoU ≥ 0.5.
- ΔS Recall: difference vs the B1 reference in column 'B1 ref'; 95% CI by paired bootstrap over vehicle+date groups (2,000 draws); * = CI excludes 0.
- Team goals vs the B1 reference in column 'B1 ref': ① S Recall +5%p or more  ② M and L Recall each drop ≤ 2%p  ③ S AP50 +3%p or more. Judged on unrounded values; Borderline = between the rounded and the exact threshold. Values in ( ) are the differences in %p.
- Runs: lab = lab PC (RTX 4060 Ti), home = home PC (RTX 5070 Ti); s = training seed. Trained on the home PC: Abl. no color matching, Abl. no blur, Abl. no sensor noise, v2 (brightness match). Lab and home runs mixed: B1, Proposal v1.
- Models with several runs: mean ± SD over runs; the CI uses the per-box detection rate averaged over runs.
- B1 ref: models with several runs are compared with the B1 mean; single-run models with B1 seed 0 trained on the same PC (B1 lab s0: S 0.342 · M 0.881 · L 0.944 Recall, S AP50 0.392; B1 home s0: S 0.322 · M 0.882 · L 0.946 Recall, S AP50 0.370).
- B1 and Proposal v1: mean of 4 runs (2 PCs × 2 seeds); other models: single run

기준값 (B1 mean (4 runs)): 소형 Recall 0.3441 → ① 기준 0.3941, 중형 0.8830·대형 0.9451 → ② 기준 0.8630·0.9251, 소형 AP50 0.3773 → ③ 기준 0.4073

기준값 (B1 lab s0): 소형 Recall 0.3418 → ① 기준 0.3918, 중형 0.8812·대형 0.9436 → ② 기준 0.8612·0.9236, 소형 AP50 0.3919 → ③ 기준 0.4219

기준값 (B1 home s0): 소형 Recall 0.3217 → ① 기준 0.3717, 중형 0.8818·대형 0.9455 → ② 기준 0.8618·0.9255, 소형 AP50 0.3704 → ③ 기준 0.4004

값 전체(반올림 안 함, XS·S16 Recall·AP50-95 포함): `results_test.csv` · run 별 값: `results_runs.csv`
