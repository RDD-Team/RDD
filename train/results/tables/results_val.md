# 결과표 — 검증 전체 (2026-12-08 20:14)

- 이미지 37,367장 · 정답 143,468개 (소형 51,617 · 중형 72,703 · 대형 19,148) · 차량+촬영일 그룹 13개 · 고정 신뢰도 0.21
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
| B1 | 4 runs: lab s0,s1 · home s0,s1 | 0.481±0.011 | 0.952±0.002 | 0.985±0.000 | 0.864±0.001 | 0.542±0.005 | 0.786±0.005 | — | — (baseline) | baseline | baseline | baseline |
| B2 (Zero-DCE) | — | n/a | n/a | n/a | n/a | n/a | n/a | — | not evaluated | — | — | — |
| B3 (image downscale) | lab s0 | 0.533 | 0.951 | 0.983 | 0.865 | 0.544 | 0.775 | B1 lab s0 | +4.98 [+3.8, +5.6] * | Fail (+4.98) | Pass | Fail (−0.37) |
| Pilot v0 | lab s0 | 0.486 | 0.952 | 0.985 | 0.864 | 0.537 | 0.785 | B1 lab s0 | +0.32 [−1.8, +3.6] | Fail (+0.32) | Pass | Fail (−1.08) |
| Proposal v1 | 4 runs: lab s0,s1 · home s0,s1 | 0.487±0.012 | 0.953±0.002 | 0.985±0.001 | 0.863±0.000 | 0.532±0.002 | 0.782±0.002 | B1 mean (4 runs) | +0.61 [−1.5, +3.3] | Fail (+0.61) | Pass | Fail (−0.96) |
| Abl. no color matching | home s0 | 0.429 | 0.954 | 0.986 | 0.859 | 0.518 | 0.790 | B1 home s0 | −5.90 [−6.8, +2.5] | Fail (−5.90) | Pass | Fail (−2.04) |
| Abl. no blur | home s0 | 0.480 | 0.954 | 0.987 | 0.864 | 0.537 | 0.785 | B1 home s0 | −0.76 [−5.0, −0.6] * | Fail (−0.76) | Pass | Fail (−0.18) |
| Abl. no sensor noise | home s0 | 0.511 | 0.953 | 0.985 | 0.863 | 0.531 | 0.774 | B1 home s0 | +2.31 [−2.0, +4.9] | Fail (+2.31) | Pass | Fail (−0.76) |
| v2 (brightness match) | home s0 | 0.477 | 0.952 | 0.984 | 0.862 | 0.524 | 0.781 | B1 home s0 | −1.05 [−2.2, −0.2] * | Fail (−1.05) | Pass | Fail (−1.48) |

주석 (PNG 와 같음):

- Size by GT box area at 1280×720: S < 32², M 32²–96², L ≥ 96² px. mAP50 = AP50 of the single debris class. Recall and Precision at conf 0.21, IoU ≥ 0.5.
- ΔS Recall: difference vs the B1 reference in column 'B1 ref'; 95% CI by paired bootstrap over vehicle+date groups (2,000 draws); * = CI excludes 0.
- Team goals vs the B1 reference in column 'B1 ref': ① S Recall +5%p or more  ② M and L Recall each drop ≤ 2%p  ③ S AP50 +3%p or more. Judged on unrounded values; Borderline = between the rounded and the exact threshold. Values in ( ) are the differences in %p.
- Runs: lab = lab PC (RTX 4060 Ti), home = home PC (RTX 5070 Ti); s = training seed. Trained on the home PC: Abl. no color matching, Abl. no blur, Abl. no sensor noise, v2 (brightness match). Lab and home runs mixed: B1, Proposal v1.
- B2 (Zero-DCE): not evaluated on this split (Zero-DCE enhanced images exist for the test split only).
- Models with several runs: mean ± SD over runs; the CI uses the per-box detection rate averaged over runs.
- B1 ref: models with several runs are compared with the B1 mean; single-run models with B1 seed 0 trained on the same PC (B1 lab s0: S 0.483 · M 0.952 · L 0.985 Recall, S AP50 0.548; B1 home s0: S 0.488 · M 0.951 · L 0.985 Recall, S AP50 0.539).
- B1 and Proposal v1: mean of 4 runs (2 PCs × 2 seeds); other models: single run

기준값 (B1 mean (4 runs)): 소형 Recall 0.4808 → ① 기준 0.5308, 중형 0.9518·대형 0.9851 → ② 기준 0.9318·0.9651, 소형 AP50 0.5416 → ③ 기준 0.5716

기준값 (B1 lab s0): 소형 Recall 0.4828 → ① 기준 0.5328, 중형 0.9518·대형 0.9852 → ② 기준 0.9318·0.9652, 소형 AP50 0.5478 → ③ 기준 0.5778

기준값 (B1 home s0): 소형 Recall 0.4879 → ① 기준 0.5379, 중형 0.9507·대형 0.9852 → ② 기준 0.9307·0.9652, 소형 AP50 0.5387 → ③ 기준 0.5687

값 전체(반올림 안 함, XS·S16 Recall·AP50-95 포함): `results_val.csv` · run 별 값: `results_runs.csv`
