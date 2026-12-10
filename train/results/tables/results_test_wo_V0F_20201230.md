# 결과표 — 테스트 (V0F_20201230 제외) (2026-12-08 20:14)

- 이미지 48,534장 · 정답 70,804개 (소형 10,224 · 중형 45,868 · 대형 14,712) · 차량+촬영일 그룹 15개 · 고정 신뢰도 0.21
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
| B1 | 4 runs: lab s0,s1 · home s0,s1 | 0.287±0.017 | 0.863±0.003 | 0.932±0.001 | 0.796±0.002 | 0.202±0.003 | 0.647±0.011 | — | — (baseline) | baseline | baseline | baseline |
| B2 (Zero-DCE) | lab s0 | 0.288 | 0.831 | 0.892 | 0.785 | 0.203 | 0.665 | B1 lab s0 | +2.21 [−8.2, +4.9] | Fail (+2.21) | Fail (M −2.97, L −3.85) | Fail (−0.10) |
| B3 (image downscale) | lab s0 | 0.297 | 0.860 | 0.928 | 0.792 | 0.193 | 0.643 | B1 lab s0 | +3.09 [−3.2, +4.3] | Fail (+3.09) | Pass | Fail (−1.02) |
| Pilot v0 | lab s0 | 0.284 | 0.862 | 0.932 | 0.792 | 0.199 | 0.653 | B1 lab s0 | +1.77 [−3.3, +3.0] | Fail (+1.77) | Pass | Fail (−0.50) |
| Proposal v1 | 4 runs: lab s0,s1 · home s0,s1 | 0.312±0.007 | 0.866±0.005 | 0.931±0.003 | 0.795±0.002 | 0.193±0.003 | 0.640±0.007 | B1 mean (4 runs) | +2.57 [−1.7, +3.8] | Fail (+2.57) | Pass | Fail (−0.95) |
| Abl. no color matching | home s0 | 0.291 | 0.868 | 0.936 | 0.794 | 0.194 | 0.639 | B1 home s0 | +1.14 [+0.5, +2.3] * | Fail (+1.14) | Pass | Fail (−0.77) |
| Abl. no blur | home s0 | 0.268 | 0.859 | 0.934 | 0.795 | 0.199 | 0.650 | B1 home s0 | −1.12 [−2.4, +1.6] | Fail (−1.12) | Pass | Fail (−0.25) |
| Abl. no sensor noise | home s0 | 0.278 | 0.858 | 0.930 | 0.791 | 0.189 | 0.647 | B1 home s0 | −0.11 [−1.4, +0.4] | Fail (−0.11) | Pass | Fail (−1.22) |
| v2 (brightness match) | home s0 | 0.290 | 0.859 | 0.930 | 0.793 | 0.190 | 0.648 | B1 home s0 | +1.05 [−2.6, +1.6] | Fail (+1.05) | Pass | Fail (−1.15) |

주석 (PNG 와 같음):

- Size by GT box area at 1280×720: S < 32², M 32²–96², L ≥ 96² px. mAP50 = AP50 of the single debris class. Recall and Precision at conf 0.21, IoU ≥ 0.5.
- ΔS Recall: difference vs the B1 reference in column 'B1 ref'; 95% CI by paired bootstrap over vehicle+date groups (2,000 draws); * = CI excludes 0.
- Team goals vs the B1 reference in column 'B1 ref': ① S Recall +5%p or more  ② M and L Recall each drop ≤ 2%p  ③ S AP50 +3%p or more. Judged on unrounded values; Borderline = between the rounded and the exact threshold. Values in ( ) are the differences in %p.
- Runs: lab = lab PC (RTX 4060 Ti), home = home PC (RTX 5070 Ti); s = training seed. Trained on the home PC: Abl. no color matching, Abl. no blur, Abl. no sensor noise, v2 (brightness match). Lab and home runs mixed: B1, Proposal v1.
- Models with several runs: mean ± SD over runs; the CI uses the per-box detection rate averaged over runs.
- B1 ref: models with several runs are compared with the B1 mean; single-run models with B1 seed 0 trained on the same PC (B1 lab s0: S 0.266 · M 0.861 · L 0.930 Recall, S AP50 0.204; B1 home s0: S 0.279 · M 0.862 · L 0.933 Recall, S AP50 0.202).
- B1 and Proposal v1: mean of 4 runs (2 PCs × 2 seeds); other models: single run

기준값 (B1 mean (4 runs)): 소형 Recall 0.2866 → ① 기준 0.3366, 중형 0.8626·대형 0.9320 → ② 기준 0.8426·0.9120, 소형 AP50 0.2023 → ③ 기준 0.2323

기준값 (B1 lab s0): 소형 Recall 0.2661 → ① 기준 0.3161, 중형 0.8606·대형 0.9304 → ② 기준 0.8406·0.9104, 소형 AP50 0.2036 → ③ 기준 0.2336

기준값 (B1 home s0): 소형 Recall 0.2791 → ① 기준 0.3291, 중형 0.8620·대형 0.9328 → ② 기준 0.8420·0.9128, 소형 AP50 0.2016 → ③ 기준 0.2316

값 전체(반올림 안 함, XS·S16 Recall·AP50-95 포함): `results_test_wo_V0F_20201230.csv` · run 별 값: `results_runs.csv`
