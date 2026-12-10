# 학습 run 목록

모든 run: YOLO26s, imgsz 1280, 50 epoch, batch 3, patience 0, 학습 중 검증 val_monitor(3,158장). 대표 설정은 `args_<모델>.yaml`.

| run | 모델 | seed | PC | GPU | 학습 data yaml | best.pt sha1 (앞 12자) | 대표 설정 |
|---|---|---:|---|---|---|---|---|
| b1_yolo26s_img1280_e50 | B1 | 0 | lab | RTX 4060 Ti | work/yolo/data_b1.yaml | 119b7c1f1301 | args_b1.yaml |
| b1_s1_yolo26s_img1280_e50 | B1 | 1 | lab | RTX 4060 Ti | work/yolo/data_b1.yaml | d604a6089a15 | args_b1.yaml (아래 표의 항목만 다름) |
| b1_home_yolo26s_img1280_e50 | B1 | 0 | home | RTX 5070 Ti | work/yolo/data_b1.yaml | 543dbee0ca51 | args_b1.yaml (아래 표의 항목만 다름) |
| b1_home_s1_yolo26s_img1280_e50 | B1 | 1 | home | RTX 5070 Ti | work/yolo/data_b1.yaml | adbd6a129930 | args_b1.yaml (아래 표의 항목만 다름) |
| b3_yolo26s_img1280_e50 | B3 (image downscale) | 0 | lab | RTX 4060 Ti | work/b3/data_b3.yaml | f97095d267b2 | args_b3.yaml |
| pilot_v0_yolo26s_img1280_e50 | Pilot v0 | 0 | lab | RTX 4060 Ti | work/synth_v0/data_synth_v0.yaml | fb6dfdede020 | args_pilot_v0.yaml |
| proposal_v1_yolo26s_img1280_e50 | Proposal v1 | 0 | lab | RTX 4060 Ti | work/synth_v1/data_synth_v1.yaml | 7396c9eadc6e | args_proposal_v1.yaml |
| proposal_v1_s1_yolo26s_img1280_e50 | Proposal v1 | 1 | lab | RTX 4060 Ti | work/synth_v1/data_synth_v1.yaml | 4c8a25936b12 | args_proposal_v1.yaml (아래 표의 항목만 다름) |
| proposal_v1_home_yolo26s_img1280_e50 | Proposal v1 | 0 | home | RTX 5070 Ti | work/synth_v1/data_synth_v1.yaml | c21768c92b74 | args_proposal_v1.yaml (아래 표의 항목만 다름) |
| proposal_v1_home_s1_yolo26s_img1280_e50 | Proposal v1 | 1 | home | RTX 5070 Ti | work/synth_v1/data_synth_v1.yaml | 4b3545a28b6e | args_proposal_v1.yaml (아래 표의 항목만 다름) |
| abl_no_color_matching_yolo26s_img1280_e50 | Abl. no color matching | 0 | home | RTX 5070 Ti | work/synth_v1_abl/no_color_matching/data_synth_v1_no_color_matching.yaml | 85d5a13f3ab3 | args_abl_no_color_matching.yaml |
| abl_no_gaussian_blur_yolo26s_img1280_e50 | Abl. no blur | 0 | home | RTX 5070 Ti | work/synth_v1_abl/no_gaussian_blur/data_synth_v1_no_gaussian_blur.yaml | 52037b783961 | args_abl_no_gaussian_blur.yaml |
| abl_no_sensor_noise_yolo26s_img1280_e50 | Abl. no sensor noise | 0 | home | RTX 5070 Ti | work/synth_v1_abl/no_sensor_noise/data_synth_v1_no_sensor_noise.yaml | 37da3027b7ed | args_abl_no_sensor_noise.yaml |
| v2_brightness_yolo26s_img1280_e50 | v2 (brightness match) | 0 | home | RTX 5070 Ti | work/synth_v2/data_synth_v2.yaml | 5907c38f7d45 | args_v2_brightness.yaml |

B2(Zero-DCE)는 학습하지 않음: B1 lab s0 가중치 + 보정 이미지로 평가.

## 반복 run은 seed·PC만 다름

args.yaml에서 PC마다 다른 프로젝트 폴더 경로를 지우고 seed 0 연구실 run과 비교한 결과 (`diff`):

| run | 기준 | 다른 항목 |
|---|---|---|
| b1_s1_yolo26s_img1280_e50 | b1_yolo26s_img1280_e50 | name, seed, save_dir |
| b1_home_yolo26s_img1280_e50 | b1_yolo26s_img1280_e50 | name, save_dir |
| b1_home_s1_yolo26s_img1280_e50 | b1_yolo26s_img1280_e50 | name, seed, save_dir |
| proposal_v1_s1_yolo26s_img1280_e50 | proposal_v1_yolo26s_img1280_e50 | name, seed, save_dir |
| proposal_v1_home_yolo26s_img1280_e50 | proposal_v1_yolo26s_img1280_e50 | name, save_dir |
| proposal_v1_home_s1_yolo26s_img1280_e50 | proposal_v1_yolo26s_img1280_e50 | name, seed, save_dir |

- PC가 달라 생기는 차이: GPU(RTX 4060 Ti / RTX 5070 Ti)와 드라이버. 연구실 seed 1 run은 NVIDIA 드라이버 자동 업데이트(595.99 → 595.112) 뒤에 학습했습니다.
- 학습 목록 해시: B1 `06d82fec7b61`(21,053장), 제안 v1 `8bd98155efe5`(23,053장), val_monitor `6848a547ec27`, 사전학습 가중치 sha1 `7e92fd5807e3`(모든 run 같음).
