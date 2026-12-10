#!/usr/bin/env python3
"""07. 평가 - 낙하물 검출 모델을 조건별·크기별·종류별로 채점하고 놓친 낙하물을 모음 (B1·B2·B3·제안 공통)

1단계 예측 (GPU, 한 번만): Ultralytics 검증기를 그대로 돌려 예측만 가로채 저장 -> 학습 중 검증과 전처리(rect 배치)·
  conf 0.001·NMS IoU 0.7·최대 300개·FP16 이 완전히 같음 (model.predict 는 여백 처리가 달라 점수가 달라짐).
  같은 명령을 다시 실행하면 저장한 예측으로 채점만 다시 함 (torch·ultralytics를 불러오지 않음 = GPU 안 씀)
2단계 채점 (CPU)
  - 매칭: 점수 높은 예측부터, 아직 안 잡힌 정답 중 IoU가 가장 큰 것을 잡음 (Ultralytics 8.4 검증과 같은 규칙.
    B1~제안을 라이브러리 버전과 상관없이 같은 코드로 채점하려고 여기 따로 구현)
  - AP50·AP50-95: 전체 예측, IoU 0.50:0.95, 101점 보간
  - Recall·Precision: 고정 신뢰도(work/reports/eval_config.json) 이상 예측, IoU 0.5
    (매칭이 점수 순서라서, 신뢰도 이상만 다시 매칭한 결과 = 전체 매칭의 IoU 0.5 결과 중 그 점수 이상 부분)
  - 크기(S·M·L, 원본 면적 32², 96²)는 COCO 방식: 다른 크기 정답에 맞은 예측과 크기 범위 밖의 오검출은 무시
  - 종류는 예측에 종류가 없어 Recall만. 95% 신뢰구간은 차량+촬영일 그룹 단위 부트스트랩 (그룹 5개 미만이면 ⚠)
신뢰도: B1으로 한 번만 --fit-conf (val_monitor에서 F1 최대) -> work/reports/eval_config.json. 그 뒤 모든 모델이 이 값을 씀

사용 (venv: unset PYTHONPATH; source .venv/bin/activate):
  python train/07_eval.py --fit-conf                                     B1, 검증 분할 전체 (처음 한 번)
  python train/07_eval.py --image-root /경로/zerodce --name b2_val        B2: 같은 파일명의 보정 이미지
  python train/07_eval.py --model work/runs/<run>/weights/best.pt --name b3_val
  테스트셋은 최종 판정 때만: --list work/yolo/test.txt --allow-test --name b1_test
결과: work/reports/eval_<name>/  metrics.md·csv, summary_kakao.txt, missed.csv, missed_crops/*.png, eval_info.json,
      predictions.npz·predictions_meta.json (저장한 예측), gt_det.npz (정답마다 찾았는지, 09_compare.py 용)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))  # common.py
from common import (DEBRIS_TYPES, KO, ROADS, TIMES, UNKNOWN, WEATHERS, default_work, iter_csv,  # noqa: E402
                    read_list, sha1_of_list, size_bucket, write_csv)

IOUV = np.linspace(0.5, 0.95, 10).astype(np.float32)  # AP50-95 의 IoU 기준 10단계 (Ultralytics 와 같음)
AP_X = np.linspace(0, 1, 101)  # 101점 보간
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
SIZES = ["S", "M", "L"]
SIZE_RANGE = [(0.0, 32.0 ** 2), (32.0 ** 2, 96.0 ** 2), (96.0 ** 2, float("inf"))]
CLS = list(DEBRIS_TYPES)  # box, cone, sign, garbage, stone
PRED = {"conf": 0.001, "iou": 0.7, "max_det": 300, "quantize": 16, "nms": "default(one2many+NMS)",
        "pipeline": "DetectionValidator(rect=True)"}
PRED_KEYS = ("model_sha1", "imgsz", "conf", "iou", "max_det", "quantize", "nms", "pipeline", "image_root", "names_sha1")
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
HINTS = ["low_score", "taken", "loc", "none"]
HINT_KO = {"low_score": "점수 낮음", "taken": "다른 정답과 겹침", "loc": "위치 어긋남", "none": "못 찾음"}
FEW_GROUPS = 5
DIMS = [("all", "전체"), ("time", "시간대"), ("weather", "날씨"), ("cond", "날씨×시간대"), ("road", "도로"),
        ("size", "크기"), ("cls", "종류")]
IMAGE_DIMS = ("time", "weather", "cond", "road")
SPLIT_KO = {"val": "검증 분할", "test": "테스트 분할", "train": "학습 분할", "custom": "지정 목록"}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def ko(v: str) -> str:
    return KO.get(v, v)


# --------------------------------------------------------------------------
# 채점 기본 함수 (Ultralytics 8.4.207 과 같은 식. tests/test_eval_metrics.py 가 대조함)
# --------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4), b (M,4) xyxy -> (N,M) IoU"""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match_image(iou: np.ndarray, thresholds: np.ndarray = IOUV) -> np.ndarray:
    """정답(행) x 예측(열, 점수 내림차순) IoU -> (예측, 기준)마다 잡은 정답 번호, 못 잡으면 -1
    점수 높은 예측부터, 기준마다 아직 안 잡힌 정답 중 IoU 가 가장 큰 것을 IoU >= 기준이면 잡음"""
    G, D = iou.shape
    T = len(thresholds)
    gt_of = np.full((D, T), -1, np.int64)
    if G == 0 or D == 0:
        return gt_of
    matched = np.zeros((G, T), bool)
    cols = np.arange(T)
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        ok = available[k, cols] >= thresholds
        gt_of[j] = np.where(ok, k, -1)
        matched[k, cols] |= ok
    return gt_of


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """PR 곡선 -> AP (101점 보간)"""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return float(_TRAPZ(np.interp(AP_X, mrec, mpre), AP_X))


def ap_1d(tp_sorted: np.ndarray, n_gt: int) -> float:
    """점수 내림차순 예측의 맞음 여부 -> AP. 정답이 없으면 nan"""
    if n_gt == 0:
        return float("nan")
    if tp_sorted.size == 0:
        return 0.0
    tpc = np.cumsum(tp_sorted, dtype=np.float64)
    fpc = np.cumsum(~tp_sorted, dtype=np.float64)
    return compute_ap(tpc / (n_gt + 1e-16), tpc / (tpc + fpc))


def match_all(n_img, p_img, p_xyxy, g_img, g_xyxy, g_size):
    """이미지마다 매칭. 예측은 (이미지, 점수 내림차순), 정답은 이미지 순으로 정렬돼 있어야 함
    반환: m_size (N,10) 기준별로 잡은 정답의 크기 코드(0 S, 1 M, 2 L, 없으면 -1),
          m_gt0 (N,) IoU 0.5 에서 잡은 정답 번호(-1), best_iou·best_pred (M,) 정답마다 가장 많이 겹친 예측(-1)"""
    N, M = len(p_img), len(g_img)
    m_size = np.full((N, len(IOUV)), -1, np.int8)
    m_gt0 = np.full(N, -1, np.int64)
    best_iou = np.zeros(M, np.float32)
    best_pred = np.full(M, -1, np.int64)
    ps = np.searchsorted(p_img, np.arange(n_img + 1))
    gs = np.searchsorted(g_img, np.arange(n_img + 1))
    for i in np.flatnonzero((np.diff(gs) > 0) & (np.diff(ps) > 0)):
        g0, g1, p0, p1 = gs[i], gs[i + 1], ps[i], ps[i + 1]
        iou = box_iou(g_xyxy[g0:g1], p_xyxy[p0:p1])
        j = iou.argmax(1)
        bi = iou[np.arange(g1 - g0), j]
        best_iou[g0:g1] = bi
        best_pred[g0:g1] = np.where(bi > 0, p0 + j, -1)
        gt_of = match_image(iou)
        m_size[p0:p1] = np.where(gt_of >= 0, g_size[g0:g1][np.clip(gt_of, 0, None)], -1)
        m_gt0[p0:p1] = np.where(gt_of[:, 0] >= 0, g0 + gt_of[:, 0], -1)
    return m_size, m_gt0, best_iou, best_pred


def boot_ci(det: np.ndarray, grp: np.ndarray, B: int, seed: int):
    """그룹 단위 부트스트랩: 그룹을 복원 추출해 Recall 의 2.5·97.5 백분위. (하한, 상한), 그룹 수"""
    if det.size == 0:
        return (float("nan"), float("nan")), 0
    _, inv = np.unique(grp, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    d = np.bincount(inv, weights=det.astype(np.float64))
    k = len(n)
    if B <= 0:
        return (float("nan"), float("nan")), k
    idx = np.random.default_rng(seed).integers(0, k, size=(B, k))
    r = d[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return (float(lo), float(hi)), k


def fit_conf(conf_s: np.ndarray, tp_s: np.ndarray, n_gt: int):
    """점수 내림차순 예측(IoU 0.5 맞음 여부)으로 신뢰도 0.01~0.95 중 F1 최대인 값 (같으면 낮은 쪽)"""
    tpc = np.cumsum(tp_s)
    best = None
    for tau in np.round(np.arange(1, 96) / 100, 2):
        k = int(np.searchsorted(-conf_s, -tau, side="right"))  # 점수 >= tau 인 예측 수
        tp = int(tpc[k - 1]) if k else 0
        p = tp / k if k else 0.0
        r = tp / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if best is None or f1 > best["f1"] + 1e-12:
            best = {"conf": float(tau), "f1": f1, "precision": p, "recall": r, "tp": tp, "n_pred": k, "n_gt": n_gt}
    return best


# --------------------------------------------------------------------------
# 채점 (예측·정답 배열 -> 행별 지표, 놓친 정답)
# --------------------------------------------------------------------------
def score(D: dict, tau: float, boot: int, matched=None, extra=None):
    """D: n_img, attrs{dim: (n_img,) str}, order{dim: 값 순서}, group (n_img,),
          p_img·p_xyxy·p_conf (이미지, 점수 내림차순 정렬), g_img·g_xyxy·g_size·g_cls (이미지 순)
    matched: match_all 결과를 이미 계산했으면 넘김. extra: {이름: 이미지 마스크} 를 dim "extra" 행으로 추가 (점검용)
    반환: rows, det(정답마다 신뢰도 tau 에서 찾았는지), best_iou, best_score, best_pred, hint"""
    n_img = D["n_img"]
    p_img, p_xyxy, p_conf = D["p_img"], D["p_xyxy"], D["p_conf"]
    g_img, g_size, g_cls = D["g_img"], D["g_size"], D["g_cls"]
    if matched is None:
        matched = match_all(n_img, p_img, p_xyxy, g_img, D["g_xyxy"], g_size)
    m_size, m_gt0, best_iou, best_pred = matched

    go = np.argsort(-p_conf, kind="stable")  # 전체를 점수 내림차순으로 한 번만 정렬
    conf_s, img_s, ms_s, mg_s = p_conf[go], p_img[go], m_size[go], m_gt0[go]
    area = (p_xyxy[:, 2] - p_xyxy[:, 0]) * (p_xyxy[:, 3] - p_xyxy[:, 1])
    area_s = area[go]
    k_tau = int(np.searchsorted(-conf_s, -tau, side="right"))  # 점수 >= tau 인 예측 수
    hit0 = mg_s[:k_tau]
    det = np.zeros(len(g_img), bool)
    det[hit0[hit0 >= 0]] = True
    best_score = np.where(best_pred >= 0, p_conf[np.clip(best_pred, 0, None)], 0.0).astype(np.float32)
    hint = np.full(len(g_img), "", object)
    miss = ~det
    hint[miss & (best_iou >= 0.5) & (best_score < tau)] = "low_score"
    hint[miss & (best_iou >= 0.5) & (best_score >= tau)] = "taken"
    hint[miss & (best_iou >= 0.1) & (best_iou < 0.5)] = "loc"
    hint[miss & (best_iou < 0.1)] = "none"

    g_grp = D["group"][g_img]
    rows = []

    def add(dim, key, n_images, gmask, aps, tp, fp):
        n_gt = int(gmask.sum())
        (lo, hi), k = boot_ci(det[gmask], g_grp[gmask], boot, zlib.crc32(f"{dim}:{key}".encode())) \
            if n_gt else ((float("nan"), float("nan")), 0)
        rows.append({
            "dim": dim, "key": key, "n_images": int(n_images), "n_gt": n_gt,
            "n_missed": int((gmask & ~det).sum()),
            "ap50": aps[0] if aps is not None else float("nan"),
            "ap50_95": float(np.mean(aps)) if aps is not None else float("nan"),
            "recall": float(det[gmask].mean()) if n_gt else float("nan"), "recall_lo": lo, "recall_hi": hi,
            "precision": tp / (tp + fp) if (tp is not None and tp + fp) else float("nan"),
            "tp": tp, "fp": fp, "n_groups": int(k), "few_groups": int(0 < k < FEW_GROUPS),
        })

    def add_images(dim, key, imask):
        sel = imask[img_s]
        tp_all = ms_s[sel] >= 0
        gmask = imask[g_img]
        aps = [ap_1d(tp_all[:, t], int(gmask.sum())) for t in range(len(IOUV))]
        s0 = sel[:k_tau]
        tp = int((s0 & (mg_s[:k_tau] >= 0)).sum())
        add(dim, key, imask.sum(), gmask, aps, tp, int(s0.sum()) - tp)

    add_images("all", "all", np.ones(n_img, bool))
    for dim in IMAGE_DIMS:
        vals = D["attrs"][dim]
        for key in D["order"][dim]:
            imask = vals == key
            if imask.any():
                add_images(dim, key, imask)
    for s, (lo_a, hi_a) in enumerate(SIZE_RANGE):
        gmask = g_size == s
        if not gmask.any():
            continue
        inr = (area_s >= lo_a) & (area_s < hi_a)
        aps = []
        for t in range(len(IOUV)):
            mt = ms_s[:, t]
            valid = (mt == s) | ((mt < 0) & inr)
            aps.append(ap_1d(mt[valid] == s, int(gmask.sum())))
        tp = int((ms_s[:k_tau, 0] == s).sum())
        fp = int(((ms_s[:k_tau, 0] < 0) & inr[:k_tau]).sum())
        add("size", SIZES[s], len(np.unique(g_img[gmask])), gmask, aps, tp, fp)
    for c, name in enumerate(CLS):
        gmask = g_cls == c
        if gmask.any():
            add("cls", name, len(np.unique(g_img[gmask])), gmask, None, None, None)
    for key, imask in (extra or {}).items():
        add_images("extra", key, imask)
    return rows, det, best_iou, best_score, best_pred, hint


# --------------------------------------------------------------------------
# 입력 읽기
# --------------------------------------------------------------------------
def png_size(path: str):
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return None
    if len(head) == 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        return struct.unpack(">II", head[16:24])
    return None


def file_sha1(path, n: int = 12) -> str | None:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:n]
    except OSError:
        return None


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def to_int(s):
    try:
        v = int(float(s))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def load_list(path: Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parent = str(path.parent) + os.sep
    lines = [ln.replace("./", parent, 1) if ln.startswith("./") else ln for ln in lines]
    names = [os.path.basename(ln) for ln in lines]
    if not names:
        sys.exit(f"[오류] 목록이 비어 있습니다: {path}")
    dup = len(names) - len(set(names))
    if dup:
        sys.exit(f"[오류] 목록에 같은 파일명이 {dup}개 겹칩니다: {path}")
    return dict(zip(names, lines))


def index_root(root: Path) -> dict:
    """폴더를 재귀로 훑어 파일명(확장자 뺀 이름) -> 경로"""
    idx, dup = {}, []
    for dp, _dn, fns in os.walk(root, followlinks=True):
        for fn in fns:
            if fn.lower().endswith(IMG_EXTS):
                stem = os.path.splitext(fn)[0]
                if stem in idx:
                    dup.append(fn)
                idx[stem] = os.path.join(dp, fn)
    if dup:
        sys.exit(f"[오류] --image-root 에 이름이 같은 이미지가 {len(dup)}개 있습니다 (예: {dup[:3]}). 하나만 남기세요.")
    return idx


# --------------------------------------------------------------------------
# 예측 (GPU) - 여기서만 torch·ultralytics 를 불러옴
# --------------------------------------------------------------------------
def run_predict(model_path: str, names: list[str], paths: list[str], label_files: list, label_wh: np.ndarray,
                imgsz: int, batch: int, device: str, workers: int):
    """Ultralytics 검증기(DetectionValidator)를 그대로 돌리고 예측만 가로챔
    -> 학습 중 검증과 전처리(rect 배치, 반 칸 여백, 확대 안 함)·FP16·NMS 가 완전히 같음 (model.predict 는 여백 처리가 달라 점수가 달라짐)
    평가 이미지는 임시 폴더에 심볼릭 링크로 모으고, 정답 라벨(YOLO txt)도 링크해 검증기 자체 mAP 를 대조용으로 남김"""
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        sys.exit("[오류] 예측은 venv 에서만 합니다: unset PYTHONPATH; source .venv/bin/activate")
    import tempfile

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils import ops
    if tuple(int(x) for x in ultralytics.__version__.split(".")[:2]) != (8, 4):
        print(f"[주의] ultralytics {ultralytics.__version__}: 8.4 기준으로 만든 스크립트입니다 (검증기 내부를 씀)")
    if device != "cpu" and not torch.cuda.is_available():
        sys.exit("[오류] CUDA 를 쓸 수 없습니다 (--device cpu 로 CPU 예측 가능하지만 매우 느림)")

    cap = {}

    class Capture(DetectionValidator):
        def update_metrics(self, preds, batch_):
            for si, pred in enumerate(preds):
                pb = self._prepare_batch(si, batch_)
                box = ops.scale_boxes(pb["imgsz"], pred["bboxes"].clone(), pb["ori_shape"], ratio_pad=pb["ratio_pad"])
                cap[os.path.splitext(os.path.basename(pb["im_file"]))[0]] = (
                    box.float().cpu().numpy(), pred["conf"].float().cpu().numpy(), tuple(int(v) for v in pb["ori_shape"]))
            super().update_metrics(preds, batch_)

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="eval07_") as td:
        td = Path(td)
        (td / "images" / "eval").mkdir(parents=True)
        (td / "labels" / "eval").mkdir(parents=True)
        for n, p, lab in zip(names, paths, label_files):
            stem = os.path.splitext(n)[0]
            os.symlink(os.path.abspath(p), td / "images" / "eval" / (stem + os.path.splitext(p)[1]))
            lt = td / "labels" / "eval" / (stem + ".txt")
            if lab:
                os.symlink(lab, lt)
            else:
                lt.write_text("")
        (td / "data.yaml").write_text(f"path: {json.dumps(str(td))}\ntrain: images/eval\nval: images/eval\n"
                                      "names:\n  0: debris\n", encoding="utf-8")
        model = YOLO(model_path)
        m = model.val(validator=Capture, data=str(td / "data.yaml"), split="val", imgsz=imgsz, batch=batch,
                      conf=PRED["conf"], iou=PRED["iou"], max_det=PRED["max_det"], quantize=PRED["quantize"],
                      device=device, workers=workers, plots=False, save_json=False, project=str(td), name="val",
                      exist_ok=True, verbose=False)
        vmetrics = {"map50": float(m.box.map50), "map50_95": float(m.box.map)}
    lack = [n for n in names if os.path.splitext(n)[0] not in cap]
    if lack:
        sys.exit(f"[오류] 검증기가 처리하지 못한 이미지 {len(lack):,}장 (예: {lack[:3]}). 이미지 파일이 깨졌는지 확인하세요.")
    out_i, out_b, out_c = [], [], []
    eval_wh = np.zeros((len(names), 2), np.int32)
    for i, n in enumerate(names):
        xyxy, cf, (h0, w0) = cap[os.path.splitext(n)[0]]
        eval_wh[i] = (w0, h0)
        W, H = label_wh[i]
        if (w0, h0) != (W, H):  # 보정 이미지 크기가 다르면 라벨 크기로 환산
            xyxy = xyxy * np.array([W / w0, H / h0, W / w0, H / h0], np.float32)
        o = np.argsort(-cf, kind="stable")
        out_i.append(np.full(len(cf), i, np.int32))
        out_b.append(xyxy[o].astype(np.float32))
        out_c.append(cf[o].astype(np.float32))
    info = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "seconds": round(time.time() - t0, 1), "validator_map50": vmetrics["map50"],
            "validator_map50_95": vmetrics["map50_95"]}
    return np.concatenate(out_i), np.concatenate(out_b).reshape(-1, 4), np.concatenate(out_c), eval_wh, info


# --------------------------------------------------------------------------
# 놓친 낙하물 사진
# --------------------------------------------------------------------------
def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 옛 Pillow
        return ImageFont.load_default()


def spread_by_video(items: list, k: int, seed: int) -> list:
    """클립(차량+촬영일+촬영시각+카메라)이 겹치지 않게 돌아가며 k개 (같은 영상의 비슷한 프레임이 사진을 채우지 않게)"""
    rng = np.random.default_rng(seed)
    byv = collections.defaultdict(list)
    for it in items:
        byv[it["video"]].append(it)
    vids = sorted(byv)
    vids = [vids[i] for i in rng.permutation(len(vids))]
    for v in vids:
        byv[v] = [byv[v][i] for i in rng.permutation(len(byv[v]))]
    out, r = [], 0
    while len(out) < k and any(r < len(byv[v]) for v in vids):
        for v in vids:
            if r < len(byv[v]):
                out.append(byv[v][r])
                if len(out) >= k:
                    break
        r += 1
    return out


def make_sheet(path: Path, title: str, items: list, img_path: list, scale: np.ndarray):
    from PIL import Image, ImageDraw
    CELL, CAP, COLS, HEAD = 180, 16, 10, 34
    rows = max(1, math.ceil(len(items) / COLS))
    sheet = Image.new("RGB", (COLS * CELL, HEAD + rows * (CELL + CAP)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    d.text((8, 9), title, fill=(235, 235, 235), font=_font(13))
    small = _font(11)
    by_img = collections.defaultdict(list)
    for slot, it in enumerate(items):
        by_img[it["i"]].append((slot, it))
    for i, lst in by_img.items():
        with Image.open(img_path[i]) as im0:
            im = im0.convert("RGB")
        sx, sy = scale[i]
        for slot, it in lst:
            x1, y1, x2, y2 = (it["box"] * [sx, sy, sx, sy]).tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            side = max(max(x2 - x1, y2 - y1) * 2.5 + 16, 48 * sx)
            L, T = cx - side / 2, cy - side / 2
            crop = im.crop((round(L), round(T), round(L + side), round(T + side))).resize((CELL, CELL))
            f = CELL / side
            cd = ImageDraw.Draw(crop)
            if it["pbox"] is not None:
                a, b, c, e = (it["pbox"] * [sx, sy, sx, sy]).tolist()
                cd.rectangle([(a - L) * f, (b - T) * f, (c - L) * f, (e - T) * f], outline=(255, 145, 0), width=1)
            cd.rectangle([(x1 - L) * f, (y1 - T) * f, (x2 - L) * f, (y2 - T) * f], outline=(0, 230, 118), width=2)
            r_, c_ = divmod(slot, COLS)
            x0, y0 = c_ * CELL, HEAD + r_ * (CELL + CAP)
            sheet.paste(crop, (x0, y0))
            d.text((x0 + 3, y0 + CELL + 1), f"{it['size']} {it['cls']} iou{it['iou']:.2f} s{it['score']:.2f}",
                   fill=(200, 200, 200), font=small)
    sheet.save(path)


# --------------------------------------------------------------------------
# 표·요약
# --------------------------------------------------------------------------
def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def label_of(dim: str, key: str) -> str:
    if dim == "all":
        return "전체"
    if dim == "cond":
        w, t = key.split("-", 1)
        return f"{ko(w)}·{ko(t)}"
    if dim == "size":
        return f"{ko(key)}({key})"
    return ko(key)


def rec_ci(r: dict, nd: int = 3) -> str:
    if math.isnan(r["recall"]):
        return "-"
    s = f"{r['recall']:.{nd}f} ({r['recall_lo']:.{nd}f}~{r['recall_hi']:.{nd}f})"
    return s + (" ⚠" if r["few_groups"] else "")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--model", default=None, help="기본: work/runs/b1_yolo26s_img1280_e50/weights/best.pt")
    ap.add_argument("--list", default=None, help="평가할 이미지 목록 (기본: work/yolo/val.txt)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--image-root", default=None, help="이 폴더에서 같은 파일명(확장자 무관)의 이미지로 예측 (예: Zero-DCE 보정본)")
    ap.add_argument("--name", default=None, help="결과 이름 -> work/reports/eval_<name>/ (기본: 실험 이름_분할, 예 b1_val)")
    ap.add_argument("--fit-conf", action="store_true", help="eval_config.json 이 없을 때 이 모델로 신뢰도를 정함 (B1 처음 한 번)")
    ap.add_argument("--allow-test", action="store_true", help="테스트 분할 이미지가 든 목록도 평가 (최종 판정 때만)")
    ap.add_argument("--repredict", action="store_true", help="저장한 예측이 있어도 다시 예측")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8, help="이미지 읽기 프로세스 수")
    ap.add_argument("--device", default="0")
    ap.add_argument("--boot", type=int, default=2000, help="부트스트랩 반복 수")
    ap.add_argument("--crops-by", default="time,weather", help="놓친 사진을 나눌 기준 (time,weather,cond,road,size,cls)")
    ap.add_argument("--crops-per-sheet", type=int, default=100)
    args = ap.parse_args()

    t_start = time.time()
    work = Path(os.path.abspath(Path(args.work).expanduser()))
    meta_dir, sp_dir, rep_dir = work / "meta", work / "splits", work / "reports"
    model_path = Path(args.model).expanduser().resolve() if args.model else \
        work / "runs" / "b1_yolo26s_img1280_e50" / "weights" / "best.pt"
    list_path = Path(args.list).expanduser().resolve() if args.list else work / "yolo" / "val.txt"
    root = Path(args.image_root).expanduser().resolve() if args.image_root else None
    crops_by = [c.strip() for c in args.crops_by.split(",") if c.strip()]
    bad = [c for c in crops_by if c not in ("time", "weather", "cond", "road", "size", "cls")]
    if bad:
        sys.exit(f"[오류] --crops-by 에 모르는 기준: {bad}")
    print(f"작업 폴더: {work}")
    for p in (model_path, list_path, meta_dir / "images.csv", meta_dir / "objects.csv"):
        if not p.exists():
            sys.exit(f"[오류] {p} 가 없습니다.")
    if root is not None and not root.is_dir():
        sys.exit(f"[오류] --image-root 폴더가 없습니다: {root}")

    # 1) 대상 목록·분할 검사 ---------------------------------------------------------------
    line_of = load_list(list_path)
    names = sorted(line_of)
    sets = {sp: set(read_list(sp_dir / f"{sp}.txt")) for sp in ("train", "val", "test") if (sp_dir / f"{sp}.txt").exists()}
    if "test" not in sets:
        print("[주의] splits/test.txt 가 없어 테스트 분할 검사를 못 합니다.")
    in_test = [n for n in names if n in sets.get("test", ())]
    if in_test and not args.allow_test:
        sys.exit(f"[중단] 목록에 테스트 분할 이미지가 {len(in_test):,}장 있습니다 (예: {in_test[0]}).\n"
                 "       테스트셋은 최종 판정 때만 씁니다. 정말 평가하려면 --allow-test")
    split = next((sp for sp in ("val", "test", "train") if sp in sets and all(n in sets[sp] for n in names)), "custom")
    run_dir = model_path.parent.parent
    exp = load_json(run_dir / "experiment.json").get("exp") or run_dir.name
    if root is not None and not args.name:
        sys.exit("[오류] --image-root 를 쓸 때는 --name 을 정해 주세요 (예: --name b2_val). B1 결과를 덮어쓰지 않게")
    name = args.name or f"{exp}_{split}"
    out = rep_dir / f"eval_{name}"
    cfg_path = rep_dir / "eval_config.json"
    if args.fit_conf and cfg_path.exists():
        sys.exit(f"[중단] {cfg_path} 가 이미 있습니다 (신뢰도 {load_json(cfg_path).get('conf')}).\n"
                 "       모든 모델이 같은 값을 써야 해서 다시 정하지 않습니다. 정말 바꾸려면 파일을 직접 옮긴 뒤 실행하세요.")
    if args.fit_conf and root is not None:
        sys.exit("[오류] 신뢰도는 B1(원본 이미지)으로만 정합니다. --image-root 와 --fit-conf 를 같이 쓸 수 없습니다.")
    if not args.fit_conf and not cfg_path.exists():
        sys.exit(f"[오류] {cfg_path} 가 없습니다. 먼저 B1 으로 한 번: python train/07_eval.py --fit-conf")
    if args.fit_conf and exp != "b1":
        print(f"[주의] 신뢰도를 b1 이 아닌 모델({exp})로 정합니다.")
    print(f"평가: {name} / {SPLIT_KO[split]} {len(names):,}장 / 모델 {model_path}"
          + (f" / 이미지 폴더 {root}" if root else ""))

    # 2) 이미지 정보·이미지 경로 ------------------------------------------------------------
    want = set(names)
    rowmeta = {}
    cols = ("image", "weather", "time", "road", "group_id", "video_id", "width", "height", "img_path",
            "vehicle", "date", "clock", "cam")
    for r in iter_csv(meta_dir / "images.csv", cols):
        if r[0] in want:
            rowmeta[r[0]] = r
    miss = [n for n in names if n not in rowmeta]
    if miss:
        sys.exit(f"[오류] images.csv 에 없는 이미지 {len(miss):,}장 (예: {miss[:2]}). 01 을 다시 실행했는지 확인하세요.")
    n_img = len(names)
    attrs = {k: np.empty(n_img, object) for k in IMAGE_DIMS}
    group = np.empty(n_img, object)
    video = np.empty(n_img, object)
    label_wh = np.zeros((n_img, 2), np.int32)
    wh_src = collections.Counter()
    for i, n in enumerate(names):
        _, w, t, road, gid, vid, W, H, ipath, veh, date, clock, cam = rowmeta[n]
        w, t = w or UNKNOWN, t or UNKNOWN
        attrs["weather"][i], attrs["time"][i], attrs["cond"][i] = w, t, f"{w}-{t}"
        attrs["road"][i] = road or UNKNOWN
        group[i] = gid or vid
        video[i] = f"{veh}_{date}_{clock}_{cam}" if date and clock else vid  # 클립(영상 1개). 파일명 '번호'는 이미지마다 다름
        W, H = to_int(W), to_int(H)
        if not (W and H):
            got = png_size(ipath) if ipath else None
            W, H = got if got else (1280, 720)
            wh_src["png" if got else "default"] += 1
        label_wh[i] = (W, H)
    if root is not None:
        idx = index_root(root)
        img_path = [idx.get(os.path.splitext(n)[0]) for n in names]
        lack = [n for n, p in zip(names, img_path) if p is None]
        if lack:
            sys.exit(f"[중단] --image-root 에 없는 이미지 {len(lack):,}장 (예: {lack[:3]}).\n"
                     "       B1 과 같은 이미지로 비교해야 하므로 전부 있어야 합니다.")
    else:
        img_path = []
        for n in names:
            p = line_of[n]
            img_path.append(p if os.path.exists(p) else rowmeta[n][8])
        lack = [n for n, p in zip(names, img_path) if not p or not os.path.exists(p)]
        if lack:
            sys.exit(f"[오류] 이미지 파일이 없습니다 {len(lack):,}장 (예: {lack[:2]}). 05_make_yolo.py 를 다시 실행하세요.")
    order = {"time": TIMES + [UNKNOWN], "weather": WEATHERS + [UNKNOWN], "road": ROADS + [UNKNOWN]}
    order = {k: v + sorted(set(attrs[k]) - set(v)) for k, v in order.items()}
    order["cond"] = [f"{w}-{t}" for w in order["weather"] for t in order["time"]]

    # 3) 정답 (objects.csv 의 낙하물 박스, 05 와 같이 라벨 크기로 자르고 크기 0·중복은 뺌) -------------------
    idx_of = {n: i for i, n in enumerate(names)}
    g_img, g_box, g_size, g_cls = [], [], [], []
    seen, n_drop, n_dup = set(), 0, 0
    for n, is_deb, cls, x1, y1, x2, y2, size in iter_csv(meta_dir / "objects.csv",
                                                          ("image", "is_debris", "cls", "x1", "y1", "x2", "y2", "size")):
        i = idx_of.get(n) if is_deb == "1" else None
        if i is None:
            continue
        W, H = label_wh[i]
        try:
            b = [min(max(float(x1), 0.0), W), min(max(float(y1), 0.0), H), min(max(float(x2), 0.0), W), min(max(float(y2), 0.0), H)]
        except ValueError:
            n_drop += 1
            continue
        if b[2] <= b[0] or b[3] <= b[1]:
            n_drop += 1
            continue
        key = (i, *(round(v, 1) for v in b))
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        g_img.append(i)
        g_box.append(b)
        g_size.append(SIZES.index(size) if size in SIZES else SIZES.index(size_bucket((b[2] - b[0]) * (b[3] - b[1]))))
        g_cls.append(CLS.index(cls) if cls in CLS else -1)
    g_img = np.asarray(g_img, np.int64)
    o = np.argsort(g_img, kind="stable")
    g_img = g_img[o]
    g_xyxy = np.asarray(g_box, np.float32).reshape(-1, 4)[o]
    g_size = np.asarray(g_size, np.int8)[o]
    g_cls = np.asarray(g_cls, np.int8)[o]
    print(f"정답 박스 {len(g_img):,}개 (이미지 {len(np.unique(g_img)):,}장, 배경 {n_img - len(np.unique(g_img)):,}장)"
          + (f", 크기 0 이라 뺌 {n_drop}" if n_drop else "") + (f", 중복 뺌 {n_dup}" if n_dup else ""))

    # 4) 예측: 저장된 것이 있으면 그대로, 없으면 GPU 로 한 번 ---------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    pred_npz, pred_meta = out / "predictions.npz", out / "predictions_meta.json"
    pm_now = {"model": str(model_path), "model_sha1": file_sha1(model_path), "imgsz": args.imgsz, **PRED,
              "image_root": str(root) if root else None, "list": str(list_path), "names_sha1": sha1_of_list(names),
              "n_images": n_img}
    if pred_npz.exists() and not args.repredict:
        old = load_json(pred_meta)
        diff = [k for k in PRED_KEYS if old.get(k) != pm_now.get(k)]
        if diff:
            sys.exit(f"[중단] 저장된 예측({pred_npz})과 설정이 다릅니다: {diff}\n"
                     "       같은 이름으로 다른 모델·이미지를 평가하려면 --name 을 바꾸거나, 다시 예측하려면 --repredict")
        z = np.load(pred_npz, allow_pickle=False)
        if z["names"].tolist() != names:
            sys.exit(f"[중단] 저장된 예측의 이미지 목록이 다릅니다 ({pred_npz}). 다시 예측하려면 --repredict")
        p_img, p_xyxy, p_conf, eval_wh = z["img"], z["xyxy"], z["conf"], z["eval_wh"]
        print(f"저장된 예측을 씁니다 ({len(p_conf):,}개, {old.get('created')}) - GPU 안 씀")
        pm = old
    else:
        print(f"예측 (GPU, Ultralytics 검증기 그대로: imgsz {args.imgsz}, conf {PRED['conf']}, NMS IoU {PRED['iou']}, "
              f"최대 {PRED['max_det']}개, FP16) ...", flush=True)
        label_files = []
        for n in names:  # 검증기 자체 mAP 대조용 정답 라벨 (05 가 만든 YOLO txt)
            stem = os.path.splitext(n)[0]
            label_files.append(next((str(f) for sp in ("val", "test", "train")
                                     if (f := work / "yolo" / "labels" / sp / f"{stem}.txt").exists()), None))
        p_img, p_xyxy, p_conf, eval_wh, info = run_predict(str(model_path), names, img_path, label_files, label_wh,
                                                           args.imgsz, args.batch, args.device, args.workers)
        np.savez(pred_npz, names=np.asarray(names), img=p_img, xyxy=p_xyxy, conf=p_conf, eval_wh=eval_wh)
        pm = {**pm_now, **info, "n_pred": int(len(p_conf)), "created": now(),
              "rescaled_images": int((eval_wh != label_wh).any(1).sum())}
        pred_meta.write_text(json.dumps(pm, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"예측 저장: {pred_npz.name} ({len(p_conf):,}개, {info['seconds'] / 60:.1f}분). "
              f"검증기 자체 mAP50 {info['validator_map50']:.4f} · mAP50-95 {info['validator_map50_95']:.4f}")
    if len(p_img) and (np.any(np.diff(p_img) < 0)):
        o = np.lexsort((-p_conf, p_img))
        p_img, p_xyxy, p_conf = p_img[o], p_xyxy[o], p_conf[o]
    scale = eval_wh / np.maximum(label_wh, 1)  # 라벨 좌표 -> 평가한 이미지 좌표 (사진 자를 때)

    # 5) 신뢰도 ----------------------------------------------------------------------------
    D = {"n_img": n_img, "attrs": attrs, "order": order, "group": group, "p_img": p_img.astype(np.int64),
         "p_xyxy": p_xyxy, "p_conf": p_conf, "g_img": g_img, "g_xyxy": g_xyxy, "g_size": g_size, "g_cls": g_cls}
    vm_names = set(read_list(sp_dir / "val_monitor.txt")) if (sp_dir / "val_monitor.txt").exists() else set()
    vm_mask = np.array([n in vm_names for n in names]) if vm_names else np.zeros(n_img, bool)
    vm_full = bool(vm_names) and int(vm_mask.sum()) == len(vm_names)
    if args.fit_conf and not vm_full:
        sys.exit("[오류] val_monitor 이미지가 목록에 다 들어 있어야 신뢰도를 정할 수 있습니다 (--list 를 검증 전체로).")
    t_score = time.time()
    matched = match_all(n_img, D["p_img"], p_xyxy, g_img, g_xyxy, g_size)
    print(f"매칭 {time.time() - t_score:.0f}초", flush=True)
    if args.fit_conf:
        sel = vm_mask[D["p_img"]]
        o = np.argsort(-p_conf[sel], kind="stable")
        best = fit_conf(p_conf[sel][o], (matched[1][sel] >= 0)[o], int(vm_mask[g_img].sum()))
        cfg = {**best, "iou": 0.5, "fitted_on": "val_monitor", "val_monitor_sha1": sha1_of_list(sorted(vm_names)),
               "n_images": int(vm_mask.sum()), "grid": [0.01, 0.95, 0.01], "model": str(model_path),
               "model_sha1": pm_now["model_sha1"], "exp": exp, "imgsz": args.imgsz, "pred": PRED, "created": now(),
               "note": "B1 val_monitor F1 최대 신뢰도. B2·B3·제안 평가에도 이 값을 그대로 씀 (07_eval.py 가 읽기만 함)"}
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[신뢰도] val_monitor F1 최대: conf {best['conf']:.2f} (F1 {best['f1']:.3f}, P {best['precision']:.3f}, "
              f"R {best['recall']:.3f}) -> {cfg_path}")
    cfg = load_json(cfg_path)
    tau = float(cfg["conf"])

    # 6) 채점 --------------------------------------------------------------------------------
    # 점검용: 이 예측 중 val_monitor 부분 AP (학습 기록과 대조)
    rows, det, best_iou, best_score, best_pred, hint = score(D, tau, args.boot, matched,
                                                             extra={"val_monitor": vm_mask} if vm_full else None)
    check_rows = [r for r in rows if r["dim"] == "extra"]
    rows = [r for r in rows if r["dim"] != "extra"]
    check = {}
    if check_rows:
        vr = check_rows[0]
        exp_rec = load_json(run_dir / "experiment.json")
        rec = exp_rec.get("metrics", {})
        same_vm = (exp_rec.get("val_list") or {}).get("sha1") == sha1_of_list(sorted(vm_names))
        check = {"n_images": int(vm_mask.sum()), "ap50": vr["ap50"], "ap50_95": vr["ap50_95"], "same_val_monitor": same_vm,
                 "train_record_mAP50": rec.get("metrics/mAP50(B)") if same_vm else None,
                 "train_record_mAP50_95": rec.get("metrics/mAP50-95(B)") if same_vm else None}
    allr0 = next(r for r in rows if r["dim"] == "all")
    check["validator_all_mAP50"] = pm.get("validator_map50")  # 같은 예측을 Ultralytics 검증기가 YOLO 라벨로 채점한 값
    check["validator_all_mAP50_95"] = pm.get("validator_map50_95")
    check["ours_all_ap50"], check["ours_all_ap50_95"] = allr0["ap50"], allr0["ap50_95"]
    t_score = time.time() - t_score

    # 정답마다 찾았는지 (09_compare.py 가 두 모델의 Recall 차이를 그룹 단위로 짝지어 비교할 때 씀)
    np.savez(out / "gt_det.npz", names=np.asarray(names), g_img=g_img, g_xyxy=g_xyxy, g_size=g_size, g_cls=g_cls,
             det=det, group=np.asarray(group, dtype=str), conf=np.float64(tau),
             **{f"attr_{k}": np.asarray(attrs[k], dtype=str) for k in IMAGE_DIMS})

    # 7) 놓친 정답 목록 -------------------------------------------------------------------------
    missed = []
    for g in np.flatnonzero(~det):
        i = int(g_img[g])
        bp = int(best_pred[g])
        missed.append({
            "i": i, "image": names[i], "group_id": group[i], "video": video[i], "weather": attrs["weather"][i],
            "time": attrs["time"][i], "road": attrs["road"][i], "cond": attrs["cond"][i],
            "size": SIZES[g_size[g]], "cls": CLS[g_cls[g]] if g_cls[g] >= 0 else "other", "box": g_xyxy[g],
            "pbox": p_xyxy[bp] if bp >= 0 else None, "iou": float(best_iou[g]), "score": float(best_score[g]),
            "hint": hint[g]})
    write_csv(out / "missed.csv", [{
        "image": m["image"], "group_id": m["group_id"], "clip_id": m["video"], "weather": m["weather"], "time": m["time"],
        "road": m["road"], "cond": m["cond"], "size": m["size"], "cls": m["cls"],
        **{k: f"{v:.1f}" for k, v in zip(("x1", "y1", "x2", "y2"), m["box"].tolist())},
        "w": f"{m['box'][2] - m['box'][0]:.1f}", "h": f"{m['box'][3] - m['box'][1]:.1f}",
        "best_iou": f"{m['iou']:.3f}", "best_score": f"{m['score']:.4f}", "hint": m["hint"], "hint_ko": HINT_KO[m["hint"]],
    } for m in missed], ["image", "group_id", "clip_id", "weather", "time", "road", "cond", "size", "cls",
                         "x1", "y1", "x2", "y2", "w", "h", "best_iou", "best_score", "hint", "hint_ko"])

    # 8) 놓친 낙하물 사진 -------------------------------------------------------------------------
    crop_dir = out / "missed_crops"
    crop_dir.mkdir(exist_ok=True)
    for old in crop_dir.glob("missed_*.png"):  # 이 스크립트가 만든 지난 사진만 지우고 새로 만듦
        old.unlink()
    sheets = []
    try:
        import PIL  # noqa: F401
        for dim in crops_by:
            byv = collections.defaultdict(list)
            for m in missed:
                byv[m[dim]].append(m)
            for val in sorted(byv):
                items = spread_by_video(byv[val], args.crops_per_sheet, zlib.crc32(f"{dim}:{val}".encode()))
                p = crop_dir / f"missed_{dim}_{val}.png"
                make_sheet(p, f"Missed debris  {dim}={val}: {len(items)} of {len(byv[val]):,} shown  |  {name}, "
                              f"conf>={tau:.2f}, IoU 0.5  |  green = GT, orange = best-overlap prediction",
                           items, img_path, scale)
                sheets.append(p.name)
    except ImportError:
        print("[알림] Pillow 가 없어 사진은 건너뜁니다 (venv 에서 실행하면 만듦).")

    # 9) 표·요약·기록 ---------------------------------------------------------------------------
    write_csv(out / "metrics.csv", [{**r, "label": label_of(r["dim"], r["key"])} for r in rows],
              ["dim", "key", "label", "n_images", "n_gt", "n_missed", "ap50", "ap50_95", "recall", "recall_lo",
               "recall_hi", "precision", "tp", "fp", "n_groups", "few_groups"])
    by_dim = collections.defaultdict(list)
    for r in rows:
        by_dim[r["dim"]].append(r)
    allr = by_dim["all"][0]
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = "| 구분 | 이미지 | 정답 | 놓침 | AP50 | AP50-95 | Recall (95% CI) | Precision | 그룹 |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    md = [f"# {name} 평가 ({stamp})", "",
          f"- 모델: `{model_path}` (sha1 {pm_now['model_sha1']})",
          f"- 대상: `{list_path}` {n_img:,}장 ({SPLIT_KO[split]}), 낙하물 정답 박스 {allr['n_gt']:,}개"
          + (f"\n- 이미지 폴더: `{root}` (파일명으로 원본 정답과 짝지음)" if root else ""),
          f"- 예측: imgsz {args.imgsz}, conf {PRED['conf']}, NMS IoU {PRED['iou']}, 최대 {PRED['max_det']}개, FP16 "
          f"(학습 중 검증과 같음), 저장 `predictions.npz`",
          f"- 고정 신뢰도 **{tau:.2f}** (`eval_config.json`: {cfg.get('exp')} 모델 val_monitor F1 최대 {cfg.get('f1', 0):.3f}). "
          "Recall·Precision 은 이 신뢰도 이상 예측을 IoU 0.5 로 매칭",
          "- AP: IoU 0.50:0.95, 101점 보간. 크기는 COCO 방식(다른 크기 정답에 맞은 예측, 크기 범위 밖 오검출은 무시). 종류는 Recall 만",
          f"- 95% 신뢰구간: 차량+촬영일 그룹 단위 부트스트랩 {args.boot:,}번. ⚠ = 그룹 {FEW_GROUPS}개 미만이라 구간을 믿기 어려움"]
    if check.get("validator_all_mAP50") is not None:
        md.append(f"- 점검 1: 같은 예측을 Ultralytics 검증기가 채점한 전체 mAP50 {f3(check['validator_all_mAP50'])} · "
                  f"mAP50-95 {f3(check['validator_all_mAP50_95'])} = 이 표의 전체 {f3(check['ours_all_ap50'])} · "
                  f"{f3(check['ours_all_ap50_95'])} (정답을 YOLO 라벨에서 읽는지 objects.csv 에서 읽는지만 다름)")
    if "ap50" in check:
        md.append(f"- 점검 2: 이 예측 중 val_monitor {check['n_images']:,}장 부분 AP50 {f3(check['ap50'])} · AP50-95 "
                  f"{f3(check['ap50_95'])} " + (f"(학습 기록 {f3(check['train_record_mAP50'])} · {f3(check['train_record_mAP50_95'])})"
                                                 if check["same_val_monitor"] else "(학습 때와 val_monitor 목록이 달라 학습 기록과 대조하지 않음)"))
    for dim, title in DIMS:
        if not by_dim.get(dim):
            continue
        md += ["", f"## {title}" + {"size": " (COCO 기준 원본 면적: 소형 < 32² ≤ 중형 < 96² ≤ 대형)",
                                    "cls": " (예측에 종류가 없어 Recall 만)"}.get(dim, ""), "", head, sep]
        for r in by_dim[dim]:
            md.append(f"| {label_of(dim, r['key'])} | {r['n_images']:,} | {r['n_gt']:,} | {r['n_missed']:,} | {f3(r['ap50'])} | "
                      f"{f3(r['ap50_95'])} | {rec_ci(r)} | {f3(r['precision'])} | {r['n_groups']} |")
    md += ["", "## 놓친 낙하물 유형 힌트 (참고용, 사진으로 직접 분류할 것)", "",
           "- 점수 낮음: 가장 많이 겹친 예측이 IoU 0.5 이상인데 점수가 신뢰도보다 낮음",
           "- 다른 정답과 겹침: IoU 0.5 이상·신뢰도 이상 예측이 있지만 옆의 다른 정답에 쓰임 (붙어 있는 낙하물)",
           "- 위치 어긋남: 가장 많이 겹친 예측의 IoU 가 0.1~0.5 / 못 찾음: 0.1 미만"]
    for dim in ("time", "weather", "size"):
        md += ["", f"| {dict(DIMS)[dim]} | 놓침 | " + " | ".join(HINT_KO[h] for h in HINTS) + " |",
               "|---|---:|" + "---:|" * len(HINTS)]
        cnt = collections.defaultdict(collections.Counter)
        for m in missed:
            cnt[m[dim]][m["hint"]] += 1
        keys = [r["key"] for r in by_dim[dim]] if dim != "size" else SIZES
        for k in keys:
            c = cnt.get(k)
            if c:
                tot = sum(c.values())
                md.append(f"| {label_of(dim, k)} | {tot:,} | " + " | ".join(f"{c[h]:,} ({c[h] / tot:.0%})" for h in HINTS) + " |")
    md += ["", f"사진: `missed_crops/` ({', '.join(sheets) if sheets else '없음'}). 초록 = 정답, 주황 = 가장 많이 겹친 예측, "
               "캡션 = 크기 종류 IoU 점수", "목록: `missed.csv`, 전체 숫자: `metrics.csv`"]
    (out / "metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    k = [f"[{name} 평가] {stamp} · {SPLIT_KO[split]} {n_img:,}장 (낙하물 정답 {allr['n_gt']:,}개)",
         f"신뢰도 {tau:.2f} 고정, Recall·Precision 은 IoU 0.5 기준", "",
         f"■ 전체: AP50 {f3(allr['ap50'])} · AP50-95 {f3(allr['ap50_95'])} · Recall {f3(allr['recall'])} · "
         f"Precision {f3(allr['precision'])}"]
    for dim in ("time", "weather"):
        k += ["", f"■ {dict(DIMS)[dim]}별 Recall (95% 신뢰구간) · AP50"]
        for r in by_dim.get(dim, []):
            if r["n_gt"]:
                k.append(f"- {label_of(dim, r['key'])}: {rec_ci(r, 2)} · AP50 {r['ap50']:.2f} (정답 {r['n_gt']:,}개"
                         + (f", 그룹 {r['n_groups']}개" if r["few_groups"] else "") + ")")
    k += ["", "■ 크기별 Recall: " + " · ".join(f"{label_of('size', r['key'])} {r['recall']:.2f}" for r in by_dim.get("size", [])),
          "■ 종류별 Recall: " + " · ".join(f"{label_of('cls', r['key'])} {r['recall']:.2f}" for r in by_dim.get("cls", []))]
    hc = collections.Counter(m["hint"] for m in missed)
    if missed:
        k.append(f"■ 놓친 낙하물 {len(missed):,}개: " + " · ".join(f"{HINT_KO[h]} {hc[h] / len(missed):.0%}" for h in HINTS))
    k += [f"⚠ = 차량+촬영일 그룹이 {FEW_GROUPS}개 미만이라 신뢰구간을 믿기 어려움", f"표·사진: work/reports/eval_{name}/"]
    kakao = "\n".join(k) + "\n"
    (out / "summary_kakao.txt").write_text(kakao, encoding="utf-8")

    info = {"name": name, "created": now(), "model": str(model_path), "model_sha1": pm_now["model_sha1"], "exp": exp,
            "list": str(list_path), "split": split, "names_sha1": pm_now["names_sha1"], "n_images": n_img,
            "n_gt": int(len(g_img)), "image_root": str(root) if root else None, "imgsz": args.imgsz, "pred": PRED,
            "conf": tau, "eval_config": str(cfg_path), "boot": args.boot, "allow_test": args.allow_test,
            "label_size_from": {"label": n_img - sum(wh_src.values()), **wh_src},
            "rescaled_images": int((eval_wh != label_wh).any(1).sum()),
            "val_monitor_check": check, "predictions": pm.get("created"), "score_seconds": round(t_score, 1),
            "total_seconds": round(time.time() - t_start, 1), "sheets": sheets}
    (out / "eval_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n" + kakao)
    if check.get("validator_all_mAP50") is not None:
        print(f"점검 1: 검증기 자체 전체 mAP50 {f3(check['validator_all_mAP50'])} · mAP50-95 {f3(check['validator_all_mAP50_95'])}"
              f" / 우리 채점 {f3(check['ours_all_ap50'])} · {f3(check['ours_all_ap50_95'])}")
    if "ap50" in check:
        print(f"점검 2: val_monitor 부분 AP50 {f3(check['ap50'])} · AP50-95 {f3(check['ap50_95'])} "
              + (f"(학습 기록 {f3(check['train_record_mAP50'])} · {f3(check['train_record_mAP50_95'])})"
                 if check["same_val_monitor"] else "(학습 때와 val_monitor 목록이 달라 대조 안 함)"))
    print(f"[저장] {out}/ metrics.md, metrics.csv, summary_kakao.txt, missed.csv ({len(missed):,}개), "
          f"missed_crops/ ({len(sheets)}장), eval_info.json  (채점 {t_score:.0f}초)")


if __name__ == "__main__":
    main()
