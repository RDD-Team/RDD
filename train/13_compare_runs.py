#!/usr/bin/env python3
"""13. 여러 평가 비교 - 07 결과 여러 개(B1·B3·파일럿 …)를 크기별 Recall·AP50 한 표로, 팀 목표 판정 ①②③ 과 함께

- 입력: work/reports/eval_<이름>/ (gt_det.npz, predictions.npz, metrics.csv, eval_info.json). 모두 같은 이미지·정답·신뢰도여야 함
- 07 의 match_all·score·ap_1d 로 다시 채점하고, 검증 전체의 전체·S·M·L 값이 각 metrics.csv 와 같은지 대조 (다르면 중단)
- 행: 전체 / 소형 S(< 32², 07 기준) / XS(< 16²) / S(16²~32²) / 중형 M / 대형 L
  XS 와 16²~32² 는 10 실패 분석의 size4 와 같은 식(07 의 S 를 면적 16² 로 나눔).
  AP50 은 07 과 같은 COCO 방식 (그 크기 구간 밖의 오검출과 다른 크기 정답에 맞은 예측은 무시)
- Recall 차이 95% 구간: 차량+촬영일 그룹을 짝지어 부트스트랩 (09 와 같은 방식·시드라 검증 전체의 S·M·L·전체 구간은 09 와 같음)
- 같은 표를 검증 전체와 --exclude-group 그룹을 뺀 것으로 하나씩 (그 그룹이 없으면 알리고 건너뜀)
- 테스트 분할 평가(07 --allow-test, eval_info.json 의 split = test)도 같은 방식. 표 제목만 "테스트"로 바뀜 (분할이 섞이면 중단)
- 판정 (모두 --base 대비, 반올림 안 한 값으로 계산):
    ① 소형(S) Recall +X%p 이상  ② 중형·대형 Recall 감소 Z%p 이내(각각)  ③ 소형(S) AP50 +Y%p 이상
  기준값을 소수 셋째 자리로 반올림한 값과 정확한 값 사이에 들면 '경계'

사용 (venv, CPU만. 몇 분):
  unset PYTHONPATH; .venv/bin/python -I train/13_compare_runs.py --evals b1_val b3_val pilot_v0_val --labels B1 B3 파일럿 \\
      --name b1_b3_pilot_v0
옵션 (기본값): --base 첫 평가  --ref 둘째 평가 (마지막 평가와의 차이를 따로 보여 줌)  --exclude-group V1F_20201228
             --small-recall-gain 5.0 --small-ap50-gain 3.0 --max-drop 2.0 --boot 2000 --out work/reports/compare3_<name>/
결과: compare3.md, compare3.csv, compare3.json, summary_kakao.txt (raw/·work/ 의 다른 파일은 읽기만 함)
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import os
import sys
import zlib
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # GPU 안 씀

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))  # common.py
from common import default_work, iter_csv, write_csv  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load("eval07", "07_eval.py")  # 07 의 매칭·채점을 그대로 씀
XS_AREA = 16.0 * 16.0
ROWS = [("all", "전체"), ("S", "소형 S (32² 미만)"), ("XS", "└ XS (16² 미만)"), ("S16", "└ S (16²~32²)"),
        ("M", "중형 M (32²~96²)"), ("L", "대형 L (96² 이상)")]
ROW_KO = dict(ROWS)
NUM = ("n_images", "n_gt", "ap50", "ap50_95", "recall", "recall_lo", "recall_hi", "precision")


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def f4(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def dpp(v, nd=1) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.{nd}f}"


def load_eval(rep: Path, name: str) -> dict:
    d = rep / f"eval_{name}"
    for f in ("gt_det.npz", "predictions.npz", "metrics.csv"):
        if not (d / f).exists():
            sys.exit(f"[오류] {d / f} 가 없습니다. 07_eval.py 를 먼저 실행하세요.")
    g = np.load(d / "gt_det.npz", allow_pickle=False)
    p = np.load(d / "predictions.npz", allow_pickle=False)
    if p["names"].tolist() != g["names"].tolist():
        sys.exit(f"[중단] {d}: predictions.npz 와 gt_det.npz 의 이미지 목록이 다릅니다.")
    met = {}
    cols = ("dim", "key", *NUM)
    for r in iter_csv(d / "metrics.csv", cols):
        met[(r[0], r[1])] = {k: float(v) if v not in ("", "nan") else float("nan") for k, v in zip(NUM, r[2:])}
    p_img, p_xyxy, p_conf = p["img"].astype(np.int64), p["xyxy"], p["conf"]
    if len(p_img) and np.any(np.diff(p_img) < 0):  # 07 과 같은 정렬 (이미지, 점수 내림차순)
        o = np.lexsort((-p_conf, p_img))
        p_img, p_xyxy, p_conf = p_img[o], p_xyxy[o], p_conf[o]
    return {"name": name, "dir": d, "g": {k: g[k] for k in g.files}, "p_img": p_img, "p_xyxy": p_xyxy, "p_conf": p_conf,
            "info": load_json(d / "eval_info.json"), "metrics": met}


def subset(G: dict, ev: dict, keep: np.ndarray) -> dict:
    """keep (이미지 마스크) 에 든 이미지만 남기고 이미지 번호를 다시 매김 (정렬 순서는 그대로)"""
    new = np.cumsum(keep) - 1
    gm, pm = keep[G["g_img"]], keep[ev["p_img"]]
    return {"n_img": int(keep.sum()), "group": G["group"][keep],
            "g_img": new[G["g_img"][gm]], "g_xyxy": G["g_xyxy"][gm], "g_size": G["g_size"][gm], "g_size4": G["g_size4"][gm],
            "g_cls": G["g_cls"][gm], "p_img": new[ev["p_img"][pm]], "p_xyxy": ev["p_xyxy"][pm], "p_conf": ev["p_conf"][pm]}


def score_set(S: dict, tau: float, boot: int, seed_prefix: str = "") -> tuple[dict, np.ndarray]:
    """S -> {행: 지표}, 정답마다 신뢰도 tau 에서 찾았는지. seed_prefix 가 비면 07·09 와 같은 시드"""
    m_size4, m_gt0, best_iou, best_pred = E.match_all(S["n_img"], S["p_img"], S["p_xyxy"], S["g_img"], S["g_xyxy"], S["g_size4"])
    m3 = np.where(m_size4 < 0, -1, np.where(m_size4 <= 1, 0, m_size4 - 1)).astype(np.int8)  # XS·S -> S, M, L
    D = {"n_img": S["n_img"], "attrs": {k: np.empty(S["n_img"], object) for k in E.IMAGE_DIMS},
         "order": {k: [] for k in E.IMAGE_DIMS}, "group": S["group"], "p_img": S["p_img"], "p_xyxy": S["p_xyxy"],
         "p_conf": S["p_conf"], "g_img": S["g_img"], "g_xyxy": S["g_xyxy"], "g_size": S["g_size"], "g_cls": S["g_cls"]}
    if seed_prefix:  # 부분집합: 07 의 시드(dim:key) 대신 다른 시드로 구간 계산 (score 안의 boot_ci 를 감쌈)
        orig = E.boot_ci

        def boot_ci(det, grp, B, seed):
            return orig(det, grp, B, zlib.crc32(f"{seed_prefix}{seed}".encode()))
        E.boot_ci = boot_ci
    try:
        rows, det, *_ = E.score(D, tau, boot, (m3, m_gt0, best_iou, best_pred))
    finally:
        if seed_prefix:
            E.boot_ci = orig
    out = {}
    for r in rows:
        if r["dim"] == "all":
            out["all"] = r
        elif r["dim"] == "size":
            out[r["key"]] = r
    nan = float("nan")
    for key in E.SIZES:  # 정답이 없는 크기는 07 이 행을 안 만듦 -> 빈 행
        out.setdefault(key, {"dim": "size", "key": key, "n_images": 0, "n_gt": 0, "ap50": nan, "ap50_95": nan, "recall": nan,
                             "recall_lo": nan, "recall_hi": nan, "precision": nan, "n_groups": 0})
    go = np.argsort(-S["p_conf"], kind="stable")
    ms4 = m_size4[go, 0]
    px = S["p_xyxy"]
    area_s = ((px[:, 2] - px[:, 0]) * (px[:, 3] - px[:, 1]))[go]
    k_tau = int(np.searchsorted(-S["p_conf"][go], -tau, side="right"))
    g_grp = S["group"][S["g_img"]]
    for code, key, lo_a, hi_a in ((0, "XS", 0.0, XS_AREA), (1, "S16", XS_AREA, 32.0 ** 2)):
        gmask = S["g_size4"] == code
        n_gt = int(gmask.sum())
        inr = (area_s >= lo_a) & (area_s < hi_a)
        valid = (ms4 == code) | ((ms4 < 0) & inr)
        ap50 = E.ap_1d(ms4[valid] == code, n_gt)
        (lo, hi), k = E.boot_ci(det[gmask], g_grp[gmask], boot, zlib.crc32(f"{seed_prefix}size4:{key}".encode())) \
            if n_gt else ((float("nan"), float("nan")), 0)
        tp = int((ms4[:k_tau] == code).sum())
        fp = int(((ms4[:k_tau] < 0) & inr[:k_tau]).sum())
        out[key] = {"dim": "size4", "key": key, "n_images": int(len(np.unique(S["g_img"][gmask]))), "n_gt": n_gt,
                    "ap50": ap50, "ap50_95": float("nan"), "recall": float(det[gmask].mean()) if n_gt else float("nan"),
                    "recall_lo": lo, "recall_hi": hi, "precision": tp / (tp + fp) if tp + fp else float("nan"),
                    "n_groups": int(k)}
    return out, det


def row_mask(S: dict, key: str) -> np.ndarray:
    if key == "all":
        return np.ones(len(S["g_img"]), bool)
    if key in ("S", "M", "L"):
        return S["g_size"] == E.SIZES.index(key)
    return S["g_size4"] == {"XS": 0, "S16": 1}[key]


def paired_ci(det_a, det_b, grp, mask, seed_key: str, B: int):
    """09 paired_ci 와 같음: 그룹을 짝지어 뽑아 (b - a) Recall 차이의 95% 구간"""
    if not mask.any() or B <= 0:
        return float("nan"), float("nan"), 0
    _, inv = np.unique(grp[mask], return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    da = np.bincount(inv, weights=det_a[mask].astype(np.float64))
    db = np.bincount(inv, weights=det_b[mask].astype(np.float64))
    k = len(n)
    idx = np.random.default_rng(zlib.crc32(seed_key.encode())).integers(0, k, size=(B, k))
    d = (db[idx].sum(1) - da[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi), k


def ci_key(prefix: str, key: str) -> str:
    """09 와 같은 시드 키 (전체 = all:all, S·M·L = size:S ...). 부분집합은 앞에 prefix"""
    base = "all:all" if key == "all" else (f"size:{key}" if key in ("S", "M", "L") else f"size4:{key}")
    return prefix + base


def verdict(v: float, thr: float) -> str:
    ex, rd = v >= thr - 1e-12, v >= round(thr, 3) - 1e-12
    return "통과" if ex and rd else ("미달" if not ex and not rd else "경계")


def judgments(base: dict, r: dict, a) -> list:
    out = []
    thr = base["S"]["recall"] + a.small_recall_gain / 100
    out.append({"id": "①", "what": f"소형(S) Recall +{a.small_recall_gain:g}%p 이상", "metric": "recall", "row": "S",
                "base": base["S"]["recall"], "thr": thr, "value": r["S"]["recall"], "diff": r["S"]["recall"] - base["S"]["recall"],
                "verdict": verdict(r["S"]["recall"], thr)})
    for k in ("M", "L"):
        thr = base[k]["recall"] - a.max_drop / 100
        out.append({"id": "②", "what": f"{'중형' if k == 'M' else '대형'}({k}) Recall 감소 {a.max_drop:g}%p 이내", "metric": "recall",
                    "row": k, "base": base[k]["recall"], "thr": thr, "value": r[k]["recall"],
                    "diff": r[k]["recall"] - base[k]["recall"], "verdict": verdict(r[k]["recall"], thr)})
    thr = base["S"]["ap50"] + a.small_ap50_gain / 100
    out.append({"id": "③", "what": f"소형(S) AP50 +{a.small_ap50_gain:g}%p 이상", "metric": "ap50", "row": "S",
                "base": base["S"]["ap50"], "thr": thr, "value": r["S"]["ap50"], "diff": r["S"]["ap50"] - base["S"]["ap50"],
                "verdict": verdict(r["S"]["ap50"], thr)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--evals", nargs="+", required=True, help="eval_ 뒤의 이름들 (예: b1_val b3_val pilot_v0_val)")
    ap.add_argument("--labels", nargs="*", default=None, help="표에 쓸 이름 (예: B1 B3 파일럿)")
    ap.add_argument("--base", default=None, help="판정·차이의 기준 평가 (기본: 첫 평가)")
    ap.add_argument("--ref", default=None, help="마지막 평가와 차이를 따로 볼 평가 (기본: 둘째 평가, 평가가 셋 이상일 때)")
    ap.add_argument("--exclude-group", default="V1F_20201228", help="뺀 표를 따로 만들 그룹 (빈 값이면 안 만듦)")
    ap.add_argument("--small-recall-gain", type=float, default=5.0, help="① 소형 Recall 목표 (%%p)")
    ap.add_argument("--small-ap50-gain", type=float, default=3.0, help="③ 소형 AP50 목표 (%%p)")
    ap.add_argument("--max-drop", type=float, default=2.0, help="② 중형·대형 Recall 감소 허용 (%%p)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--name", default=None, help="결과 폴더 이름 compare3_<name> (기본: 평가 이름을 _ 로 이음)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: work/reports/compare3_<name>/)")
    a = ap.parse_args()

    work = Path(os.path.abspath(Path(a.work).expanduser()))
    rep = work / "reports"
    names = a.evals
    labels = a.labels or names
    if len(labels) != len(names) or len(set(names)) != len(names):
        sys.exit("[오류] --labels 수가 --evals 와 다르거나 같은 평가가 겹칩니다.")
    lab = dict(zip(names, labels))
    base = a.base or names[0]
    ref = a.ref or (names[1] if len(names) >= 3 else None)
    if base not in names or (ref and ref not in names):
        sys.exit("[오류] --base/--ref 는 --evals 안의 이름이어야 합니다.")
    last = names[-1]
    out = Path(a.out).expanduser().resolve() if a.out else rep / f"compare3_{a.name or '_'.join(names)}"
    cfg = load_json(rep / "eval_config.json")
    tau = float(cfg.get("conf", "nan"))
    print(f"작업 폴더: {work} / 평가 {names} / 기준 {base} / 고정 신뢰도 {tau}")

    # 1) 읽기·같은 기준인지 ----------------------------------------------------------------------
    EV = {n: load_eval(rep, n) for n in names}
    g0 = EV[names[0]]["g"]
    for n in names:
        g = EV[n]["g"]
        same = (g["names"].tolist() == g0["names"].tolist() and np.array_equal(g["g_img"], g0["g_img"])
                and np.array_equal(g["g_xyxy"], g0["g_xyxy"]) and np.array_equal(g["g_size"], g0["g_size"])
                and np.array_equal(g["g_cls"], g0["g_cls"]) and g["group"].tolist() == g0["group"].tolist())
        if not same:
            sys.exit(f"[중단] {n} 의 이미지·정답이 {names[0]} 와 다릅니다. 같은 목록으로 평가한 것만 비교합니다.")
        if abs(float(g["conf"]) - tau) > 1e-12:
            sys.exit(f"[중단] {n} 의 신뢰도 {float(g['conf'])} 가 eval_config.json {tau} 와 다릅니다.")
    splits = {EV[n]["info"].get("split", "val") for n in names}
    if len(splits) != 1:
        sys.exit(f"[중단] 평가들의 분할이 서로 다릅니다: { {n: EV[n]['info'].get('split') for n in names} }")
    K0 = splits.pop()  # 첫 표의 키 (검증이면 'val' 그대로)
    SK = {"val": "검증", "test": "테스트"}.get(K0, "목록")
    gx = g0["g_xyxy"].astype(np.float32)
    area = (gx[:, 2] - gx[:, 0]) * (gx[:, 3] - gx[:, 1])
    gs = g0["g_size"]
    g_size4 = np.where((gs == 0) & (area < XS_AREA), 0, np.where(gs == 0, 1, np.where(gs == 1, 2, 3))).astype(np.int8)
    G = {"g_img": g0["g_img"].astype(np.int64), "g_xyxy": g0["g_xyxy"], "g_size": gs, "g_size4": g_size4, "g_cls": g0["g_cls"],
         "group": g0["group"]}
    n_img = len(g0["names"])
    sets = [(K0, f"{SK} 전체", np.ones(n_img, bool), "")]
    if a.exclude_group:
        keep = G["group"] != a.exclude_group
        if keep.all():
            print(f"[알림] 그룹 {a.exclude_group} 이 평가 목록에 없어 '제외' 표는 만들지 않습니다.")
        else:
            sets.append(("wo", f"{a.exclude_group} 제외", keep, f"wo:{a.exclude_group}:"))

    # 2) 채점 + metrics.csv 대조 ----------------------------------------------------------------
    R, DET, META = {}, {}, {}
    for sk, title, keep, prefix in sets:
        for n in names:
            S = subset(G, EV[n], keep)
            R[(sk, n)], DET[(sk, n)] = score_set(S, tau, a.boot, prefix)
            META[sk] = {"n_img": S["n_img"], "n_gt": len(S["g_img"]), "grp": S["group"][S["g_img"]], "S": S,
                        "n_groups": len(np.unique(S["group"][S["g_img"]]))}  # 정답이 있는 그룹 수
        print(f"[채점] {title}: 이미지 {META[sk]['n_img']:,}장, 정답 {META[sk]['n_gt']:,}개, 그룹 {META[sk]['n_groups']}개")
    for n in names:
        det0 = EV[n]["g"]["det"].astype(bool)
        if not np.array_equal(DET[(K0, n)], det0):
            sys.exit(f"[중단] {n}: 다시 채점한 검출 배열이 07 의 gt_det.npz 와 다릅니다 ({int((DET[(K0, n)] != det0).sum())}개).")
        for key, mk in (("all", ("all", "all")), ("S", ("size", "S")), ("M", ("size", "M")), ("L", ("size", "L"))):
            m, r = EV[n]["metrics"].get(mk), R[(K0, n)][key]
            if m is None and r["n_gt"] == 0:  # 그 크기 정답이 없음 (07 도 행을 안 만듦)
                continue
            if m is None:
                sys.exit(f"[중단] {n} metrics.csv 에 {mk} 가 없습니다.")
            for k in ("n_gt", "ap50", "ap50_95", "recall", "recall_lo", "recall_hi", "precision"):
                if not (abs(float(r[k]) - m[k]) <= 1e-9 or (math.isnan(float(r[k])) and math.isnan(m[k]))):
                    sys.exit(f"[중단] {n} {mk} {k}: 다시 채점 {r[k]} vs metrics.csv {m[k]}")
    print(f"[확인] 다시 채점한 검출 배열·전체/S/M/L 의 AP50·AP50-95·Recall·구간·Precision 이 각 metrics.csv 와 같음 ({len(names)}개 평가)")

    # 3) 차이·판정 -------------------------------------------------------------------------------
    pairs = [(base, n) for n in names if n != base]
    if ref and last not in (ref, base) and (ref, last) not in pairs:
        pairs.append((ref, last))
    D, J = {}, {}
    for sk, title, keep, prefix in sets:
        grp = META[sk]["grp"]
        S = META[sk]["S"]
        for x, y in pairs:
            for key, _ in ROWS:
                rx, ry = R[(sk, x)][key], R[(sk, y)][key]
                lo, hi, k = paired_ci(DET[(sk, x)], DET[(sk, y)], grp, row_mask(S, key), ci_key(prefix, key), a.boot)
                D[(sk, x, y, key)] = {"d_recall": ry["recall"] - rx["recall"], "lo": lo, "hi": hi, "k": k,
                                      "sig": int(not math.isnan(lo) and (lo > 0 or hi < 0)), "d_ap50": ry["ap50"] - rx["ap50"]}
        for n in names:
            if n != base:
                J[(sk, n)] = judgments(R[(sk, base)], R[(sk, n)], a)

    # 4) 저장 ---------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    csv_rows = []
    for sk, title, _k, _p in sets:
        for key, rk in ROWS:
            row = {"set": sk, "set_ko": title, "row": key, "row_ko": rk, "n_gt": R[(sk, base)][key]["n_gt"]}
            for n in names:
                r = R[(sk, n)][key]
                row.update({f"recall_{n}": r["recall"], f"recall_lo_{n}": r["recall_lo"], f"recall_hi_{n}": r["recall_hi"],
                            f"ap50_{n}": r["ap50"], f"precision_{n}": r["precision"]})
            for x, y in pairs:
                d = D[(sk, x, y, key)]
                row.update({f"d_recall_{y}-{x}": d["d_recall"], f"d_recall_lo_{y}-{x}": d["lo"], f"d_recall_hi_{y}-{x}": d["hi"],
                            f"d_ap50_{y}-{x}": d["d_ap50"]})
            csv_rows.append(row)
    write_csv(out / "compare3.csv", csv_rows, list(csv_rows[0]))

    def dci(d) -> str:
        s = dpp(d["d_recall"])
        if not math.isnan(d["lo"]):
            s += f" [{dpp(d['lo'])}~{dpp(d['hi'])}]" + (" *" if d["sig"] else "")
        return s + (" ⚠" if 0 < d["k"] < 5 else "")

    def jtable(sk) -> list:
        t = ["| 판정 (" + lab[base] + " 대비) | 기준값 | " + " | ".join(lab[n] for n in names if n != base) + " |",
             "|---|---|" + "---|" * (len(names) - 1)]
        for i, j0 in enumerate(J[(sk, [n for n in names if n != base][0])]):
            thr_txt = (f"{lab[base]} {f4(j0['base'])} {'+' if j0['id'] != '②' else '−'} "
                       f"{(a.small_recall_gain if j0['id'] == '①' else a.small_ap50_gain if j0['id'] == '③' else a.max_drop):g}%p "
                       f"= {f4(j0['thr'])} (반올림 {j0['thr']:.3f})")
            cells = []
            for n in names:
                if n == base:
                    continue
                j = J[(sk, n)][i]
                cells.append(f"**{j['verdict']}** {f4(j['value'])} ({dpp(j['diff'], 2)}%p)")
            t.append(f"| {j0['id']} {j0['what']} | {thr_txt} | " + " | ".join(cells) + " |")
        return t

    md = [f"# {' · '.join(labels)} 비교 ({stamp})", "",
          f"- 평가: " + ", ".join(f"{lab[n]} = `eval_{n}` (모델 sha1 {EV[n]['info'].get('model_sha1')})" for n in names),
          f"- {SK} 분할 {META[K0]['n_img']:,}장 · 정답 {META[K0]['n_gt']:,}개 · 고정 신뢰도 {tau} (모두 같음, 07 metrics.csv 와 다시 채점한 값이 같음)",
          f"- 크기: 원본 해상도 면적. 소형 S = 32² 미만(07 기준), 그 안을 XS(16² 미만)·S(16²~32²)로 나눔(10 실패 분석과 같은 식). "
          "AP50 은 COCO 방식(그 크기 밖의 오검출은 무시)",
          "- Recall 차이 [95% 구간]: 차량+촬영일 그룹을 짝지어 부트스트랩 "
          f"{a.boot:,}번 (09 와 같은 방식). * = 구간이 0 을 포함하지 않음, ⚠ = 그룹 5개 미만",
          f"- 판정은 반올림하지 않은 값으로 함. 기준값을 소수 셋째 자리로 반올림한 값과 정확한 값 사이에 들면 '경계'", ""]
    for sk, title, _k, _p in sets:
        md += [f"## {title} (이미지 {META[sk]['n_img']:,}장, 정답 {META[sk]['n_gt']:,}개, 그룹 {META[sk]['n_groups']}개)"
               + (" — 참고" if sk != K0 else ""), ""]
        md += jtable(sk)
        md += ["", "**크기별 Recall**", "",
               "| 구분 | 정답 | " + " | ".join(lab[n] for n in names) + " | " + " | ".join(f"{lab[y]}−{lab[x]}" for x, y in pairs) + " |",
               "|---|---:|" + "---:|" * (len(names) + len(pairs))]
        for key, rk in ROWS:
            md.append(f"| {rk} | {R[(sk, base)][key]['n_gt']:,} | " + " | ".join(f3(R[(sk, n)][key]["recall"]) for n in names)
                      + " | " + " | ".join(dci(D[(sk, x, y, key)]) for x, y in pairs) + " |")
        md += ["", "**크기별 AP50**", "",
               "| 구분 | " + " | ".join(lab[n] for n in names) + " | " + " | ".join(f"{lab[y]}−{lab[x]}" for x, y in pairs) + " |",
               "|---|" + "---:|" * (len(names) + len(pairs))]
        for key, rk in ROWS:
            md.append(f"| {rk} | " + " | ".join(f3(R[(sk, n)][key]["ap50"]) for n in names)
                      + " | " + " | ".join(dpp(D[(sk, x, y, key)]["d_ap50"]) for x, y in pairs) + " |")
        md += ["", "전체 AP50-95 · Precision: " + " · ".join(
            f"{lab[n]} {f3(R[(sk, n)]['all']['ap50_95'])} · {f3(R[(sk, n)]['all']['precision'])}" for n in names), ""]
    md += ["## 파일", "", "- `compare3.csv` 위 표의 모든 값 (반올림 안 함), `compare3.json` 판정, `summary_kakao.txt` 단톡방용",
           f"- 조건별(시간대·날씨·도로·종류) 비교는 09 결과: " + ", ".join(f"`compare_{x}_vs_{y}/`" for x, y in pairs)]
    (out / "compare3.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    (out / "compare3.json").write_text(json.dumps({
        "created": stamp, "evals": names, "labels": labels, "base": base, "ref": ref, "conf": tau, "boot": a.boot,
        "targets": {"small_recall_gain_pp": a.small_recall_gain, "small_ap50_gain_pp": a.small_ap50_gain, "max_drop_pp": a.max_drop},
        "sets": {sk: {"title": t, "n_img": META[sk]["n_img"], "n_gt": META[sk]["n_gt"], "n_groups": META[sk]["n_groups"]}
                 for sk, t, _k, _p in sets},
        "judgments": {f"{sk}:{n}": J[(sk, n)] for (sk, n) in J},
        "rows": {f"{sk}:{n}": {k: {m: R[(sk, n)][k][m] for m in ("n_gt", "recall", "recall_lo", "recall_hi", "ap50", "precision")}
                               for k, _ in ROWS} for sk, _t, _k, _p in sets for n in names},
    }, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    k = [f"[비교] {' · '.join(labels)} · {stamp}",
         f"{SK} {META[K0]['n_img']:,}장, 신뢰도 {tau} (모두 같음)", "",
         f"■ 판정 ({lab[base]} 대비, 팀 목표)"]
    for i, j0 in enumerate(J[(K0, [n for n in names if n != base][0])]):
        k.append(f"{j0['id']} {j0['what']} (기준 {f4(j0['thr'])}, 반올림 {j0['thr']:.3f}): " + " · ".join(
            f"{lab[n]} {f4(J[(K0, n)][i]['value'])} ({dpp(J[(K0, n)][i]['diff'], 2)}%p) {J[(K0, n)][i]['verdict']}"
            for n in names if n != base))
    for metric, title in (("recall", "크기별 Recall"), ("ap50", "크기별 AP50")):
        k += ["", f"■ {title} ({' → '.join(labels)})"]
        for key, rk in ROWS:
            k.append(f"- {rk.replace('└ ', '')}: " + " → ".join(f3(R[(K0, n)][key][metric]) for n in names))
    if len(sets) > 1:
        sk = sets[1][0]
        k += ["", f"■ {sets[1][1]} (정답 {META[sk]['n_gt']:,}개, 그룹 {META[sk]['n_groups']}개, 참고)"]
        k.append("- 소형 Recall " + " → ".join(f3(R[(sk, n)]['S']['recall']) for n in names)
                 + " · 소형 AP50 " + " → ".join(f3(R[(sk, n)]['S']['ap50']) for n in names))
        k.append("- 판정 " + " · ".join(f"{lab[n]} " + "".join(f"{j['id']}{j['verdict']}" for j in J[(sk, n)])
                                       for n in names if n != base))
    k += ["", "* 판정은 반올림 안 한 값, '경계' = 반올림 기준과 정확한 기준 사이",
          f"표: {out / 'compare3.md'}"]
    kakao = "\n".join(k) + "\n"
    (out / "summary_kakao.txt").write_text(kakao, encoding="utf-8")
    print(kakao)
    print(f"[저장] {out}/ compare3.md, compare3.csv, compare3.json, summary_kakao.txt")


if __name__ == "__main__":
    main()
