#!/usr/bin/env python3
"""09. 두 평가 비교 - 07 결과 두 개(work/reports/eval_<a>/, eval_<b>/)를 행마다 나란히 놓고 차이(b - a)를 계산

- AP50·AP50-95·Precision: 두 metrics.csv 의 값과 차이(%p)
- Recall: 차이(%p)와 95% 신뢰구간. 두 평가가 같은 이미지·같은 정답이면 차량+촬영일 그룹을 짝지어 부트스트랩
  (같은 그룹을 양쪽에 같이 뽑으므로, 각자의 구간이 겹치는지 보는 것보다 정확함)
- 두 평가의 고정 신뢰도·이미지 목록이 다르면 경고 (같은 기준이 아니면 Recall·Precision 비교는 의미가 없음)

사용 (프로젝트 폴더에서, 표준 라이브러리 + numpy):
  python train/09_compare.py --a b1v1_val --b b1_val        a = 기준, b = 비교 대상 (eval_ 뒤의 이름)
결과: work/reports/compare_<a>_vs_<b>/  compare.md, compare.csv, summary_kakao.txt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))  # common.py
from common import DEBRIS_TYPES, KO, default_work, iter_csv, write_csv  # noqa: E402

DIMS = [("all", "전체"), ("time", "시간대"), ("weather", "날씨"), ("cond", "날씨×시간대"), ("road", "도로"),
        ("size", "크기"), ("cls", "종류")]
IMAGE_DIMS = ("time", "weather", "cond", "road")
SIZES = ["S", "M", "L"]
CLS = list(DEBRIS_TYPES)
NUM = ("n_images", "n_gt", "n_missed", "ap50", "ap50_95", "recall", "recall_lo", "recall_hi", "precision", "n_groups",
       "few_groups")
FEW_GROUPS = 5


def ko(v: str) -> str:
    return KO.get(v, v)


def label_of(dim: str, key: str) -> str:
    if dim == "all":
        return "전체"
    if dim == "cond":
        w, t = key.split("-", 1)
        return f"{ko(w)}·{ko(t)}"
    if dim == "size":
        return f"{ko(key)}({key})"
    return ko(key)


def fnum(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load_eval(d: Path):
    if not (d / "metrics.csv").exists():
        sys.exit(f"[오류] {d}/metrics.csv 가 없습니다. 07_eval.py 를 먼저 실행하세요.")
    rows = {}
    order = []
    cols = ("dim", "key", *NUM)
    for r in iter_csv(d / "metrics.csv", cols):
        rec = dict(zip(cols, r))
        for k in NUM:
            rec[k] = fnum(rec[k])
        rows[(rec["dim"], rec["key"])] = rec
        order.append((rec["dim"], rec["key"]))
    info = json.loads((d / "eval_info.json").read_text(encoding="utf-8")) if (d / "eval_info.json").exists() else {}
    gt = np.load(d / "gt_det.npz", allow_pickle=False) if (d / "gt_det.npz").exists() else None
    return rows, order, info, gt


def pct(v: float) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:.3f}"


def dpp(v: float) -> str:  # 차이를 %p 로
    return "-" if v is None or math.isnan(v) else f"{v * 100:+.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--a", required=True, help="기준 평가 이름 (work/reports/eval_<a>/)")
    ap.add_argument("--b", required=True, help="비교할 평가 이름 (work/reports/eval_<b>/)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    rep = Path(args.work).expanduser() / "reports"
    A, B = rep / f"eval_{args.a}", rep / f"eval_{args.b}"
    ra, oa, ia, ga = load_eval(A)
    rb, ob, ib, gb = load_eval(B)
    out = rep / f"compare_{args.a}_vs_{args.b}"
    out.mkdir(parents=True, exist_ok=True)

    warn = []
    if ia.get("conf") != ib.get("conf"):
        warn.append(f"고정 신뢰도가 다릅니다 ({ia.get('conf')} vs {ib.get('conf')}): Recall·Precision 차이는 같은 기준이 아님")
    if ia.get("names_sha1") != ib.get("names_sha1"):
        warn.append("평가한 이미지 목록이 다릅니다: 차이가 모델 차이만은 아님")
    paired = (ga is not None and gb is not None and ga["names"].tolist() == gb["names"].tolist()
              and np.array_equal(ga["g_img"], gb["g_img"]) and np.allclose(ga["g_xyxy"], gb["g_xyxy"]))
    if not paired:
        warn.append("두 평가의 정답이 짝지어지지 않아(gt_det.npz 없음 또는 다름) Recall 차이의 신뢰구간을 계산하지 않음")

    masks = {}
    if paired:
        g_img = ga["g_img"]
        masks[("all", "all")] = np.ones(len(g_img), bool)
        for dim in IMAGE_DIMS:
            vals = ga[f"attr_{dim}"][g_img]
            for key in set(vals.tolist()):
                masks[(dim, key)] = vals == key
        for s, name in enumerate(SIZES):
            masks[("size", name)] = ga["g_size"] == s
        for c, name in enumerate(CLS):
            masks[("cls", name)] = ga["g_cls"] == c
        grp = ga["group"][g_img]
        det_a, det_b = ga["det"].astype(bool), gb["det"].astype(bool)

    def paired_ci(dim, key):
        m = masks.get((dim, key))
        if m is None or not m.any() or args.boot <= 0:
            return float("nan"), float("nan"), 0
        _, inv = np.unique(grp[m], return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        da = np.bincount(inv, weights=det_a[m].astype(np.float64))
        db = np.bincount(inv, weights=det_b[m].astype(np.float64))
        k = len(n)
        idx = np.random.default_rng(zlib.crc32(f"{dim}:{key}".encode())).integers(0, k, size=(args.boot, k))
        d = (db[idx].sum(1) - da[idx].sum(1)) / n[idx].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(lo), float(hi), k

    rows = []
    for key in oa + [k for k in ob if k not in ra]:
        a, b = ra.get(key), rb.get(key)
        if a is None or b is None:
            continue
        lo, hi, k = paired_ci(*key) if paired else (float("nan"), float("nan"), int(a["n_groups"]))
        rows.append({"dim": key[0], "key": key[1], "label": label_of(*key), "n_gt": int(a["n_gt"]),
                     "ap50_a": a["ap50"], "ap50_b": b["ap50"], "d_ap50": b["ap50"] - a["ap50"],
                     "ap50_95_a": a["ap50_95"], "ap50_95_b": b["ap50_95"], "d_ap50_95": b["ap50_95"] - a["ap50_95"],
                     "recall_a": a["recall"], "recall_b": b["recall"], "d_recall": b["recall"] - a["recall"],
                     "d_recall_lo": lo, "d_recall_hi": hi,
                     "sig": int(not math.isnan(lo) and (lo > 0 or hi < 0)),
                     "precision_a": a["precision"], "precision_b": b["precision"],
                     "d_precision": b["precision"] - a["precision"], "n_groups": k, "few_groups": int(0 < k < FEW_GROUPS)})
    write_csv(out / "compare.csv", rows, list(rows[0].keys()) if rows else ["dim"])

    def dci(r) -> str:
        s = dpp(r["d_recall"])
        if not math.isnan(r["d_recall_lo"]):
            s += f" [{dpp(r['d_recall_lo'])}~{dpp(r['d_recall_hi'])}]" + (" *" if r["sig"] else "")
        return s + (" ⚠" if r["few_groups"] else "")

    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [f"# 평가 비교: {args.a} → {args.b} ({stamp})", "",
          f"- 기준 a: `eval_{args.a}` (모델 `{ia.get('model')}`, sha1 {ia.get('model_sha1')}, 신뢰도 {ia.get('conf')})",
          f"- 비교 b: `eval_{args.b}` (모델 `{ib.get('model')}`, sha1 {ib.get('model_sha1')}, 신뢰도 {ib.get('conf')})",
          f"- 이미지 {ia.get('n_images', 0):,}장, 정답 박스 {ia.get('n_gt', 0):,}개. 차이 = b - a (%p)",
          "- Recall 차이 구간: " + (f"차량+촬영일 그룹을 짝지어 부트스트랩 {args.boot:,}번, 95%. * = 구간이 0 을 포함하지 않음, "
                                   f"⚠ = 그룹 {FEW_GROUPS}개 미만" if paired else "계산 안 함 (정답이 짝지어지지 않음)")]
    md += [f"- **주의**: {w}" for w in warn]
    head = "| 구분 | 정답 | AP50 a→b | 차이 | AP50-95 a→b | 차이 | Recall a→b | 차이 (95% 구간) | Precision a→b | 차이 |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for dim, title in DIMS:
        rs = [r for r in rows if r["dim"] == dim]
        if not rs:
            continue
        md += ["", f"## {title}", "", head, sep]
        for r in rs:
            md.append(f"| {r['label']} | {r['n_gt']:,} | {pct(r['ap50_a'])}→{pct(r['ap50_b'])} | {dpp(r['d_ap50'])} | "
                      f"{pct(r['ap50_95_a'])}→{pct(r['ap50_95_b'])} | {dpp(r['d_ap50_95'])} | "
                      f"{pct(r['recall_a'])}→{pct(r['recall_b'])} | {dci(r)} | "
                      f"{pct(r['precision_a'])}→{pct(r['precision_b'])} | {dpp(r['d_precision'])} |")
    (out / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    by = {(r["dim"], r["key"]): r for r in rows}
    allr = by.get(("all", "all"))
    k = [f"[평가 비교] {args.a} → {args.b} · {stamp}",
         f"검증 {ia.get('n_images', 0):,}장, 신뢰도 {ib.get('conf')}" + (" (양쪽 같음)" if ia.get("conf") == ib.get("conf") else " (다름! 주의)"),
         ""]
    if allr:
        k.append(f"■ 전체: AP50 {pct(allr['ap50_a'])}→{pct(allr['ap50_b'])} ({dpp(allr['d_ap50'])}%p) · "
                 f"AP50-95 {pct(allr['ap50_95_a'])}→{pct(allr['ap50_95_b'])} ({dpp(allr['d_ap50_95'])}%p)")
        k.append(f"  Recall {pct(allr['recall_a'])}→{pct(allr['recall_b'])} ({dci(allr)}) · "
                 f"Precision {pct(allr['precision_a'])}→{pct(allr['precision_b'])} ({dpp(allr['d_precision'])}%p)")
    for dim in ("time", "weather"):
        rs = [r for r in rows if r["dim"] == dim and r["n_gt"]]
        if rs:
            k += ["", f"■ {dict(DIMS)[dim]}별 Recall 차이 %p (95% 구간) · AP50 차이"]
            k += [f"- {r['label']}: {dci(r)} · AP50 {dpp(r['d_ap50'])}" for r in rs]
    for dim in ("size", "cls"):
        rs = [r for r in rows if r["dim"] == dim]
        if rs:
            k.append("")
            k.append(f"■ {dict(DIMS)[dim]}별 Recall 차이 %p: " + " · ".join(f"{r['label']} {dpp(r['d_recall'])}" for r in rs))
    k += ["", "* = 95% 구간이 0을 포함하지 않음, ⚠ = 그룹 5개 미만"] + [f"주의: {w}" for w in warn]
    k.append(f"표: work/reports/compare_{args.a}_vs_{args.b}/compare.md")
    kakao = "\n".join(k) + "\n"
    (out / "summary_kakao.txt").write_text(kakao, encoding="utf-8")
    print(kakao)
    print(f"[저장] {out}/ compare.md, compare.csv, summary_kakao.txt")


if __name__ == "__main__":
    main()
