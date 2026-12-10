#!/usr/bin/env python3
"""01. 인덱스 만들기 - 라벨 전체를 읽어 이미지·객체 메타데이터 CSV를 만듦

사용:
  python data/01_build_index.py --raw raw      (프로젝트 폴더에서 실행)
옵션:
  --bbox-format auto|xywh|xyxy   숫자 4개 박스의 형식 (기본 auto: 표본으로 판정)
  --debris box,cone,sign,garbage,stone   낙하물로 볼 종류 (기본: 5종 전부)
결과:
  work/meta/images.csv    이미지 1장 = 1행 (날씨·시간대·도로·영상 ID·낙하물 수 ...)
  work/meta/objects.csv   박스 1개 = 1행 (원본 클래스, 종류, 좌표, 크기 구간 ...)
  work/meta/classes.csv   클래스별 박스·이미지 수
  work/meta/index_report.txt
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEBRIS_TYPES, IMG_EXTS, aihub_split_of, class_short, cond_of,  # noqa: E402
                    decide_bbox_format, default_work, norm_cond, parse_debris_arg, parse_label_file,
                    parse_name, size_bucket, to_xyxy, write_csv)

IMAGE_FIELDS = [
    "image", "split", "group_id", "cond", "weather", "time", "road", "region",
    "n_debris", "n_debris_S", "n_debris_M", "n_debris_L", *[f"n_{k}" for k in DEBRIS_TYPES], "n_other",
    "debris_types", "min_debris_area", "width", "height",
    "video_id", "day_id", "session_id", "vehicle", "device", "date", "clock", "cam", "deid", "frame",
    "aihub_split", "label_key", "img_key", "has_image", "img_path", "img_rel", "label_srcs",
]
OBJECT_FIELDS = [
    "image", "obj_idx", "cls_orig", "cls", "is_debris", "x1", "y1", "x2", "y2", "w", "h", "area", "size",
    "weather", "time", "src",
]


def key_of(path: Path, roots) -> str:
    """raw/labels/36679/... 처럼 묶음(filekey)별 폴더에 받았으면 그 번호"""
    for root in roots:
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            continue
        for part in parts[:-1]:
            if part.isdigit() and 4 <= len(part) <= 6:
                return part
    return ""


def _parse_one(path: str):
    try:
        return path, parse_label_file(path), ""
    except Exception as e:  # noqa: BLE001
        return path, [], repr(e)[:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, nargs="+", help="AI Hub 데이터 폴더 (여러 개 가능)")
    ap.add_argument("--images", nargs="*", default=None, help="이미지가 다른 곳에 있으면 그 폴더 (기본: --raw)")
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--bbox-format", default="auto", choices=["auto", "xywh", "xyxy"])
    ap.add_argument("--debris", default=None, help="낙하물 종류 (쉼표 구분). 기본: box,cone,sign,garbage,stone")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args()

    t0 = time.time()
    work = Path(args.work).expanduser().resolve()
    meta_dir = work / "meta"
    debris = parse_debris_arg(args.debris)
    roots = [Path(r).expanduser().resolve() for r in args.raw]
    img_roots = [Path(r).expanduser().resolve() for r in (args.images or args.raw)]

    def outside_work(p: Path) -> bool:
        return work not in p.parents

    # 1) 파일 목록 --------------------------------------------------------------
    print("[1/4] 파일 목록 수집 ...", flush=True)
    labels, img_index, dup_names = [], {}, 0
    rel_of, img_key = {}, {}
    for root in roots:
        for dp, _dn, fns in os.walk(root, followlinks=True):
            for fn in fns:
                if fn.lower().endswith((".xml", ".json")):
                    p = Path(dp) / fn
                    if outside_work(p):
                        labels.append(str(p))
    for root in img_roots:
        for dp, _dn, fns in os.walk(root, followlinks=True):
            for fn in fns:
                if fn.lower().endswith(IMG_EXTS):
                    p = Path(dp) / fn
                    if not outside_work(p):
                        continue
                    if fn in img_index and img_index[fn] != p:
                        dup_names += 1
                        continue
                    img_index[fn] = p
                    rel_of[fn] = str(p.relative_to(root))
                    img_key[fn] = key_of(p, img_roots)
    stem_index = {Path(k).stem: k for k in img_index}
    print(f"      라벨 파일 {len(labels):,}개, 이미지 파일 {len(img_index):,}개", flush=True)
    if not labels:
        sys.exit("[오류] 라벨 파일(.xml/.json)이 없습니다. --raw 경로와 압축 해제를 확인하세요.")

    # 2) 라벨 파싱 (병렬) -------------------------------------------------------
    print(f"[2/4] 라벨 파싱 (프로세스 {args.workers}개) ...", flush=True)
    merged: dict[str, dict] = {}
    fails = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for path, recs, err in ex.map(_parse_one, labels, chunksize=32):
            done += 1
            if err:
                fails.append((path, err))
            elif not recs:
                fails.append((path, "이미지 레코드 없음"))
            for r in recs:
                m = merged.get(r["image"])
                if m is None:
                    m = merged[r["image"]] = {"width": None, "height": None, "boxes": [], "meta": {},
                                              "srcs": [], "aihub": aihub_split_of(Path(path)),
                                              "key": key_of(Path(path), roots)}
                m["width"] = m["width"] or r["width"]
                m["height"] = m["height"] or r["height"]
                for k, v in r["meta"].items():
                    m["meta"].setdefault(k, v)
                m["boxes"].extend(r["boxes"])
                if len(m["srcs"]) < 4:
                    m["srcs"].append(os.path.basename(path))
            if done % 2000 == 0:
                print(f"      {done:,}/{len(labels):,} 파일, 이미지 {len(merged):,}장", flush=True)

    # 3) 박스 형식 결정 ---------------------------------------------------------
    sample = []
    for m in merged.values():
        if any(b[1] == "list4" for b in m["boxes"]):
            sample.append({"width": m["width"], "height": m["height"], "boxes": m["boxes"]})
            if len(sample) >= 5000:
                break
    auto_fmt, ev = decide_bbox_format(sample)
    fmt = args.bbox_format if args.bbox_format != "auto" else ("xyxy" if auto_fmt == "xyxy" else "xywh")
    print(f"[3/4] 숫자 4개 박스 형식: 자동판정={auto_fmt} 근거={ev} -> 사용={fmt}", flush=True)

    # 4) 행 만들기 --------------------------------------------------------------
    print("[4/4] CSV 작성 ...", flush=True)
    img_rows, obj_rows = [], []
    cls_box = collections.Counter()
    cls_img = collections.Counter()
    cond_conflict = collections.Counter()
    dropped = 0
    for name in sorted(merged):
        m = merged[name]
        d = parse_name(name)
        for kind in ("weather", "time"):
            mv = norm_cond(m["meta"].get(kind), kind)
            if not d[kind] and mv:
                d[kind] = mv
            elif d[kind] and mv and d[kind] != mv:
                cond_conflict[kind] += 1
        W, H = m["width"], m["height"]
        path = img_index.get(name)
        if path is None and Path(name).stem in stem_index:
            path = img_index[stem_index[Path(name).stem]]
        seen = set()
        counts = collections.Counter()
        areas = []
        types = set()
        k = 0
        for b in m["boxes"]:
            x1, y1, x2, y2 = to_xyxy(b, fmt)
            if W and H:
                x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
                y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                dropped += 1
                continue
            key = (b[0], round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))
            if key in seen:
                continue
            seen.add(key)
            short = class_short(b[0])
            is_deb = short in debris
            area = w * h
            sz = size_bucket(area)
            cls_box[(b[0], short)] += 1
            if is_deb:
                counts[short] += 1
                counts[f"S_{sz}"] += 1
                areas.append(area)
                types.add(short)
            else:
                counts["other"] += 1
            obj_rows.append({
                "image": name, "obj_idx": k, "cls_orig": b[0], "cls": short, "is_debris": int(is_deb),
                "x1": f"{x1:.1f}", "y1": f"{y1:.1f}", "x2": f"{x2:.1f}", "y2": f"{y2:.1f}",
                "w": f"{w:.1f}", "h": f"{h:.1f}", "area": f"{area:.0f}", "size": sz,
                "weather": d["weather"], "time": d["time"], "src": b[6],
            })
            k += 1
        for (lab, short) in {(b[0], class_short(b[0])) for b in m["boxes"]}:
            cls_img[(lab, short)] += 1
        n_deb = sum(counts[t] for t in debris)
        row = {
            "image": name, "split": "", "group_id": "", "cond": cond_of(d["weather"], d["time"]),
            "weather": d["weather"], "time": d["time"], "road": d["road"], "region": d["region"],
            "n_debris": n_deb, "n_debris_S": counts["S_S"], "n_debris_M": counts["S_M"], "n_debris_L": counts["S_L"],
            "n_other": counts["other"], "debris_types": ";".join(sorted(types)),
            "min_debris_area": f"{min(areas):.0f}" if areas else "",
            "width": W or "", "height": H or "",
            "aihub_split": m["aihub"], "label_key": m["key"], "img_key": img_key.get(path.name, "") if path else "",
            "has_image": int(path is not None),
            "img_path": str(path) if path else "", "img_rel": rel_of.get(path.name, "") if path else "",
            "label_srcs": ";".join(m["srcs"]),
        }
        for t in DEBRIS_TYPES:
            row[f"n_{t}"] = counts[t]
        for f in ("video_id", "day_id", "session_id", "vehicle", "device", "date", "clock", "cam", "deid", "frame"):
            row[f] = d[f]
        img_rows.append(row)

    write_csv(meta_dir / "images.csv", img_rows, IMAGE_FIELDS)
    write_csv(meta_dir / "objects.csv", obj_rows, OBJECT_FIELDS)
    cls_rows = [{"cls_orig": lab, "cls": short, "is_debris": int(short in debris),
                 "n_boxes": n, "n_images": cls_img[(lab, short)]} for (lab, short), n in cls_box.most_common()]
    write_csv(meta_dir / "classes.csv", cls_rows, ["cls_orig", "cls", "is_debris", "n_boxes", "n_images"])

    # 보고서 ---------------------------------------------------------------------
    n_img = len(img_rows)
    n_deb_img = sum(1 for r in img_rows if r["n_debris"] > 0)
    n_has = sum(r["has_image"] for r in img_rows)
    unk = sum(1 for r in img_rows if not r["weather"] or not r["time"])
    rep = [
        f"라벨 파일 {len(labels):,}개 (읽기 실패 {len(fails)}개)",
        f"이미지 {n_img:,}장 (낙하물 있음 {n_deb_img:,}장, 이미지 파일 있음 {n_has:,}장)",
        f"박스 {len(obj_rows):,}개 (낙하물 {sum(int(o['is_debris']) for o in obj_rows):,}개, 크기 0이라 버림 {dropped})",
        f"낙하물 종류: {debris}",
        f"숫자 4개 박스 형식: 자동판정={auto_fmt} 근거={ev} -> 사용={fmt}",
        f"날씨/시간대 미상 이미지: {unk:,}장, 파일명-라벨 메타 불일치: {dict(cond_conflict)}",
        f"이름이 같은 이미지 파일(두 번째부터 무시): {dup_names}",
        "",
        "클래스별 박스 수:",
    ]
    rep += [f"  {r['n_boxes']:>9,}  {r['cls_orig']!r:55s} -> {r['cls']}{' [낙하물]' if r['is_debris'] else ''}"
            for r in cls_rows[:40]]
    rep += ["", "시간대 x 날씨 (낙하물 있는 이미지 수):"]
    tab = collections.Counter((r["time"] or "?", r["weather"] or "?") for r in img_rows if r["n_debris"] > 0)
    for t in sorted({k[0] for k in tab}):
        rep.append(f"  {t:8s} " + "  ".join(f"{w}={n:,}" for (tt, w), n in sorted(tab.items()) if tt == t))
    if fails:
        rep += ["", "읽기 실패 예:"] + [f"  {p}: {e}" for p, e in fails[:10]]
    rep.append(f"\n소요 {time.time() - t0:.0f}초")
    text = "\n".join(rep)
    print("\n" + text)
    (meta_dir / "index_report.txt").write_text(text + "\n", encoding="utf-8")
    (meta_dir / "index_config.json").write_text(json.dumps(
        {"raw": [str(r) for r in roots], "bbox_format": fmt, "bbox_auto": auto_fmt, "debris": debris},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[저장] {meta_dir}/images.csv, objects.csv, classes.csv, index_report.txt")


if __name__ == "__main__":
    main()
