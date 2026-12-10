#!/usr/bin/env python3
"""01b. 받을 이미지 묶음 고르기 - 라벨만 받은 상태에서 묶음별 낙하물·조건 분포를 보고 용량 안에서 고름

원리: 이미지 묶음(예: 5.Mainroad_M01.zip)은 같은 이름의 라벨 묶음과 1:1로 대응.
      날씨×시간대 칸마다 목표 장수(--cell-target)를 정하고, "아직 모자란 칸을 GB당 가장 많이 채우는"
      묶음부터 예산(--budget-gb)까지 고름. 그래서 야간·비·안개처럼 드문 조건이 든 묶음이 먼저 뽑힘.

사용:
  python data/01b_pick_image_zips.py --budget-gb 150
결과:
  work/meta/zip_stats.csv        묶음별 이미지·낙하물·조건 분포 (전체 데이터 기준)
  work/meta/image_keys.txt       받을 이미지 묶음 filekey (공백 구분, 다운로드 명령에 그대로 사용)
  work/meta/image_zips_plan.md   고른 묶음과 예상 장수
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import KO, TIMES, WEATHERS, default_work, write_csv  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--catalog", default=str(HERE / "aihub_178_toa_files.csv"))
    ap.add_argument("--budget-gb", type=float, default=150.0, help="이미지 묶음 용량 합계 상한")
    ap.add_argument("--cell-target", type=int, default=4000,
                    help="날씨×시간대 칸마다 모을 낙하물 이미지 목표 (학습 상한 + 검증·테스트 여유)")
    ap.add_argument("--include", default="", help="반드시 넣을 이미지 filekey (쉼표)")
    ap.add_argument("--exclude", default="", help="뺄 이미지 filekey (쉼표)")
    args = ap.parse_args()

    work = Path(args.work).expanduser()
    img_csv = work / "meta" / "images.csv"
    if not img_csv.exists():
        sys.exit(f"[오류] {img_csv} 가 없습니다. 라벨을 받은 뒤 01_build_index.py 를 먼저 실행하세요.")

    cat = list(csv.DictReader(open(args.catalog, encoding="utf-8")))
    label_of = {(r["split"], r["zip"]): r for r in cat if r["kind"] == "label"}
    zips = []
    for r in cat:
        if r["kind"] != "image":
            continue
        lab = label_of.get((r["split"], r["zip"]))
        zips.append({"img_key": r["key"], "label_key": lab["key"] if lab else "", "split": r["split"],
                     "road": r["road"], "zip": r["zip"], "size_gb": float(r["size_mb"]) / 1024})
    by_label = {z["label_key"]: z for z in zips}

    stats = {z["img_key"]: {"n": 0, "deb": 0, "cond": collections.Counter(), "time": collections.Counter(),
                            "objs": 0, "groups": set()} for z in zips}
    unmapped = 0
    total = collections.Counter()
    with open(img_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            z = by_label.get(r.get("label_key", ""))
            if z is None:
                unmapped += 1
                continue
            st = stats[z["img_key"]]
            st["n"] += 1
            nd = int(r["n_debris"] or 0)
            if nd > 0:
                st["deb"] += 1
                st["objs"] += nd
                st["cond"][r["cond"]] += 1
                st["time"][r["time"] or "Unknown"] += 1
                st["groups"].add(r["day_id"])
                total[r["cond"]] += 1
    if unmapped:
        print(f"[주의] 묶음을 알 수 없는 이미지 {unmapped:,}장 (label_key 없음). raw/labels/<filekey>/ 구조로 받았는지 확인하세요.")
    if sum(st["n"] for st in stats.values()) == 0:
        sys.exit("[오류] 묶음별로 연결된 이미지가 없습니다. 라벨을 묶음(filekey)별 폴더에 받아야 합니다.")

    # 묶음별 통계 저장 ------------------------------------------------------------
    rows = []
    for z in zips:
        st = stats[z["img_key"]]
        row = {**z, "size_gb": f"{z['size_gb']:.2f}", "n_images": st["n"], "n_debris_images": st["deb"],
               "n_debris_objects": st["objs"], "n_day_groups": len(st["groups"]),
               "mb_per_image": f"{z['size_gb'] * 1024 / st['n']:.2f}" if st["n"] else ""}
        for t in TIMES:
            row[f"deb_{t}"] = st["time"][t]
        rows.append(row)
    fields = ["img_key", "label_key", "split", "road", "zip", "size_gb", "n_images", "n_debris_images",
              "n_debris_objects", "n_day_groups", "mb_per_image", *[f"deb_{t}" for t in TIMES]]
    write_csv(work / "meta" / "zip_stats.csv", rows, fields)

    # 탐욕 선택 -------------------------------------------------------------------
    need = {c: args.cell_target for c in total}
    chosen, used = [], 0.0
    inc = {k.strip() for k in args.include.split(",") if k.strip()}
    exc = {k.strip() for k in args.exclude.split(",") if k.strip()}
    pool = [z for z in zips if stats[z["img_key"]]["deb"] > 0 and z["img_key"] not in exc]

    def take(z):
        nonlocal used
        chosen.append(z)
        used += z["size_gb"]
        for c, n in stats[z["img_key"]]["cond"].items():
            need[c] = max(0, need[c] - n)

    for z in [z for z in pool if z["img_key"] in inc]:
        take(z)
    while True:
        best, best_score = None, 0.0
        for z in pool:
            if z in chosen or used + z["size_gb"] > args.budget_gb:
                continue
            gain = sum(min(need[c], n) for c, n in stats[z["img_key"]]["cond"].items())
            score = gain / max(z["size_gb"], 0.05)
            if gain > 0 and score > best_score:
                best, best_score = z, score
        if best is None:
            break
        take(best)

    got = collections.Counter()
    for z in chosen:
        got.update(stats[z["img_key"]]["cond"])
    n_img = sum(stats[z["img_key"]]["n"] for z in chosen)
    n_deb = sum(stats[z["img_key"]]["deb"] for z in chosen)

    keys = " ".join(z["img_key"] for z in chosen)
    (work / "meta" / "image_keys.txt").write_text(keys + "\n", encoding="utf-8")

    # 보고서 -----------------------------------------------------------------------
    def table(counter):
        head = "| 날씨 \\ 시간대 | " + " | ".join(f"{KO[t]}({t})" for t in TIMES) + " | 합계 |"
        out = [head, "|" + "---|" * (len(TIMES) + 2)]
        for w in WEATHERS + ["Unknown"]:
            vals = [counter.get(f"{w}-{t}", 0) for t in TIMES]
            if w == "Unknown" and not any(vals):
                continue
            out.append(f"| {KO.get(w, w)}({w}) | " + " | ".join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |")
        tot = [sum(counter.get(f"{w}-{t}", 0) for w in WEATHERS + ["Unknown"]) for t in TIMES]
        out.append("| **합계** | " + " | ".join(f"**{v:,}**" for v in tot) + f" | **{sum(tot):,}** |")
        return out

    md = [f"# 받을 이미지 묶음 계획 (예산 {args.budget_gb:.0f}GB, 칸별 목표 {args.cell_target:,}장)", "",
          f"- 고른 묶음 {len(chosen)}개, 용량 **{used:.1f}GB**, 이미지 약 {n_img:,}장 (낙하물 있는 장 {n_deb:,})",
          f"- filekey: `{keys}`", "",
          "## 전체 데이터의 낙하물 이미지 수 (라벨 기준, 날씨 × 시간대)", "", *table(total), "",
          "## 고른 묶음으로 받게 될 낙하물 이미지 수", "", *table(got), "",
          "## 고른 묶음", "", "| filekey | 묶음 | 구분 | GB | 이미지 | 낙하물 이미지 | 밤 | 일출 | 일몰 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for z in chosen:
        st = stats[z["img_key"]]
        md.append(f"| {z['img_key']} | {z['zip']} | {z['split']} | {z['size_gb']:.1f} | {st['n']:,} | {st['deb']:,} | "
                  f"{st['time']['Night']:,} | {st['time']['Sunrise']:,} | {st['time']['Sunset']:,} |")
    (work / "meta" / "image_zips_plan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[저장] {work}/meta/image_keys.txt, image_zips_plan.md, zip_stats.csv")


if __name__ == "__main__":
    main()
