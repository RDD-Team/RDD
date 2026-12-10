#!/usr/bin/env python3
"""03. B1 학습용 부분 집합 - 학습 분할에서 날씨×시간대 조건별로 고르게 뽑음

- 칸(날씨×시간대)마다 상한을 두고 물 채우기 방식으로 배분: 적은 칸은 전부, 많은 칸은 상한까지
- 칸 안에서는 그룹(차량+촬영일) -> 클립(차량+촬영일+촬영시각+카메라 = 영상 1개) -> 프레임 등간격 순으로 고르게 뽑음
  (파일명의 '번호'는 이미지마다 달라서 영상 구분에 못 씀. 2026-11-10 수정 전에는 이름순 뒤쪽 차량만 뽑히는 치우침이 있었음)
- 낙하물 없는 배경 이미지를 조금(기본 5%) 섞어 오검출을 줄임
- 이 원본 집합은 B1·B3·제안이 모두 같이 씀 (B3·제안은 여기에 합성 이미지를 더함)

사용:
  python data/03_b1_subset.py --n 20000
결과:
  work/splits/b1_train.txt      B1 학습 이미지
  work/splits/val_monitor.txt   학습 중 검증용 (검증 분할에서 조건별로 고르게, 기본 3,000장)
  work/reports/b1_subset.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import KO, TIMES, WEATHERS, default_work, write_list  # noqa: E402


def waterfill(counts: dict, total: int) -> dict:
    """counts의 합이 total을 넘으면 공통 상한 cap을 찾아 min(count, cap)으로 배분 (합 = total)
    칸(날씨×시간대) 배분에만 씀. 상한에 걸린 칸에서 1씩 덜어내는 순서가 이름순이라, 칸 안 배분에는 waterfill_rand 를 씀"""
    if total >= sum(counts.values()):
        return dict(counts)
    lo, hi = 0, max(counts.values())
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in counts.values()) >= total:
            hi = mid
        else:
            lo = mid + 1
    q = {k: min(c, lo) for k, c in counts.items()}
    extra = sum(q.values()) - total
    for k in sorted((k for k in q if q[k] == lo), key=str):
        if extra <= 0:
            break
        q[k] -= 1
        extra -= 1
    return q


def waterfill_rand(counts: dict, total: int, rng) -> dict:
    """waterfill 과 같은 배분이지만, 상한에 걸린 곳에서 1씩 덜어낼 곳을 seed 고정 무작위로 고름
    (이름순으로 덜면 이름 뒤쪽 그룹·클립만 남는 치우침이 생김)"""
    if total >= sum(counts.values()):
        return dict(counts)
    lo, hi = 0, max(counts.values())
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in counts.values()) >= total:
            hi = mid
        else:
            lo = mid + 1
    q = {k: min(c, lo) for k, c in counts.items()}
    extra = sum(q.values()) - total
    at_cap = sorted((k for k in q if q[k] == lo), key=str)
    for i in rng.sample(range(len(at_cap)), extra):
        q[at_cap[i]] -= 1
    return q


def group_of(r) -> str:
    return r.get("group_id") or r.get("day_id") or r["video_id"]


def clip_of(r) -> str:
    """영상 1개 = 차량+촬영일+촬영시각+카메라"""
    if r.get("date") and r.get("clock"):
        return f"{r['vehicle']}_{r['date']}_{r['clock']}_{r['cam']}"
    return r["video_id"]


def frame_no(r) -> int:
    try:
        return int(r["frame"])
    except (TypeError, ValueError):
        return 0


def spread(items: list, m: int) -> list:
    """정렬된 목록에서 m개를 등간격으로"""
    k = len(items)
    if m >= k:
        return list(items)
    if m <= 0:
        return []
    if m == 1:
        return [items[k // 2]]
    return [items[round(i * (k - 1) / (m - 1))] for i in range(m)]


def spread_pick(rows: list, q: int, rng) -> list:
    """한 칸 안에서 q장: 그룹 -> 클립 -> 프레임 등간격. 그룹·클립 단계는 물 채우기(동점은 무작위)"""
    by_g = collections.defaultdict(list)
    for r in rows:
        by_g[group_of(r)].append(r)
    out = []
    gq = waterfill_rand({g: len(by_g[g]) for g in sorted(by_g)}, q, rng)
    for g in sorted(gq):
        if not gq[g]:
            continue
        by_c = collections.defaultdict(list)
        for r in by_g[g]:
            by_c[clip_of(r)].append(r)
        cq = waterfill_rand({c: len(by_c[c]) for c in sorted(by_c)}, gq[g], rng)
        for c in sorted(cq):
            frames = sorted(by_c[c], key=lambda r: (frame_no(r), r["image"]))
            out += spread(frames, cq[c])
    return out


def pick(rows: list, n: int, key, rng) -> tuple[list, dict, dict]:
    """rows를 key(칸)별로 물 채우기 배분(칸별 장수) -> 칸 안에서 그룹 -> 클립 -> 프레임 등간격으로 고르게"""
    by_cell = collections.defaultdict(list)
    for r in rows:
        by_cell[key(r)].append(r)
    avail = {c: len(v) for c, v in by_cell.items()}
    quota = waterfill(avail, n)
    out = []
    for c, q in quota.items():
        out += spread_pick(by_cell[c], q, rng)
    return out, avail, quota


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--n", type=int, default=20000, help="B1 학습에 쓸 낙하물 이미지 수")
    ap.add_argument("--bg-frac", type=float, default=0.05, help="배경(낙하물 없는) 이미지 비율")
    ap.add_argument("--val-n", type=int, default=3000, help="학습 중 검증용 낙하물 이미지 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-missing", action="store_true",
                    help="이미지를 아직 안 받은 행도 포함 (계획용. 기본은 받은 이미지만)")
    args = ap.parse_args()

    work = Path(args.work).expanduser()
    with open(work / "meta" / "images.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"]]
    if not rows:
        sys.exit("[오류] 분할된 이미지가 없습니다. 02_split.py --include-missing 을 먼저 실행하세요.")
    if not args.include_missing:
        n_all = len(rows)
        rows = [r for r in rows if str(r.get("has_image", "")) == "1"]
        print(f"이미지를 받은 행만 사용: {len(rows):,}장 / 분할된 전체 {n_all:,}장")
        if not rows:
            sys.exit("[오류] 이미지를 받은 행이 없습니다. 다운로드 후 01_build_index.py → 02_split.py --include-missing 을 다시 실행하세요.")
    rng = random.Random(args.seed)
    cell = lambda r: r["cond"]  # noqa: E731

    def is_deb(r):
        return int(r["n_debris"] or 0) > 0

    train_deb = [r for r in rows if r["split"] == "train" and is_deb(r)]
    train_bg = [r for r in rows if r["split"] == "train" and not is_deb(r)]
    sel, avail, quota = pick(train_deb, args.n, cell, rng)
    n_bg = round(len(sel) * args.bg_frac / (1 - args.bg_frac)) if args.bg_frac > 0 else 0
    bg, _, _ = pick(train_bg, n_bg, lambda r: "bg", rng)
    b1 = sorted({r["image"] for r in sel + bg})

    val_deb = [r for r in rows if r["split"] == "val" and is_deb(r)]
    val_bg = [r for r in rows if r["split"] == "val" and not is_deb(r)]
    vsel, vavail, vquota = pick(val_deb, args.val_n, cell, rng)
    vbg, _, _ = pick(val_bg, round(len(vsel) * args.bg_frac / (1 - args.bg_frac)), lambda r: "bg", rng)
    vmon = sorted({r["image"] for r in vsel + vbg})

    sp = work / "splits"
    h1 = write_list(sp / "b1_train.txt", b1)
    h2 = write_list(sp / "val_monitor.txt", vmon)
    (sp / "b1_subset.json").write_text(json.dumps({
        "n": args.n, "bg_frac": args.bg_frac, "val_n": args.val_n, "seed": args.seed,
        "b1_train": {"images": len(b1), "debris_images": len(sel), "background": len(bg), "sha1": h1},
        "val_monitor": {"images": len(vmon), "debris_images": len(vsel), "background": len(vbg), "sha1": h2},
        "cap_per_cell": max(quota.values()) if quota else 0,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    cap = max(quota.values()) if quota else 0
    md = [f"# B1 학습용 부분 집합", "",
          f"- 학습 분할 낙하물 이미지 {len(train_deb):,}장 중 **{len(sel):,}장** + 배경 {len(bg):,}장 = **{len(b1):,}장**",
          f"- 칸(날씨×시간대)당 상한 {cap:,}장 (적은 칸은 전부 사용)",
          f"- 학습 중 검증용: 검증 분할 낙하물 {len(val_deb):,}장 중 {len(vsel):,}장 + 배경 {len(vbg):,}장", "",
          "| 날씨 \\ 시간대 | " + " | ".join(f"{KO[t]}" for t in TIMES) + " |", "|---|" + "---|" * len(TIMES)]
    for w in WEATHERS + ["Unknown"]:
        cells = [f"{w}-{t}" for t in TIMES]
        if not any(avail.get(c) for c in cells):
            continue
        md.append(f"| {KO.get(w, w)} | " + " | ".join(
            f"{quota.get(c, 0):,} / {avail.get(c, 0):,}" for c in cells) + " |")
    md += ["", "칸 값: 뽑은 장수 / 학습 분할에 있는 장수"]
    (work / "reports").mkdir(parents=True, exist_ok=True)
    (work / "reports" / "b1_subset.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[저장] {sp}/b1_train.txt ({len(b1):,}장), val_monitor.txt ({len(vmon):,}장)")


if __name__ == "__main__":
    main()
