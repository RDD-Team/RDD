#!/usr/bin/env python3
"""00. 받은 데이터 점검 - 폴더 구조, 라벨 형식, 클래스 이름, 파일명 파싱이 맞는지 확인

사용:
  python data/00_inspect.py --raw raw      (프로젝트 폴더에서 실행)
결과: work/meta/inspect_report.txt (이 파일을 Claude에게 보내면 파서가 맞는지 확인해 줌)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_DEBRIS, IMG_EXTS, class_short, decide_bbox_format, default_work,  # noqa: E402
                    parse_label_file, parse_name)


def _shrink(obj, depth=0):
    """미리보기용: 긴 리스트는 앞 2개만, 깊이 제한"""
    if depth > 6:
        return "..."
    if isinstance(obj, dict):
        return {k: _shrink(v, depth + 1) for k, v in list(obj.items())[:30]}
    if isinstance(obj, list):
        if len(obj) <= 8 and all(isinstance(v, (int, float)) for v in obj):
            return obj  # 박스 좌표처럼 짧은 숫자 목록은 그대로
        head = [_shrink(v, depth + 1) for v in obj[:2]]
        if len(obj) > 2:
            head.append(f"... (+{len(obj) - 2}개)")
        return head
    if isinstance(obj, str) and len(obj) > 120:
        return obj[:120] + "..."
    return obj


def preview(path: Path, max_lines: int) -> list[str]:
    try:
        if path.suffix.lower() == ".json":
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
            text = json.dumps(_shrink(data), ensure_ascii=False, indent=1)
        else:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = "".join(f.readline() for _ in range(max_lines))
        return text.splitlines()[:max_lines]
    except Exception as e:  # noqa: BLE001
        return [f"(읽기 실패: {e})"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, nargs="+", help="AI Hub에서 받아 압축을 푼 폴더 (여러 개 가능)")
    ap.add_argument("--work", default=str(default_work()), help="결과 폴더 (기본: 프로젝트 폴더/work)")
    ap.add_argument("--sample", type=int, default=300, help="파싱을 시험할 라벨 파일 수")
    args = ap.parse_args()

    lines: list[str] = []

    def out(s=""):
        print(s)
        lines.append(str(s))

    roots = [Path(r).expanduser() for r in args.raw]
    for r in roots:
        if not r.exists():
            sys.exit(f"[오류] 폴더가 없습니다: {r}")

    # 1. 확장자·폴더 집계 --------------------------------------------------
    ext_cnt = collections.Counter()
    dir_cnt = collections.Counter()
    labels, images, archives = [], [], []
    for root in roots:
        for dp, _dn, fns in os.walk(root, followlinks=True):
            rel = Path(dp).relative_to(root)
            key = str(Path(root.name, *rel.parts[:3]))
            for fn in fns:
                ext = Path(fn).suffix.lower()
                ext_cnt[ext] += 1
                dir_cnt[key] += 1
                p = Path(dp) / fn
                if ext in (".xml", ".json"):
                    labels.append(p)
                elif ext in IMG_EXTS:
                    images.append(p)
                elif ext in (".zip", ".tar", ".gz") or ".zip.part" in fn:
                    archives.append(p)

    out("=" * 70)
    out("1. 파일 종류")
    out("=" * 70)
    for ext, n in ext_cnt.most_common(15):
        out(f"  {ext or '(없음)':10s} {n:>10,}")
    if archives:
        out(f"\n  [주의] 압축 파일 {len(archives)}개가 남아 있습니다. 압축을 풀어야 라벨·이미지를 읽을 수 있어요.")
        for p in archives[:5]:
            out(f"    {p}")

    out("\n" + "=" * 70)
    out("2. 폴더 구조 (깊이 3까지, 폴더별 파일 수)")
    out("=" * 70)
    for d, n in sorted(dir_cnt.items())[:60]:
        out(f"  {n:>9,}  {d}")
    if len(dir_cnt) > 60:
        out(f"  ... (+{len(dir_cnt) - 60}개 폴더)")

    if not labels:
        out("\n[오류] .xml/.json 라벨 파일을 찾지 못했습니다. 라벨 묶음을 받았는지, 압축을 풀었는지 확인하세요.")
        _save(args.work, lines)
        return

    # 3. 라벨 미리보기 ------------------------------------------------------
    out("\n" + "=" * 70)
    out("3. 라벨 파일 미리보기")
    out("=" * 70)
    shown = set()
    for p in labels:
        if p.suffix.lower() in shown:
            continue
        shown.add(p.suffix.lower())
        out(f"\n--- {p}  ({p.stat().st_size:,} bytes)")
        for ln in preview(p, 60):
            out("  " + ln)

    # 4. 파서 시험 ------------------------------------------------------------
    rng = random.Random(0)
    sample = labels if len(labels) <= args.sample else rng.sample(labels, args.sample)
    recs, fails = [], []
    for p in sample:
        try:
            rs = parse_label_file(p)
            if not rs:
                fails.append((p, "이미지 레코드 없음"))
            recs += rs
        except Exception as e:  # noqa: BLE001
            fails.append((p, repr(e)[:120]))

    out("\n" + "=" * 70)
    out(f"4. 파서 시험 (라벨 파일 {len(sample):,}개 표본 / 전체 {len(labels):,}개)")
    out("=" * 70)
    nbox = sum(len(r["boxes"]) for r in recs)
    out(f"  이미지 레코드 {len(recs):,}개, 박스 {nbox:,}개, 실패 {len(fails)}개")
    for p, why in fails[:5]:
        out(f"    실패: {p.name}: {why}")

    fmt, ev = decide_bbox_format(recs)
    kinds = collections.Counter(b[1] for r in recs for b in r["boxes"])
    srcs = collections.Counter(b[6] for r in recs for b in r["boxes"])
    out(f"  박스 표현: {dict(kinds)} / 출처: {dict(srcs)}")
    if fmt != "none":
        out(f"  숫자 4개 박스 형식 판정: {fmt}  근거 {ev}")
        if fmt in ("xywh?", "conflict"):
            out("  [확인 필요] 박스가 [x,y,w,h]인지 [x1,y1,x2,y2]인지 확실하지 않습니다. 01 실행 때 --bbox-format 으로 지정하세요.")

    cls = collections.Counter(b[0] for r in recs for b in r["boxes"])
    out("\n  클래스 이름 (표본 기준 박스 수) -> 매핑")
    for name, n in cls.most_common(40):
        short = class_short(name)
        tag = "낙하물" if short in DEFAULT_DEBRIS else ("기타" if not short.startswith("other:") else "모름")
        out(f"    {n:>8,}  {name!r:55s} -> {short:16s} [{tag}]")
    unknown = [c for c in cls if class_short(c).startswith("other:")]
    if unknown:
        out(f"  [확인 필요] 매핑되지 않은 클래스 {len(unknown)}개: {unknown[:10]}")

    # 5. 파일명 파싱 시험 -------------------------------------------------------
    out("\n" + "=" * 70)
    out("5. 파일명에서 조건 추출")
    out("=" * 70)
    wc, tc, rc = collections.Counter(), collections.Counter(), collections.Counter()
    bad = []
    for r in recs:
        d = parse_name(r["image"])
        wc[d["weather"] or "(없음)"] += 1
        tc[d["time"] or "(없음)"] += 1
        rc[d["road"] or "(없음)"] += 1
        if (not d["weather"] or not d["time"]) and len(bad) < 5:
            bad.append((r["image"], r.get("meta")))
    out(f"  날씨  : {dict(wc)}")
    out(f"  시간대: {dict(tc)}")
    out(f"  도로  : {dict(rc)}")
    if bad:
        out("  [확인 필요] 날씨/시간대를 못 찾은 예:")
        for name, meta in bad:
            out(f"    {name}  라벨 메타={meta}")
    if recs:
        ex = recs[0]
        d = parse_name(ex["image"])
        out(f"\n  예시: {ex['image']}")
        out(f"    -> 날씨={d['weather']} 시간대={d['time']} 도로={d['road']} 지역={d['region']} "
            f"영상ID={d['video_id']} 날짜그룹={d['day_id']}")
        out(f"    -> 크기={ex['width']}x{ex['height']} 박스 앞 3개={ex['boxes'][:3]}")

    # 6. 이미지 파일 매칭 -------------------------------------------------------
    out("\n" + "=" * 70)
    out("6. 라벨 ↔ 이미지 파일 매칭")
    out("=" * 70)
    names = {p.name for p in images}
    stems = {p.stem for p in images}
    hit = sum(1 for r in recs if r["image"] in names or Path(r["image"]).stem in stems)
    out(f"  이미지 파일 {len(images):,}개 / 표본 레코드 중 이미지가 있는 것 {hit:,}/{len(recs):,}")
    if images and recs and hit == 0:
        out("  [확인 필요] 라벨의 파일명과 실제 이미지 파일명이 하나도 안 맞습니다.")
        out(f"    라벨 예: {recs[0]['image']}  /  이미지 예: {images[0].name}")
    if not images:
        out("  (이미지를 아직 안 받았으면 정상입니다. 라벨만으로 조건별 집계와 분할은 가능합니다.)")

    _save(args.work, lines)


def _save(work, lines):
    p = Path(work).expanduser() / "meta" / "inspect_report.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[저장] {p}")


if __name__ == "__main__":
    main()
