#!/usr/bin/env python3
"""17. 새로 받은 테스트 이미지를 채점용 테스트 폴더·목록에 넣기 (표준 라이브러리만, 다시 실행해도 됨)

- 대상: work/splits/test.txt(고정 해시 bf27d811b97c)의 이미지 중, .done 이 있는 raw/images/<filekey>/ 에서 찾은 파일
- 05 와 같은 함수·규칙(05 의 yolo_line·png_size 를 그대로 불러 씀)으로
    work/yolo/images/test/<이름>   -> raw/images/... 원본 (심볼릭 링크)
    work/yolo/labels/test/<이름>.txt  낙하물 5종 = 클래스 0, 정규화 기준 크기는 images.csv width·height (없으면 PNG 헤더 -> 1280x720)
- work/yolo/test.txt 를 05 와 같은 형식(링크 절대경로, 이름순)으로 다시 씀. 처음 한 번 기존 것을 test_1108.txt 로 백업
- 이미 있던 테스트 링크·라벨은 같은지만 확인 (다르면 알리고 그대로 둠)
- 건드리지 않는 것: images.csv·objects.csv(읽기만), work/splits/, train·val 링크·라벨·목록, b1_train·val_monitor, yolo_info.json,
  train·val 캐시, work/runs/. (labels/test.cache 는 테스트 라벨이 바뀌면 05 처럼 지움)
  01·05 를 다시 돌리지 않는 이유: 새 묶음에는 학습·검증 이미지도 섞여 있어 05 가 work/yolo/val.txt 를 늘림

사용:
  python3 data/17_add_test_images.py --dry-run    쓰지 않고 셈만
  python3 data/17_add_test_images.py
결과: work/yolo/images·labels/test/, work/yolo/test.txt (+ test_1108.txt 백업), work/yolo/test_update_info.json
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import default_work, iter_csv, read_list, sha1_of_list  # noqa: E402

TEST_SHA1 = "bf27d811b97c"
IMG_EXTS = (".png", ".jpg", ".jpeg")


def load_05():
    spec = importlib.util.spec_from_file_location("make_yolo_05", HERE / "05_make_yolo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_int(s):
    try:
        v = int(float(s))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--raw", default=str(HERE.parent / "raw"))
    ap.add_argument("--test-sha1", default=TEST_SHA1, help="splits/test.txt 고정 해시 (다르면 중단)")
    ap.add_argument("--backup-name", default="test_1108.txt")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m05 = load_05()
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    raw = Path(os.path.abspath(Path(a.raw).expanduser()))
    meta, sp_dir, out = work / "meta", work / "splits", work / "yolo"
    img_dir, lab_dir = out / "images" / "test", out / "labels" / "test"
    print(f"작업 폴더: {work} / 원본 폴더: {raw}" + (" (DRY-RUN: 쓰지 않음)" if a.dry_run else ""))

    # 1) 테스트 분할 정의와 지금 목록 -----------------------------------------------------------
    test = read_list(sp_dir / "test.txt")
    if sha1_of_list(test) != a.test_sha1:
        sys.exit(f"[중단] splits/test.txt 해시 {sha1_of_list(test)} != 고정 {a.test_sha1}")
    T = set(test)
    others = set()
    for f in ("train.txt", "val.txt", "b1_train.txt", "val_monitor.txt"):
        if (sp_dir / f).exists():
            others |= set(read_list(sp_dir / f))
    if T & others:
        sys.exit(f"[중단] 테스트 분할이 학습·검증 목록과 겹칩니다 ({len(T & others)}장)")
    old_lines = read_list(out / "test.txt")
    old_names = [os.path.basename(x) for x in old_lines]
    old_set = set(old_names)
    if not old_set <= T:
        sys.exit(f"[중단] 지금 yolo/test.txt 에 테스트 분할이 아닌 이미지 {len(old_set - T)}장")
    print(f"테스트 분할 {len(T):,}장 (해시 {a.test_sha1} 확인), 지금 yolo/test.txt {len(old_names):,}장 (해시 {sha1_of_list(old_names)})")

    # 2) .done 묶음에서 테스트 이미지 찾기 ---------------------------------------------------------
    found, key_of, dup = {}, {}, []
    done_keys = sorted(k for k in os.listdir(raw / "images") if (raw / "images" / k / ".done").exists())
    not_done = sorted(k for k in os.listdir(raw / "images")
                      if (raw / "images" / k).is_dir() and k not in done_keys)
    for k in done_keys:
        for dp, _dn, fns in os.walk(raw / "images" / k, followlinks=True):
            for fn in fns:
                if fn in T and fn.lower().endswith(IMG_EXTS):
                    p = os.path.join(dp, fn)
                    if fn in found and found[fn] != p:
                        dup.append(fn)
                        continue
                    found[fn] = p
                    key_of[fn] = k
    if dup:
        sys.exit(f"[중단] 같은 이름의 테스트 이미지가 두 곳 이상에 있습니다 {len(dup)}개 (예: {dup[:3]})")
    print(f".done 묶음 {len(done_keys)}개에서 테스트 이미지 {len(found):,}장 찾음"
          + (f" / .done 이 없는 폴더(쓰지 않음): {not_done}" if not_done else ""))

    # 3) images.csv: 분할·크기 ----------------------------------------------------------------
    want = set(found) | old_set
    rows = {}
    for n, split, w, h, gid, time_ in iter_csv(meta / "images.csv", ("image", "split", "width", "height", "group_id", "time")):
        if n in want:
            rows[n] = (split, to_int(w), to_int(h), gid, time_)
    bad = [n for n in want if n not in rows or rows[n][0] != "test"]
    if bad:
        sys.exit(f"[중단] images.csv 에 없거나 split 이 test 가 아닌 이미지 {len(bad)}장 (예: {bad[:3]})")

    # 4) 정답 박스 (05 와 같이 라벨 txt 용 + 07 과 같이 크기별 셈용) -------------------------------------
    boxes = collections.defaultdict(list)
    for n, deb, x1, y1, x2, y2 in iter_csv(meta / "objects.csv", ("image", "is_debris", "x1", "y1", "x2", "y2")):
        if deb != "1" or n not in want:
            continue
        try:
            b = (float(x1), float(y1), float(x2), float(y2))
        except ValueError:
            continue
        boxes[n].append(b)

    # 5) 링크·라벨 계획 ----------------------------------------------------------------------
    DW, DH = 1280, 720
    plan = []  # (이름, 원본 경로, 라벨 내용, 새 링크인가)
    st = collections.Counter()
    for n in sorted(want):
        split, W, H, gid, time_ = rows[n]
        link = img_dir / n
        if os.path.islink(link):
            target = os.readlink(link)
            if n in found and target != found[n]:
                st["old_link_other_target"] += 1
            if not os.path.exists(link):
                st["old_link_broken"] += 1
                continue
            is_new = False
        elif os.path.lexists(link):
            sys.exit(f"[중단] 링크 자리에 일반 파일이 있습니다: {link}")
        else:
            if n not in found:
                st["listed_but_no_file"] += 1
                continue
            target = found[n]
            is_new = True
        if not (W and H):
            got = m05.png_size(target)
            W, H = got if got else (DW, DH)
            st["wh_png" if got else "wh_default"] += 1
        lines = []
        for b in boxes.get(n, ()):
            ln = m05.yolo_line(*b, W, H)
            if ln is None:
                st["box_dropped"] += 1
            elif ln in lines:
                st["box_dup"] += 1
            else:
                lines.append(ln)
        plan.append((n, target, "".join(f"{ln}\n" for ln in lines), is_new))
    # 크기별 정답 셈: 07 과 같은 규칙 (라벨 크기로 자르고 크기 0·중복 뺌, 크기는 objects.csv 의 size 열)
    size_of = collections.defaultdict(list)
    seen2 = set()
    names_ok = {p[0] for p in plan}
    wh = {n: rows[n][1:3] for n in names_ok}
    for n, deb, x1, y1, x2, y2, size in iter_csv(meta / "objects.csv", ("image", "is_debris", "x1", "y1", "x2", "y2", "size")):
        if deb != "1" or n not in names_ok:
            continue
        W, H = wh[n]
        W, H = W or DW, H or DH
        try:
            c = [min(max(float(x1), 0.0), W), min(max(float(y1), 0.0), H), min(max(float(x2), 0.0), W), min(max(float(y2), 0.0), H)]
        except ValueError:
            continue
        if c[2] <= c[0] or c[3] <= c[1]:
            continue
        key = (n, *(round(v, 1) for v in c))
        if key in seen2:
            continue
        seen2.add(key)
        size_of[n].append(size)

    # 6) 쓰기 -----------------------------------------------------------------------------
    n_new = sum(p[3] for p in plan)
    label_changed = []
    if not a.dry_run:
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
    for n, target, text, is_new in plan:
        lab = lab_dir / f"{Path(n).stem}.txt"
        cur = m05.read_text(lab)
        if is_new:
            st["link_new"] += 1
            if not a.dry_run:
                os.symlink(target, img_dir / n)
            if cur != text:
                st["label_written"] += 1
                if not a.dry_run:
                    lab.write_text(text, encoding="utf-8")
            else:
                st["label_same"] += 1
        else:
            st["link_same"] += 1
            if cur != text:
                label_changed.append(n)  # 기존 라벨은 그대로 둠
            else:
                st["label_same"] += 1
    final = sorted(p[0] for p in plan)
    if not set(final) <= T:
        sys.exit("[중단] 테스트 분할이 아닌 이미지가 목록에 들어갈 뻔했습니다")
    lost = sorted(old_set - set(final))
    if lost:
        sys.exit(f"[중단] 기존 테스트 목록의 {len(lost)}장이 빠지게 됩니다 (예: {lost[:3]}). 링크·원본 파일을 확인하세요.")
    cache = lab_dir.parent / "test.cache"
    backup = out / a.backup_name
    if not a.dry_run:
        if not backup.exists():
            shutil.copy2(out / "test.txt", backup)
            print(f"[백업] 기존 yolo/test.txt -> {backup.name} ({len(old_names):,}장)")
        tmp = out / "test.txt.tmp"
        tmp.write_text("".join(f"{img_dir / n}\n" for n in final), encoding="utf-8")
        os.replace(tmp, out / "test.txt")
        if (n_new or st["label_written"]) and cache.exists():
            cache.unlink()
            print(f"[캐시] {cache} 지움")

    # 7) 요약·기록 --------------------------------------------------------------------------
    def size_count(names):
        c, g = collections.Counter(), collections.Counter()
        for n in names:
            for s in size_of.get(n, ()):
                c[s] += 1
                if s == "S":
                    g[rows[n][3]] += 1
        return c, g
    c_all, g_all = size_count(final)
    c_old, g_old = size_count(old_names)
    by_key = collections.Counter(key_of[p[0]] for p in plan if p[3])
    times = collections.Counter(rows[n][4] or "Unknown" for n in final)
    deb_imgs = sum(1 for n in final if size_of.get(n))
    info = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "dry_run": a.dry_run, "work": str(work),
        "splits_test_sha1": a.test_sha1,
        "old_list": {"images": len(old_names), "sha1": sha1_of_list(old_names), "backup": str(backup),
                     "S": c_old["S"], "M": c_old["M"], "L": c_old["L"], "S_groups": len(g_old)},
        "new_list": {"file": str(out / "test.txt"), "images": len(final), "sha1": sha1_of_list(final),
                     "debris_images": deb_imgs, "background": len(final) - deb_imgs,
                     "S": c_all["S"], "M": c_all["M"], "L": c_all["L"], "S_groups": len(g_all),
                     "S_by_group": dict(g_all.most_common()), "time": dict(times.most_common())},
        "added_images": n_new, "added_by_key": dict(sorted(by_key.items())), "done_keys": done_keys,
        "not_done_dirs": not_done, "stats": dict(st), "old_label_differs": len(label_changed),
        "old_label_differs_examples": label_changed[:5],
    }
    if not a.dry_run:
        (out / "test_update_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[테스트 목록] {len(old_names):,}장 -> {len(final):,}장 (새로 {n_new:,}장, 해시 {sha1_of_list(final)})"
          f" / 낙하물 이미지 {deb_imgs:,}, 배경 {len(final) - deb_imgs:,}")
    print(f"[정답 박스] 소형 {c_old['S']:,} -> {c_all['S']:,} ({len(g_old)} -> {len(g_all)}그룹), "
          f"중형 {c_old['M']:,} -> {c_all['M']:,}, 대형 {c_old['L']:,} -> {c_all['L']:,}")
    print("[소형 그룹별] " + ", ".join(f"{g} {c:,}" for g, c in g_all.most_common()))
    print(f"[묶음별 새 이미지] {dict(sorted(by_key.items()))}")
    print(f"[기타] {dict(st)}" + (f" / 기존 라벨이 지금 규칙과 다름 {len(label_changed)}장(그대로 둠)" if label_changed else ""))
    if st["old_link_broken"] or st["listed_but_no_file"]:
        print(f"[주의] 기존 테스트 링크 중 원본이 없는 것 {st['old_link_broken']}장, 파일 없는 것 {st['listed_but_no_file']}장 (목록에서 빠짐)")
    print("[DRY-RUN] 아무것도 쓰지 않았습니다." if a.dry_run else f"[저장] {out}/test.txt, test_update_info.json")


if __name__ == "__main__":
    main()
