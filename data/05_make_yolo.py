#!/usr/bin/env python3
"""05. YOLO 학습 데이터 만들기 - 심볼릭 링크 + 라벨 txt + 목록 + data_b1.yaml

- 이미지를 받은(has_image=1) 행을 분할별 폴더에 심볼릭 링크로 모으고 라벨 txt를 만듦 (이미지는 복사하지 않음)
    work/yolo/images/{train,val,test}/<이미지명>  ->  raw/images/... 의 원본
    work/yolo/labels/{train,val,test}/<이름>.txt   낙하물 5종 = 클래스 0, 한 줄에 "0 cx cy w h" (0~1 정규화)
                                                   낙하물이 없는 이미지(배경)는 빈 파일
  Ultralytics는 이미지 경로의 마지막 /images/ 를 /labels/ 로 바꿔 라벨을 찾고, 라벨 캐시를 라벨 폴더마다
  하나(labels/train.cache ...)씩 만들기 때문에 분할마다 폴더를 나눔
- 정규화 기준 크기: 라벨의 이미지 크기(images.csv width·height) -> 없으면 PNG 헤더 -> 그래도 없으면 --default-wh
- 목록 (링크 절대경로, 한 줄에 하나)
    b1_train.txt, val_monitor.txt   work/splits/ 의 같은 이름 목록(03) 중 이미지를 받은 것
    val.txt, test.txt               검증·테스트 분할 전체 중 이미지를 받은 것 (2주차 분석·최종 평가용)
- data_b1.yaml: train=b1_train, val=val_monitor, test=test
  (학습에는 train·val만 쓰임. 06_train.py가 학습 중 검증을 split=val 로 고정)
- 안전 검사: b1_train은 학습 분할에만, val_monitor는 검증 분할에만 있어야 하고, 테스트 이미지는 splits/test.txt 에
  있는 것뿐이어야 함. 어기면 아무것도 만들지 않고 중단
- 다시 실행해도 됨: 같은 링크·같은 라벨은 그대로 두고, 무엇이든 바뀐 분할의 Ultralytics 캐시(labels/<분할>.cache)만 지움
  (Ultralytics는 파일 크기 합으로 캐시가 맞는지 보므로, 라벨 내용이 바뀌어도 크기 합이 같으면 옛 캐시를 씀)

사용:
  python3 data/05_make_yolo.py
옵션:
  --default-wh 1280x720   라벨에도 PNG 헤더에도 크기가 없을 때 쓸 크기
  --check-size 1000       실제 PNG 크기와 라벨 크기를 비교할 표본 수 (0 = 안 함, -1 = 전부)
결과:
  work/yolo/images/, labels/, b1_train.txt, val_monitor.txt, val.txt, test.txt, data_b1.yaml, yolo_info.json
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import default_work, iter_csv, read_list, sha1_of_list  # noqa: E402

SPLITS = ("train", "val", "test")
SRC_LISTS = {"b1_train": "train", "val_monitor": "val"}  # 03이 만든 목록 -> 들어 있어야 할 분할
OUT_LISTS = {"b1_train": "train", "val_monitor": "val", "val": "val", "test": "test"}  # 목록 -> 링크 폴더
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def png_size(path: str) -> tuple[int, int] | None:
    """PNG 헤더(앞 24바이트)에서 (너비, 높이). PNG가 아니거나 못 읽으면 None"""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return None
    if len(head) == 24 and head[:8] == PNG_SIG and head[12:16] == b"IHDR":
        return struct.unpack(">II", head[16:24])
    return None


def parse_wh(s: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("형식: 1280x720") from None
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("크기는 양수여야 합니다")
    return w, h


def to_int(s: str) -> int | None:
    try:
        v = int(float(s))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def yolo_line(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> str | None:
    """픽셀 좌표 박스 -> '0 cx cy w h' (0~1). 이미지 밖은 잘라내고, 크기가 0이면 None"""
    x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
    y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
    if x2 <= x1 or y2 <= y1:
        return None
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--default-wh", type=parse_wh, default=(1280, 720), help="크기를 모를 때 쓸 크기 (기본 1280x720)")
    ap.add_argument("--check-size", type=int, default=1000, help="실제 PNG 크기를 대조할 표본 수 (0=안 함, -1=전부)")
    args = ap.parse_args()

    work = Path(os.path.abspath(Path(args.work).expanduser()))
    meta, sp_dir, out = work / "meta", work / "splits", work / "yolo"
    print(f"작업 폴더: {work}")
    for p in (meta / "images.csv", meta / "objects.csv"):
        if not p.exists():
            sys.exit(f"[오류] {p} 가 없습니다. 01_build_index.py 를 먼저 실행하세요.")
    src = {}
    for ln in SRC_LISTS:
        p = sp_dir / f"{ln}.txt"
        if not p.exists():
            sys.exit(f"[오류] {p} 가 없습니다. 03_b1_subset.py 를 먼저 실행하세요.")
        src[ln] = read_list(p)
    wanted = {n for names in src.values() for n in names}
    test_fixed = set(read_list(sp_dir / "test.txt")) if (sp_dir / "test.txt").exists() else None

    # 1) images.csv: 이미지를 받고 분할이 정해진 행 --------------------------------------
    keep: dict[str, list] = {}  # 이름 -> [분할, W, H, 원본 경로, 크기 출처]
    split_of: dict[str, str] = {}  # 03 목록에 있는 이름 -> 분할
    n_rows = n_split = n_has = n_has_nosplit = 0
    cols = ("image", "split", "has_image", "width", "height", "img_path")
    for name, split, has, w, h, path in iter_csv(meta / "images.csv", cols):
        n_rows += 1
        n_split += bool(split)
        if name in wanted:
            split_of[name] = split
        if has != "1":
            continue
        n_has += 1
        if split not in SPLITS:
            n_has_nosplit += 1
            continue
        keep[name] = [split, to_int(w), to_int(h), path, "label"]
    if not n_split:
        sys.exit("[오류] images.csv 의 split 열이 비어 있습니다. 02_split.py --include-missing 을 먼저 실행하세요.")
    if not keep:
        sys.exit("[오류] 이미지를 받은(has_image=1) 행이 없습니다. 다운로드 후 01 -> 02 --include-missing -> 03 을 다시 실행하세요.")
    print(f"images.csv {n_rows:,}행 중 이미지를 받은 행 {n_has:,}개"
          + (f" (분할이 비어 제외 {n_has_nosplit:,}개)" if n_has_nosplit else ""))

    # 2) 안전 검사 (파일을 만들기 전에) ----------------------------------------------------
    errors, lists, no_image = [], {}, {}
    for ln, need in SRC_LISTS.items():
        bad = [f"{n}(분할={split_of.get(n) or '없음'})" for n in src[ln] if split_of.get(n) != need]
        if bad:
            errors.append(f"{ln}.txt 에 {need} 분할이 아닌 이미지 {len(bad):,}장: {bad[:3]}")
        lists[ln] = sorted(n for n in src[ln] if n in keep)
        no_image[ln] = len(src[ln]) - len(lists[ln])
    for sp in ("val", "test"):
        lists[sp] = sorted(n for n, v in keep.items() if v[0] == sp)
    if test_fixed is None:
        print("[주의] splits/test.txt 가 없어 테스트 목록 대조를 건너뜁니다.")
    else:
        stray = [n for n in lists["test"] if n not in test_fixed]
        if stray:
            errors.append(f"test 분할인데 splits/test.txt 에 없는 이미지 {len(stray):,}장: {stray[:3]}")
        leak = [n for ln in SRC_LISTS for n in src[ln] if n in test_fixed]
        if leak:
            errors.append(f"b1_train·val_monitor 에 테스트 이미지 {len(leak):,}장: {leak[:3]}")
    stems = collections.Counter(Path(n).stem for n in keep)
    dup = [s for s, c in stems.items() if c > 1]
    if dup:
        errors.append(f"확장자만 다른 같은 이름(라벨 txt가 겹침) {len(dup)}개: {dup[:3]}")
    if errors:
        sys.exit("[중단] 분할 기록과 맞지 않아 아무것도 만들지 않았습니다.\n  " + "\n  ".join(errors))

    # 3) 정규화 기준 크기 + 표본 크기 대조 ---------------------------------------------------
    DW, DH = args.default_wh
    wh_src = collections.Counter()
    for v in keep.values():
        if not (v[1] and v[2]):
            got = png_size(v[3])
            v[1], v[2], v[4] = (got[0], got[1], "png") if got else (DW, DH, "default")
        wh_src[v[4]] += 1
    names_all = sorted(keep)
    k = len(names_all) if args.check_size < 0 else min(args.check_size, len(names_all))
    chk = {"sampled": k, "checked": 0, "unreadable": 0, "mismatch": 0, "aspect_mismatch": 0, "examples": []}
    for n in random.Random(0).sample(names_all, k) if k else []:
        _, W, H, path, how = keep[n]
        if how != "label":
            continue
        got = png_size(path)
        if got is None:
            chk["unreadable"] += 1
            continue
        chk["checked"] += 1
        if got != (W, H):
            chk["mismatch"] += 1
            chk["aspect_mismatch"] += abs(got[0] / got[1] - W / H) > 0.01
            if len(chk["examples"]) < 5:
                chk["examples"].append(f"{n}: 라벨 {W}x{H}, 실제 {got[0]}x{got[1]}")

    # 4) 낙하물 박스 ------------------------------------------------------------------
    boxes = collections.defaultdict(list)
    bad_num = 0
    for name, is_deb, x1, y1, x2, y2 in iter_csv(meta / "objects.csv", ("image", "is_debris", "x1", "y1", "x2", "y2")):
        if is_deb != "1" or name not in keep:
            continue
        try:
            boxes[name].append((float(x1), float(y1), float(x2), float(y2)))
        except ValueError:
            bad_num += 1

    # 5) 링크·라벨 --------------------------------------------------------------------
    for sp in SPLITS:
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    st = {sp: collections.Counter() for sp in SPLITS}
    done = {sp: set() for sp in SPLITS}
    has_box, changed = set(), set()
    for n in names_all:
        sp, W, H, target, _ = keep[n]
        c = st[sp]
        if not target or not os.path.exists(target):
            c["missing_file"] += 1
            continue
        link = out / "images" / sp / n
        if os.path.islink(link):
            if os.readlink(link) == target:
                c["link_same"] += 1
            else:
                tmp = link.with_name(link.name + ".tmp_link")
                if os.path.lexists(tmp):
                    os.remove(tmp)
                os.symlink(target, tmp)
                os.replace(tmp, link)
                c["link_replaced"] += 1
                changed.add(sp)
        elif os.path.exists(link):
            sys.exit(f"[오류] 링크 자리에 일반 파일이 있습니다: {link}\n       직접 확인한 뒤 옮기고 다시 실행하세요.")
        else:
            os.symlink(target, link)
            c["link_new"] += 1
            changed.add(sp)
        lines = []
        for b in boxes.get(n, ()):
            ln = yolo_line(*b, W, H)
            if ln is None:
                c["box_dropped"] += 1
            elif ln in lines:
                c["box_dup"] += 1
            else:
                lines.append(ln)
        text = "".join(f"{ln}\n" for ln in lines)
        lab = out / "labels" / sp / f"{Path(n).stem}.txt"
        if read_text(lab) != text:
            lab.write_text(text, encoding="utf-8")
            c["label_written"] += 1
            changed.add(sp)
        else:
            c["label_same"] += 1
        c["images"] += 1
        c["boxes"] += len(lines)
        if lines:
            c["debris_images"] += 1
            has_box.add(n)
        else:
            c["background"] += 1
        done[sp].add(n)

    # 6) 이번 목록에 없는 옛 파일 (지우지 않고 개수만) ----------------------------------------
    stale = {}
    for sp in SPLITS:
        cur_st = {Path(n).stem for n in done[sp]}
        old_img = sum(1 for e in os.scandir(out / "images" / sp)
                      if e.name not in done[sp] and not e.name.endswith((".npy", ".tmp_link")))
        old_lab = sum(1 for e in os.scandir(out / "labels" / sp)
                      if e.name.endswith(".txt") and e.name[:-4] not in cur_st)
        if old_img or old_lab:
            stale[sp] = {"images": old_img, "labels": old_lab}

    # 7) 바뀐 분할의 Ultralytics 라벨 캐시 지우기 -------------------------------------------
    removed = []
    for sp in sorted(changed):
        cache = out / "labels" / f"{sp}.cache"
        if cache.exists():
            cache.unlink()
            removed.append(str(cache))

    # 8) 목록·yaml·기록 ----------------------------------------------------------------
    now = dt.datetime.now().isoformat(timespec="seconds")
    b1_info = load_json(sp_dir / "b1_subset.json")
    split_info = load_json(sp_dir / "split_info.json")
    info_lists = {}
    for ln, sp in OUT_LISTS.items():
        names = [n for n in lists[ln] if n in done[sp]]
        f = out / f"{ln}.txt"
        f.write_text("".join(f"{out / 'images' / sp / n}\n" for n in names), encoding="utf-8")
        d = {"file": str(f), "images": len(names), "debris_images": sum(n in has_box for n in names),
             "background": sum(n not in has_box for n in names), "sha1": sha1_of_list(names),
             "missing_file": len(lists[ln]) - len(names)}
        if ln in SRC_LISTS:
            src_sha = (b1_info.get(ln) or {}).get("sha1") or sha1_of_list(src[ln])
            d.update(source=str(sp_dir / f"{ln}.txt"), source_images=len(src[ln]), source_sha1=src_sha,
                     no_image=no_image[ln], same_as_source=d["sha1"] == src_sha)
        info_lists[ln] = d
    (out / "data_b1.yaml").write_text("\n".join([
        f"# 05_make_yolo.py 가 만듦 ({now}). B1: 원본 이미지만 (합성 없음)",
        "# 학습에는 train·val 만 쓰임. test 는 최종 평가 때만 (06_train.py 가 학습 중 검증을 split=val 로 고정)",
        f"path: {json.dumps(str(out), ensure_ascii=False)}",
        "train: b1_train.txt",
        "val: val_monitor.txt",
        "test: test.txt",
        "names:",
        "  0: debris",
        "",
    ]), encoding="utf-8")
    keys = ("images", "debris_images", "background", "boxes", "missing_file", "box_dropped", "box_dup",
            "link_new", "link_replaced", "link_same", "label_written", "label_same")
    info = {
        "created": now, "work": str(work), "default_wh": [DW, DH],
        "test_sha1_fixed": split_info.get("test_sha1"),
        "splits": {sp: {k2: st[sp][k2] for k2 in keys} for sp in SPLITS},
        "lists": info_lists, "wh_source": dict(wh_src), "size_check": chk, "bad_number_boxes": bad_num,
        "stale_files_not_in_lists": stale, "removed_caches": removed,
    }
    (out / "yolo_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    # 요약 ---------------------------------------------------------------------------
    print("\n[분할별] (링크 새로/바꿈/그대로, 라벨 씀/그대로)")
    for sp in SPLITS:
        c = st[sp]
        print(f"  {sp:5s}: 이미지 {c['images']:>7,}장 (낙하물 {c['debris_images']:,}, 배경 {c['background']:,}), "
              f"박스 {c['boxes']:,}개 / 링크 {c['link_new']:,}/{c['link_replaced']:,}/{c['link_same']:,}, "
              f"라벨 {c['label_written']:,}/{c['label_same']:,}")
    print("\n[목록]")
    for ln, d in info_lists.items():
        extra = ""
        if ln in SRC_LISTS:
            extra = (f" / 03 목록 {d['source_images']:,}장 중 이미지 없음 {d['no_image']:,}장, "
                     f"03 해시와 {'같음' if d['same_as_source'] else '다름'}")
        print(f"  {ln}.txt: {d['images']:,}장 (낙하물 {d['debris_images']:,}, 배경 {d['background']:,}), "
              f"해시 {d['sha1']}{extra}")
        if d["images"] == 0 and ln in SRC_LISTS:
            print(f"  [경고] {ln}.txt 가 비었습니다. 06_train.py 를 돌리기 전에 03을 다시 실행하세요.")
    print(f"\n[크기] 정규화 기준: 라벨 {wh_src['label']:,}장, PNG 헤더 {wh_src['png']:,}장, 기본값 {wh_src['default']:,}장"
          f" / 표본 {chk['checked']:,}장 대조: 불일치 {chk['mismatch']:,} (가로세로 비율 다름 {chk['aspect_mismatch']:,})")
    if chk["aspect_mismatch"]:
        print("  [경고] 실제 이미지와 라벨의 가로세로 비율이 다릅니다. 박스 위치가 틀릴 수 있으니 확인하세요:",
              chk["examples"])
    elif chk["mismatch"]:
        print("  [알림] 크기는 다르지만 비율은 같습니다 (정규화 좌표는 맞음):", chk["examples"][:2])
    if wh_src["default"]:
        print(f"  [주의] 크기를 몰라 기본값 {DW}x{DH} 를 쓴 이미지 {wh_src['default']:,}장")
    miss = sum(st[sp]["missing_file"] for sp in SPLITS)
    if miss:
        print(f"[주의] images.csv 에는 있지만 파일이 없어 건너뛴 이미지 {miss:,}장 (01 이후 옮겼으면 01부터 다시)")
    drop = sum(st[sp]["box_dropped"] for sp in SPLITS)
    dupb = sum(st[sp]["box_dup"] for sp in SPLITS)
    if drop or dupb or bad_num:
        print(f"[알림] 크기 0이라 버린 박스 {drop:,}개, 같은 줄이라 합친 박스 {dupb:,}개, 숫자가 아닌 박스 {bad_num:,}개")
    if stale:
        print(f"[알림] 이번 목록에 없는 옛 링크·라벨 (지우지 않음, 학습에는 영향 없음): {stale}")
    if removed:
        print(f"[캐시] 바뀐 분할의 Ultralytics 캐시를 지움: {[Path(r).name for r in removed]}")
    print(f"\n[저장] {out}/ data_b1.yaml, b1_train.txt, val_monitor.txt, val.txt, test.txt, yolo_info.json"
          f" (고정 테스트 해시 {split_info.get('test_sha1')})")


if __name__ == "__main__":
    main()
