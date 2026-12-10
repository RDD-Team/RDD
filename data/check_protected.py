#!/usr/bin/env python3
"""보호 파일 지문 - 테스트 이미지를 늘리는 동안 학습·검증 목록, 분할, 메타데이터, run 폴더가 그대로인지 확인 (표준 라이브러리만)

  --save <json>      지금 상태를 저장 (파일 sha1, 목록 해시, 링크·라벨·run 폴더 매니페스트)
  --compare <json>   저장한 것과 지금을 비교. 바뀌어도 되는 것(--allow, 기본 yolo/test.txt)만 다르면 종료 0, 그 밖에 다르면 종료 1

사용:
  python3 data/check_protected.py --save work/meta/test_update_1204/before.json
  python3 data/check_protected.py --compare work/meta/test_update_1204/before.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import default_work, read_list, sha1_of_list  # noqa: E402

FILES = [
    "splits/train.txt", "splits/val.txt", "splits/test.txt", "splits/b1_train.txt", "splits/val_monitor.txt",
    "splits/groups.csv", "splits/split_info.json", "splits/b1_subset.json",
    "yolo/b1_train.txt", "yolo/val.txt", "yolo/val_monitor.txt", "yolo/test.txt", "yolo/data_b1.yaml",
    "yolo/yolo_info.json", "yolo/labels/train.cache", "yolo/labels/val.cache",
    "meta/images.csv", "meta/objects.csv", "meta/classes.csv", "meta/index_config.json", "meta/image_keys.txt",
    "meta/zip_stats.csv", "reports/eval_config.json",
    "b3/b3_train.txt", "b3/data_b3.yaml", "synth_v0/v0_train.txt", "synth_v0/data_synth_v0.yaml",
    "synth_v1/v1_train.txt", "synth_v1/data_synth_v1.yaml",
]
GLOBS = ["synth_v1_abl/*/v1_*_train.txt", "synth_v1_abl/*/data_synth_v1_*.yaml"]
LISTS = {  # 목록 해시 (05·03 과 같은 방식: 파일명 목록의 sha1 앞 12자리)
    "splits_test": "splits/test.txt", "splits_b1_train": "splits/b1_train.txt",
    "splits_val_monitor": "splits/val_monitor.txt", "splits_val": "splits/val.txt", "splits_train": "splits/train.txt",
    "yolo_b1_train": "yolo/b1_train.txt", "yolo_val_monitor": "yolo/val_monitor.txt", "yolo_val": "yolo/val.txt",
    "yolo_test": "yolo/test.txt",
}
EXPECT = {"splits_test": "bf27d811b97c", "splits_b1_train": "06d82fec7b61", "splits_val_monitor": "6848a547ec27",
          "yolo_b1_train": "06d82fec7b61", "yolo_val_monitor": "6848a547ec27"}
DEFAULT_ALLOW = ["file:yolo/test.txt", "list:yolo_test"]


def file_sha1(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest(d: Path, links: bool) -> str | None:
    """폴더 안 항목의 (이름, 링크 대상 또는 크기·수정 시각) 목록의 sha1. 하위 폴더까지"""
    if not d.exists():
        return None
    rows = []
    for dp, dns, fns in os.walk(d):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, d)
            if links and os.path.islink(p):
                rows.append(f"{rel}\t->{os.readlink(p)}")
            else:
                st = os.lstat(p)
                rows.append(f"{rel}\t{st.st_size}\t{st.st_mtime_ns}")
    return hashlib.sha1("\n".join(rows).encode()).hexdigest() + f":{len(rows)}"


def snapshot(work: Path) -> dict:
    files = list(FILES)
    for g in GLOBS:
        files += sorted(os.path.relpath(p, work) for p in glob.glob(str(work / g)))
    snap = {"created": dt.datetime.now().isoformat(timespec="seconds"), "work": str(work), "file": {}, "list": {},
            "dir": {}}
    for rel in files:
        snap["file"][rel] = file_sha1(work / rel)
    for k, rel in LISTS.items():
        p = work / rel
        snap["list"][k] = sha1_of_list([os.path.basename(x) for x in read_list(p)]) if p.exists() else None
    snap["dir"]["runs"] = dir_manifest(work / "runs", links=False)
    for sp in ("train", "val"):
        snap["dir"][f"yolo_images_{sp}"] = dir_manifest(work / "yolo" / "images" / sp, links=True)
        snap["dir"][f"yolo_labels_{sp}"] = dir_manifest(work / "yolo" / "labels" / sp, links=False)
    snap["expect_ok"] = {k: snap["list"].get(k) == v for k, v in EXPECT.items()}
    return snap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--save")
    g.add_argument("--compare")
    ap.add_argument("--allow", default=",".join(DEFAULT_ALLOW), help="바뀌어도 되는 항목 (file:경로, list:이름, dir:이름)")
    ap.add_argument("--no-expect", action="store_true", help="실제 데이터 기준 해시(테스트 bf27d811b97c 등) 대조 안 함 (가짜 데이터 시험용)")
    a = ap.parse_args()
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    now = snapshot(work)
    bad_expect = [] if a.no_expect else [k for k, ok in now["expect_ok"].items() if not ok]
    if a.save:
        out = Path(a.save)
        if out.exists():
            sys.exit(f"[중단] {out} 가 이미 있습니다 (처음 상태를 덮어쓰지 않음).")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(now, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[저장] {out}: 파일 {len(now['file'])}개, 목록 {len(now['list'])}개, 폴더 {len(now['dir'])}개")
        for k, v in now["list"].items():
            print(f"  {k}: {v}" + ("" if k not in EXPECT else (" (기준과 같음)" if now["expect_ok"][k] else f" [기준 {EXPECT[k]}과 다름]")))
        sys.exit(1 if bad_expect else 0)
    old = json.loads(Path(a.compare).read_text(encoding="utf-8"))
    allow = {x.strip() for x in a.allow.split(",") if x.strip()}
    changed, allowed = [], []
    for kind in ("file", "list", "dir"):
        for k in sorted(set(old[kind]) | set(now[kind])):
            if old[kind].get(k) != now[kind].get(k):
                (allowed if f"{kind}:{k}" in allow else changed).append(f"{kind}:{k}")
    print(f"비교: {a.compare} ({old['created']}) vs 지금")
    for k in ("splits_test", "splits_b1_train", "splits_val_monitor", "splits_val", "yolo_b1_train",
              "yolo_val_monitor", "yolo_val", "yolo_test"):
        print(f"  {k}: {old['list'].get(k)} -> {now['list'].get(k)}" + ("  (같음)" if old['list'].get(k) == now['list'].get(k) else "  (바뀜)"))
    print(f"  run 폴더: {'같음' if old['dir'].get('runs') == now['dir'].get('runs') else '바뀜'} ({(now['dir'].get('runs') or '없음:0').split(':')[-1]}개 파일)")
    print(f"  바뀌어도 되는 것 중 바뀐 것: {allowed or '없음'}")
    if changed or bad_expect:
        print(f"[실패] 바뀌면 안 되는 것이 바뀜: {changed}" + (f" / 기준 해시와 다름: {bad_expect}" if bad_expect else ""))
        sys.exit(1)
    print("[통과] 보호 파일·목록·링크·라벨·run 폴더 모두 그대로")


if __name__ == "__main__":
    main()
