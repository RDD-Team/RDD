#!/usr/bin/env python3
"""기존 파일이 그대로인지 (표준 라이브러리, 몇십 초)

폴더(기본 raw·work) 아래 모든 항목의 종류·크기·수정 시각(ns)·링크 대상을 따라가지 않고(lstat) 적어 두었다가 비교한다.
- 파일·링크: 종류·크기·수정 시각·링크 대상이 같아야 함. 없어지면 안 됨
- 폴더: 있기만 하면 됨 (안에 새 파일이 생기면 폴더 수정 시각은 바뀌므로)
- 새로 생긴 항목: --allow-new 패턴(fnmatch, '*' 는 '/' 도 넘음)에 맞아야 함. 안 맞으면 실패
내용 해시는 보지 않음 (같은 크기·같은 수정 시각으로 내용만 바꾸는 일은 이 작업에서 일어나지 않음. 중요한 목록 해시는 check_protected.py)

사용:
  python3 data/check_unchanged.py --save work/meta/test_eval_1205/before_manifest.tsv.gz --exclude work/meta/test_eval_1205
  python3 data/check_unchanged.py --compare work/meta/test_eval_1205/before_manifest.tsv.gz --exclude work/meta/test_eval_1205 \\
      --allow-new 'work/reports/eval_*_test' 'work/reports/eval_*_test/*' ...
종료 코드: 0 그대로, 1 바뀜·없어짐·허용 안 된 새 항목
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import gzip
import os
import stat
import sys
import time


def walk(roots: list[str], exclude: list[str]):
    ex = [os.path.normpath(e) for e in exclude]
    for root in roots:
        root = os.path.normpath(root)
        if not os.path.lexists(root):
            continue
        st = os.lstat(root)
        yield root, st
        for dp, dns, fns in os.walk(root, followlinks=False):
            dns[:] = [d for d in dns if os.path.join(dp, d) not in ex]
            for n in dns + fns:
                p = os.path.join(dp, n)
                if p in ex:
                    continue
                try:
                    yield p, os.lstat(p)
                except FileNotFoundError:
                    continue


def rec(p: str, st) -> tuple:
    if stat.S_ISLNK(st.st_mode):
        return ("l", st.st_size, st.st_mtime_ns, os.readlink(p))
    if stat.S_ISDIR(st.st_mode):
        return ("d", 0, 0, "")
    return ("f", st.st_size, st.st_mtime_ns, "")


def load(path: str) -> dict:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as f:
        next(f)  # 머리줄
        for ln in f:
            p, t, sz, mt, tg = ln.rstrip("\n").split("\t")
            out[p] = (t, int(sz), int(mt), tg)
    return out


def top(p: str, roots: list[str], k: int = 2) -> str:
    """보기용: 어느 폴더(root) 아래 몇 단계까지"""
    for r in sorted((os.path.normpath(x) for x in roots), key=len, reverse=True):
        if p == r or p.startswith(r + os.sep):
            rel = os.path.relpath(p, r)
            return os.path.join(r, *rel.split(os.sep)[:k]) if rel != "." else r
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--save")
    g.add_argument("--compare")
    ap.add_argument("--roots", nargs="+", default=["raw", "work"], help="볼 폴더 (저장·비교 때 같은 값으로)")
    ap.add_argument("--exclude", nargs="*", default=[], help="보지 않을 경로 (지문 파일이 든 폴더 등)")
    ap.add_argument("--allow-new", nargs="*", default=[], help="새로 생겨도 되는 경로 패턴")
    a = ap.parse_args()
    t0 = time.time()
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        tmp = a.save + ".part"
        n = collections.Counter()
        with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
            f.write(f"# cwd={os.getcwd()} roots={a.roots} exclude={a.exclude} saved={time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            for p, st in walk(a.roots, a.exclude):
                t, sz, mt, tg = rec(p, st)
                if "\t" in p or "\n" in p or "\t" in tg or "\n" in tg:
                    sys.exit(f"[오류] 탭·줄바꿈이 든 경로: {p!r}")
                f.write(f"{p}\t{t}\t{sz}\t{mt}\t{tg}\n")
                n[t] += 1
        os.replace(tmp, a.save)
        print(f"[지문] {a.save}: 파일 {n['f']:,} · 링크 {n['l']:,} · 폴더 {n['d']:,} ({time.time() - t0:.0f}초)")
        return
    old = load(a.compare)
    changed, new = [], []
    seen = set()
    for p, st in walk(a.roots, a.exclude):
        r = rec(p, st)
        o = old.get(p)
        seen.add(p)
        if o is None:
            new.append(p)
        elif o[0] != r[0] or (r[0] != "d" and o != r):
            changed.append((p, o, r))
    missing = [p for p in old if p not in seen]
    bad_new = [p for p in new if not any(fnmatch.fnmatchcase(p, pat) for pat in a.allow_new)]
    print(f"비교: {a.compare} (기존 항목 {len(old):,}) vs 지금 ({time.time() - t0:.0f}초)")
    print(f"  바뀜 {len(changed):,} · 없어짐 {len(missing):,} · 새로 생김 {len(new):,} (허용 안 된 것 {len(bad_new):,})")
    for p, o, r in changed[:10]:
        print(f"  [바뀜] {p}: {o} -> {r}")
    for p in missing[:10]:
        print(f"  [없어짐] {p}")
    cnt = collections.Counter(top(p, a.roots) for p in new)
    for k, v in sorted(cnt.items()):
        print(f"  [새로] {k}  ({v:,}개)")
    for p in bad_new[:10]:
        print(f"  [허용 안 된 새 항목] {p}")
    if changed or missing or bad_new:
        print("[실패] 기존 파일이 바뀌었거나 없어졌거나, 생기면 안 되는 곳에 새 파일이 있습니다")
        sys.exit(1)
    print("[통과] 기존 파일·링크 모두 그대로 (새 항목은 허용한 곳에만)")


if __name__ == "__main__":
    main()
