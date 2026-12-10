#!/usr/bin/env python3
"""02. 학습·검증·테스트 분할 - 테스트셋 고정

규칙
  - 같은 차량·같은 날 영상은 한 분할에만 넣음 (비슷한 프레임·같은 낙하물이 양쪽에 섞이는 누출 방지)
  - 날씨×시간대 조건별로 7:1.5:1.5 비율이 되게 배정 (낙하물 있는 이미지 수 기준)
  - 한 번 만든 분할은 다시 실행해도 유지. 데이터를 더 받아 다시 실행하면 새 그룹만 학습·검증에 배정하고
    테스트셋은 그대로 둠 (--force를 주면 처음부터 다시 나눔: 테스트셋이 바뀌니 주의)

사용:
  python data/02_split.py
옵션:
  --group day|session|video   묶음 단위 (기본 day = 차량+촬영일 / session = 차량+촬영일+시간대 / video = 1분 영상)
  --ratios 0.7,0.15,0.15      학습,검증,테스트 비율
결과:
  work/splits/train.txt, val.txt, test.txt   이미지 파일명 목록
  work/splits/groups.csv                     그룹 -> 분할
  work/splits/split_info.json                설정·개수·테스트 목록 해시
  work/meta/images.csv                       split, group_id 열 채움
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import default_work, write_csv, write_list  # noqa: E402

SPLITS = ("train", "val", "test")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--group", default="day", choices=["day", "session", "video"])
    ap.add_argument("--ratios", default="0.7,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="기존 분할을 버리고 새로 나눔 (테스트셋이 바뀜)")
    ap.add_argument("--include-missing", action="store_true",
                    help="이미지 파일을 안 받은 행도 분할에 포함 (기본: 이미지가 있는 행만)")
    args = ap.parse_args()

    work = Path(args.work).expanduser()
    img_csv = work / "meta" / "images.csv"
    sp_dir = work / "splits"
    if not img_csv.exists():
        sys.exit(f"[오류] {img_csv} 가 없습니다. 01_build_index.py 를 먼저 실행하세요.")
    ratios = dict(zip(SPLITS, (float(x) for x in args.ratios.split(","))))
    if abs(sum(ratios.values()) - 1) > 1e-6:
        sys.exit("[오류] --ratios 합이 1이 아닙니다.")

    with open(img_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    use = [r for r in rows if args.include_missing or str(r.get("has_image", "")) == "1"]
    if not use:
        sys.exit("[오류] 이미지 파일이 있는 행이 없습니다. 이미지를 받은 뒤 01_build_index.py 를 다시 실행하세요.\n"
                 "       (라벨만으로 미리 나눠 보려면 --include-missing)")
    if args.include_missing:
        print(f"분할 대상: {len(use):,}장 (라벨 전체, 이미지를 받았는지와 상관없이)")
    else:
        print(f"분할 대상: {len(use):,}장 (전체 라벨 {len(rows):,}장 중 이미지가 있는 것)")

    gcol = {"day": "day_id", "session": "session_id", "video": "video_id"}[args.group]
    groups = collections.OrderedDict()
    for r in rows:
        r["split"] = ""
    for r in use:
        g = r[gcol]
        if g.startswith("UNK_nodate") or not g:  # 파일명에서 차량·날짜를 못 읽으면 영상 단위로
            g = "V:" + r["video_id"]
        r["group_id"] = g
        st = groups.setdefault(g, {"n_images": 0, "n_deb": 0, "cond_deb": collections.Counter(),
                                   "cond_all": collections.Counter()})
        st["n_images"] += 1
        st["cond_all"][r["cond"]] += 1
        if int(r["n_debris"] or 0) > 0:
            st["n_deb"] += 1
            st["cond_deb"][r["cond"]] += 1
    for st in groups.values():
        c = st["cond_deb"] if st["n_deb"] else st["cond_all"]
        st["stratum"] = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    # 기존 배정 불러오기 ---------------------------------------------------------
    assigned: dict[str, str] = {}
    info_path = sp_dir / "split_info.json"
    old_info = {}
    if (sp_dir / "groups.csv").exists() and not args.force:
        old_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        if old_info.get("group") and old_info["group"] != args.group:
            sys.exit(f"[오류] 기존 분할은 --group {old_info['group']} 로 만들어졌습니다. 같은 값으로 실행하거나 --force.")
        with open(sp_dir / "groups.csv", encoding="utf-8") as f:
            for g in csv.DictReader(f):
                assigned[g["group_id"]] = g["split"]
        print(f"[기존 분할 유지] 그룹 {len(assigned):,}개 (테스트셋 고정, 새 그룹은 학습·검증에만 배정)")
    elif args.force and (sp_dir / "groups.csv").exists():
        print("[주의] --force: 기존 분할을 버리고 새로 나눕니다. 테스트셋이 바뀝니다.")
    frozen_test = bool(assigned)

    # 그룹 배정: 다중 조건 반복 층화 (iterative stratification, Sechidis et al. 2011을 그룹 단위로)
    #   한 그룹(차량+날짜)에 여러 조건(낮·밤, 맑음·비 ...)이 섞여 있으므로, 남은 이미지가 가장 적은 조건부터
    #   그 조건을 가진 그룹을 "그 조건이 가장 덜 채워진 분할"(목표 대비 비율)에 넣음.
    #   드문 조건도 그룹이 3개 이상이면 학습·검증·테스트에 하나씩은 들어가게 됨.
    rng = random.Random(args.seed)
    order = list(groups)
    rng.shuffle(order)
    rank = {g: i for i, g in enumerate(order)}
    allowed = ("train", "val") if frozen_test else SPLITS
    new_cnt = collections.Counter()

    def vec(g):  # 그룹의 조건별 낙하물 이미지 수 (낙하물이 없는 그룹은 배경 이미지 수)
        s = groups[g]
        return s["cond_deb"] if s["n_deb"] else collections.Counter({"__bg__": s["n_images"]})

    total = collections.Counter()
    for g in groups:
        total.update(vec(g))
    desired = {sp: {c: ratios[sp] * n for c, n in total.items()} for sp in SPLITS}
    cur = {sp: collections.Counter() for sp in SPLITS}
    cur_all = collections.Counter()
    for g in groups:
        if g in assigned:
            cur[assigned[g]].update(vec(g))
            cur_all[assigned[g]] += groups[g]["n_images"]
    n_all = sum(s["n_images"] for s in groups.values())
    todo = {g for g in groups if g not in assigned}

    def need(sp, c):  # 목표 대비 아직 모자란 비율 (1=하나도 없음, 0=목표 달성, 음수=초과)
        d = desired[sp][c]
        return (d - cur[sp][c]) / d if d > 0 else -1.0

    while todo:
        remain = collections.Counter()
        for g in todo:
            remain.update(vec(g))
        c_star = min((c for c in remain if remain[c] > 0), key=lambda c: (remain[c], c))
        cands = sorted((g for g in todo if vec(g)[c_star] > 0),
                       key=lambda g: (-vec(g)[c_star], -groups[g]["n_images"], rank[g]))
        for g in cands:
            sp = max(allowed, key=lambda s: (need(s, c_star),
                                             (ratios[s] * n_all - cur_all[s]) / (ratios[s] * n_all),
                                             ratios[s], -SPLITS.index(s)))
            assigned[g] = sp
            cur[sp].update(vec(g))
            cur_all[sp] += groups[g]["n_images"]
            new_cnt[sp] += 1
            todo.discard(g)

    # 저장 -----------------------------------------------------------------------
    for r in use:
        r["split"] = assigned[r["group_id"]]
    write_csv(img_csv, rows, fields)
    now = dt.datetime.now().isoformat(timespec="seconds")
    old_time = {}
    if (sp_dir / "groups.csv").exists() and not args.force:
        with open(sp_dir / "groups.csv", encoding="utf-8") as f:
            old_time = {g["group_id"]: g.get("assigned_at", "") for g in csv.DictReader(f)}
    g_rows = [{"group_id": g, "split": assigned[g], "stratum": s["stratum"], "n_images": s["n_images"],
               "n_debris_images": s["n_deb"], "assigned_at": old_time.get(g) or now} for g, s in groups.items()]
    # 이번 데이터에 없는 예전 그룹도 기록은 남김 (나중에 다시 받아도 같은 분할로)
    for g, sp in assigned.items():
        if g not in groups:
            g_rows.append({"group_id": g, "split": sp, "stratum": "", "n_images": 0, "n_debris_images": 0,
                           "assigned_at": old_time.get(g, "")})
    write_csv(sp_dir / "groups.csv", sorted(g_rows, key=lambda x: x["group_id"]),
              ["group_id", "split", "stratum", "n_images", "n_debris_images", "assigned_at"])

    lists, hashes = {}, {}
    for sp in SPLITS:
        lists[sp] = sorted(r["image"] for r in use if r["split"] == sp)
        hashes[sp] = write_list(sp_dir / f"{sp}.txt", lists[sp])
    if frozen_test and old_info.get("test_sha1") and old_info["test_sha1"] != hashes["test"]:
        print("[알림] 테스트 그룹은 그대로지만, 이미지 수가 달라져 test.txt 해시가 바뀌었습니다 "
              "(같은 그룹의 이미지를 더 받았거나 덜 받은 경우).")

    # 요약 -----------------------------------------------------------------------
    deb = {sp: sum(1 for r in use if r["split"] == sp and int(r["n_debris"] or 0) > 0) for sp in SPLITS}
    n_all = {sp: len(lists[sp]) for sp in SPLITS}
    info = {
        "group": args.group, "ratios": ratios, "seed": args.seed,
        "created": old_info.get("created", now), "updated": now,
        "n_groups": collections.Counter(assigned[g] for g in groups),
        "n_images": n_all, "n_debris_images": deb,
        "test_sha1": hashes["test"], "list_sha1": hashes,
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n그룹 단위: {args.group} / 그룹 {len(groups):,}개 (이번에 새로 배정: {dict(new_cnt)})")
    tot_deb = sum(deb.values()) or 1
    for sp in SPLITS:
        print(f"  {sp:5s}: 이미지 {n_all[sp]:>8,}장, 낙하물 있는 이미지 {deb[sp]:>8,}장 ({deb[sp] / tot_deb:5.1%}), "
              f"그룹 {info['n_groups'][sp]:,}개")

    print("\n조건별 (낙하물 있는 이미지: 학습 / 검증 / 테스트, 그룹 수)")
    per = collections.defaultdict(collections.Counter)
    ngrp = collections.defaultdict(set)
    for r in use:
        if int(r["n_debris"] or 0) > 0:
            per[r["cond"]][r["split"]] += 1
            ngrp[r["cond"]].add(r["group_id"])
    warn = []
    for c in sorted(per):
        p = per[c]
        print(f"  {c:16s} {p['train']:>7,} / {p['val']:>6,} / {p['test']:>6,}   그룹 {len(ngrp[c])}개")
        if p["test"] == 0 or p["val"] == 0:
            warn.append(c)
    if warn:
        print(f"\n[주의] 검증 또는 테스트에 하나도 없는 조건: {warn}")
        print("       그룹(차량+날짜)이 적은 조건입니다. 데이터를 더 받거나 --group session 으로 다시 나누는 것을 검토하세요.")
    print(f"\n[저장] {sp_dir}/train.txt, val.txt, test.txt, groups.csv, split_info.json (테스트 해시 {hashes['test']})")


if __name__ == "__main__":
    main()
