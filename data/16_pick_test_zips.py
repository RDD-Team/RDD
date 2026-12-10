#!/usr/bin/env python3
"""16. 테스트 이미지를 늘릴 묶음 고르기 - 아직 안 받은 이미지 묶음을 '테스트 분할 소형 박스를 그룹 폭 넓게' 늘리는 순서로 (표준 라이브러리만)

원리:
  - 테스트 분할(work/splits/test.txt)의 낙하물 정답을 07 과 같은 규칙으로 셈 (objects.csv 의 is_debris=1, 라벨 크기로 자르고
    크기 0·중복은 뺌, 크기 S·M·L 은 objects.csv 의 size)
  - 이미 받은 것 = work/yolo/test.txt 에 든 이미지. 후보 = .done 이 없는 이미지 묶음 중 아직 없는 테스트 이미지가 든 것
    (.done 이 있는데 빠진 이미지는 AI Hub 압축 자체에 없는 것 - 예: 41777 - 이라 다시 받아도 안 늘어남)
  - 점수 = Δ(그룹별 테스트 소형 수의 제곱근 합) / GB. 같은 수라도 새 그룹·작은 그룹에 들어가면 크게 침
    (한 그룹에 소형이 몰리지 않게 그룹 폭을 넓히는 쪽 우선). 동점은 (소형 + 0.1×(중형+대형)) / GB
  - 소형을 하나도 늘리지 않는 묶음은 표에 넣지 않음

사용:
  python3 data/16_pick_test_zips.py --top 11
결과 (기존 image_keys.txt·zip_stats.csv 는 건드리지 않음):
  work/meta/image_keys_test.txt   받을 filekey (순서대로, 공백 구분) - --top 개만
  work/meta/test_zips_plan.md·csv 전체 순서 표, 누적 50·100·200GB 요약
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import default_work, iter_csv, read_list, sha1_of_list, write_csv  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST_SHA1 = "bf27d811b97c"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--raw", default=str(HERE.parent / "raw"))
    ap.add_argument("--top", type=int, default=0, help="image_keys_test.txt 에 넣을 앞 순서 개수 (0 = 표 전부)")
    a = ap.parse_args()
    work = Path(a.work).expanduser()
    meta, raw = work / "meta", Path(a.raw).expanduser()

    test = read_list(work / "splits" / "test.txt")
    if sha1_of_list(test) != TEST_SHA1:
        sys.exit(f"[중단] splits/test.txt 해시가 {sha1_of_list(test)} 입니다 (고정 {TEST_SHA1}).")
    T = set(test)
    have = {os.path.basename(x) for x in read_list(work / "yolo" / "test.txt")}
    zs = list(csv.DictReader(open(meta / "zip_stats.csv", encoding="utf-8")))
    by_label = {r["label_key"]: r for r in zs}
    by_img = {r["img_key"]: r for r in zs}
    done = {k for k in os.listdir(raw / "images") if (raw / "images" / k / ".done").exists()}

    info = {}
    for n, lk, g, W, H in iter_csv(meta / "images.csv", ("image", "label_key", "group_id", "width", "height")):
        if n in T:
            info[n] = (lk, g, float(W or 1280), float(H or 720))
    sizes = collections.defaultdict(list)
    seen = set()
    for n, deb, x1, y1, x2, y2, size in iter_csv(meta / "objects.csv",
                                                 ("image", "is_debris", "x1", "y1", "x2", "y2", "size")):
        if deb != "1" or n not in info:
            continue
        W, H = info[n][2], info[n][3]
        try:
            b = [min(max(float(x1), 0.0), W), min(max(float(y1), 0.0), H),
                 min(max(float(x2), 0.0), W), min(max(float(y2), 0.0), H)]
        except ValueError:
            continue
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        key = (n, *(round(v, 1) for v in b))
        if key in seen:
            continue
        seen.add(key)
        sizes[n].append(size)

    cur, curM, curL, cur_img = collections.Counter(), 0, 0, len(have)
    for n in have:
        for s in sizes.get(n, ()):
            if s == "S":
                cur[info[n][1]] += 1
            elif s == "M":
                curM += 1
            else:
                curL += 1
    start = {"S": sum(cur.values()), "groups": len(cur), "M": curM, "L": curL, "imgs": cur_img,
             "top": cur.most_common(1)}
    total_S = collections.Counter()
    for n, (_, g, _, _) in info.items():
        total_S[g] += sum(s == "S" for s in sizes.get(n, ()))
    total_S = +total_S

    cand = collections.defaultdict(lambda: {"imgs": 0, "S": 0, "M": 0, "L": 0, "gS": collections.Counter()})
    unreachable = collections.Counter()
    for n, (lk, g, _, _) in info.items():
        if n in have:
            continue
        z = by_label.get(lk)
        if z is None or z["img_key"] in done:
            unreachable["S"] += sum(s == "S" for s in sizes.get(n, ()))
            unreachable["imgs"] += 1
            continue
        d = cand[z["img_key"]]
        d["imgs"] += 1
        for s in sizes.get(n, ()):
            d[s] += 1
            if s == "S":
                d["gS"][g] += 1
    cand = {k: d for k, d in cand.items() if d["S"] > 0}

    def F(c):
        return sum(math.sqrt(v) for v in c.values())

    rows, gb = [], 0.0
    while cand:
        best, bs = None, None
        for ik, d in cand.items():
            size = float(by_img[ik]["size_gb"])
            c2 = cur.copy()
            c2.update(d["gS"])
            sc = ((F(c2) - F(cur)) / size, (d["S"] + 0.1 * (d["M"] + d["L"])) / size)
            if bs is None or sc > bs:
                best, bs = ik, sc
        d = cand.pop(best)
        size = float(by_img[best]["size_gb"])
        new_groups = sorted(g for g in d["gS"] if cur[g] == 0)
        cur.update(d["gS"])
        curM += d["M"]
        curL += d["L"]
        cur_img += d["imgs"]
        gb += size
        top_g, top_n = cur.most_common(1)[0]
        rows.append({
            "order": len(rows) + 1, "img_key": best, "zip": by_img[best]["zip"], "aihub_split": by_img[best]["split"],
            "size_gb": f"{size:.2f}", "cum_gb": f"{gb:.1f}", "add_test_images": d["imgs"], "add_S": d["S"],
            "add_M": d["M"], "add_L": d["L"],
            "S_by_group": ";".join(f"{g}:{c}" for g, c in d["gS"].most_common()), "new_groups": ";".join(new_groups),
            "cum_test_images": cur_img, "cum_S": sum(cur.values()), "cum_S_groups": len(cur), "cum_M": curM,
            "cum_L": curL, "top_group": top_g, "top_group_share": f"{top_n / sum(cur.values()):.3f}",
            "score": f"{bs[0]:.3f}", "selected": int(a.top <= 0 or len(rows) < a.top),
        })

    fields = list(rows[0].keys()) if rows else []
    write_csv(meta / "test_zips_plan.csv", rows, fields)
    sel = [r for r in rows if r["selected"]]
    keys = " ".join(r["img_key"] for r in sel)
    (meta / "image_keys_test.txt").write_text(keys + "\n", encoding="utf-8")

    def at(limit):
        ok = [r for r in rows if float(r["cum_gb"]) <= limit]
        return ok[-1] if ok else None

    md = ["# 테스트 이미지 묶음 계획 (16_pick_test_zips.py)", "",
          f"- 테스트 분할 해시 {TEST_SHA1} (확인함), 테스트 분할 소형 {sum(total_S.values()):,}개 / {len(total_S)}그룹",
          f"- 지금 받은 테스트 이미지 {start['imgs']:,}장: 소형 {start['S']:,}개 / {start['groups']}그룹, 중형 {start['M']:,}, 대형 {start['L']:,}",
          f"- 이미 받은(.done) 묶음에 없어 받을 수 없는 테스트 이미지 {unreachable['imgs']:,}장 (소형 {unreachable['S']:,}개)",
          "- 점수: Δ(그룹별 테스트 소형 수의 제곱근 합)/GB, 동점은 (소형+0.1×(중형+대형))/GB. 소형을 늘리지 않는 묶음은 뺌",
          f"- **받을 묶음: {len(sel)}개, {sum(float(r['size_gb']) for r in sel):.1f}GB** → `work/meta/image_keys_test.txt`: `{keys}`", "",
          "| # | 받음 | filekey | 묶음 | GB | 누적GB | +테스트 이미지 | +소형 | 소형 그룹 (★새 그룹) | 누적 소형 / 그룹 | 가장 큰 그룹 비중 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        grp = ", ".join(("★" if g.split(":")[0] in r["new_groups"].split(";") else "") + g.replace(":", " ")
                        for g in r["S_by_group"].split(";"))
        md.append(f"| {r['order']} | {'✓' if r['selected'] else ''} | {r['img_key']} | {r['zip']} | {r['size_gb']} | "
                  f"{r['cum_gb']} | {r['add_test_images']:,} | {r['add_S']:,} | {grp} | {r['cum_S']:,} / {r['cum_S_groups']} | "
                  f"{r['top_group']} {float(r['top_group_share']):.0%} |")
    md += ["", "## 누적 용량별", "", "| 누적 용량 | 묶음 | 테스트 이미지 | 소형 | 소형 그룹 | 중형 | 대형 |", "|---|---|---|---|---|---|---|",
           f"| 지금 | 0 | {start['imgs']:,} | {start['S']:,} | {start['groups']} | {start['M']:,} | {start['L']:,} |"]
    for lim in (50, 100, 200, float("inf")):
        r = at(lim)
        if r:
            lab = f"{lim:.0f}GB 이하 ({r['cum_gb']})" if lim != float("inf") else f"표 전부 ({r['cum_gb']})"
            md.append(f"| {lab} | {r['order']} | {r['cum_test_images']:,} | {r['cum_S']:,} | {r['cum_S_groups']} | "
                      f"{r['cum_M']:,} | {r['cum_L']:,} |")
    (meta / "test_zips_plan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[저장] {meta}/image_keys_test.txt ({len(sel)}개), test_zips_plan.md, test_zips_plan.csv")


if __name__ == "__main__":
    main()
