#!/usr/bin/env python3
"""11. B3 학습 데이터 - b1_train 낙하물 이미지를 통째로 줄여 회색(114) 1280×720 바탕의 무작위 위치에 놓은 2,000장

B3 = B1 원본(b1_train 21,053장, 그대로) + 이 2,000장 (data_b3.yaml). 학습 중 검증은 B1 과 같은 val_monitor
원본은 b1_train 의 낙하물 이미지에서만 고름 (검증·테스트 이미지는 안 씀. 마지막에 확인)
목표: 줄인 뒤 낙하물 크기 √(w·h) 가 16~32px (실패 분석의 S 구간 = 합성 v0 와 같은 목표)
1) 축소 비율 s ∈ [0.25, 0.75]: 이미지마다 '줄인 뒤 16~32px 이고 한 변이 4px 이상인 박스 수' 가 가장 많은 구간
   (같으면 4px 미만으로 빠지는 박스가 적은 구간) 에서 로그 균등으로 뽑음. 위치는 캔버스 안에서 균등 (seed + 원본 이름으로 고정)
2) 원본: 그 비율에서 낙하물의 2/3 이상이 16~32px 가 되는 이미지가 후보.
   칸(날씨×시간대)별 장수 = b1_train 낙하물 이미지 비율 -> 칸 안에서 그룹 -> 클립 -> 프레임 고르게 (03 의 spread_pick)
3) cv2.INTER_AREA 로 줄여 회색 캔버스에 붙임. 라벨 = B1 라벨과 같은 박스(objects.csv 낙하물을 05 규칙으로 정리해
   work/yolo/labels/train 과 같은지 확인)를 같은 배율·위치로 옮김. 한 변이 4px 미만이 된 박스는 라벨에서 뺌
4) data_b3.yaml: train = [work/yolo/b1_train.txt (B1 목록 파일 그대로), b3_train.txt], val = work/yolo/val_monitor.txt
   Ultralytics 라벨 캐시: 학습 목록은 <out>/labels/train.cache 에 새로 생김 (정렬하면 <out> 경로가 work/yolo 보다 먼저),
   val_monitor 는 기존 work/yolo/labels/val.cache 와 해시가 같아 읽기만 함 (같은지 확인하고, 다르면 실패로 알림)

사용 (venv: unset PYTHONPATH; source .venv/bin/activate):
  python data/11_make_b3.py             만들기 (몇 분) -> work/b3/
  python data/11_make_b3.py --check     확인만 (아무것도 쓰지 않음). b3_train_eval.sh 가 학습 전후에 부름
옵션 (기본값): --n 2000 --scale 0.25,0.75 --target 16,32 --min-side 4 --min-frac 2/3 --canvas 1280x720 --fill 114
             --seed 0 --preview 20 --out work/b3 --overwrite
결과 work/b3/: images/train/b3_<원본>.png, labels/train/b3_<원본>.txt, b3_train.txt, b3_used_sources.txt, data_b3.yaml,
  b3_images.csv, b3_boxes.csv, b3_report.md, yolo_info.json, preview/b3_preview_*.png
raw/·work/ 의 기존 파일은 읽기만 함. --out 폴더가 이미 있으면 중단 (--overwrite: 이 스크립트가 만든 파일만 지우고 다시)
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (DEBRIS_TYPES, KO, TIMES, default_work, iter_csv, read_list, sha1_of_list,  # noqa: E402
                    write_csv)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B1S = _load("b1_subset", "03_b1_subset.py")  # 고르게 뽑기 spread_pick·group_of·clip_of (03 과 같은 방식)
MY = _load("make_yolo", "05_make_yolo.py")  # 라벨 줄 yolo_line·PNG 크기 png_size·크기 인자 parse_wh (05 와 같은 규칙)

CLS = list(DEBRIS_TYPES)
IMG_COLS = ("image", "split", "cond", "weather", "time", "road", "group_id", "day_id", "video_id", "vehicle", "date",
            "clock", "cam", "frame", "width", "height", "img_path")
EDGES = [0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, math.inf]  # 크기 표 구간 (√(w·h), px)
SIZE4 = [("XS", 0, 16), ("S", 16, 32), ("M", 32, 96), ("L", 96, math.inf)]  # 실패 분석과 같은 구간 (면적 16², 32², 96²)
PROTECT = ("labels/train.cache", "labels/val.cache")  # work/yolo 아래 B1 라벨 캐시. B3 학습이 다시 쓰면 안 됨
OUT_FILES = ("b3_train.txt", "b3_used_sources.txt", "data_b3.yaml", "b3_images.csv", "b3_boxes.csv", "b3_report.md",
             "yolo_info.json")
MADE_BY = "11_make_b3.py"
SCAN_ARGS = str((False, 1, None, False))  # Ultralytics 8.4 탐지 라벨 캐시 해시의 끝 항목 (keypoints, nc, kpt_shape, single_cls)
ALT_RANGES = [(0.2, 0.8), (0.3, 0.7)]  # 근거 표: 축소 비율 범위 민감도
ALT_FRACS = [Fraction(1, 2), Fraction(1)]  # 근거 표: 후보 기준 비교


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def ko(v: str) -> str:
    return KO.get(v, v)


def cond_ko(c: str) -> str:
    w, _, t = c.partition("-")
    return f"{ko(w)}·{ko(t)}"


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def frac_ko(f: Fraction) -> str:
    return "전부" if f == 1 else f"{f} 이상"


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def file_sha1(path: Path) -> str | None:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def parse_pair(s: str) -> tuple[float, float]:
    try:
        a, b = (float(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("'작은값,큰값' 형식 (예: 0.25,0.75)") from None
    if not 0 < a < b:
        raise argparse.ArgumentTypeError("0 < 작은값 < 큰값 이어야 합니다")
    return a, b


def size_bin(d: float) -> int:
    for i in range(len(EDGES) - 1):
        if d < EDGES[i + 1]:
            return i
    return len(EDGES) - 2


def size4(d: float) -> str:
    return next(k for k, _lo, hi in SIZE4 if d < hi)


def bin_label(i: int) -> str:
    lo, hi = EDGES[i], EDGES[i + 1]
    if lo == 0:
        return f"{hi} 미만"
    return f"{lo} 이상" if hi == math.inf else f"{lo}~{hi}"


def largest_remainder(counts: dict, total: int) -> dict:
    n = sum(counts.values())
    if n <= 0 or total <= 0:
        return {k: 0 for k in counts}
    raw = {k: total * v / n for k, v in counts.items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), str(k)))[: total - sum(q.values())]:
        q[k] += 1
    return q


def alloc_capped(weights: dict, caps: dict, total: int) -> dict | None:
    """weights 비율대로 total 개를 나눔 (최대 나머지 방식). caps 를 넘는 칸은 caps 로 정하고 남은 수를 다른 칸에 다시 비율대로.
    후보가 모자라 total 을 못 채우면 None"""
    if sum(caps.get(k, 0) for k in weights) < total:
        return None
    q, active, rem = {}, set(weights), total
    while active:
        lr = largest_remainder({k: weights[k] for k in active}, rem)
        over = [k for k in sorted(active) if lr[k] > caps.get(k, 0)]
        if not over:
            q.update(lr)
            return q
        for k in over:
            q[k] = caps.get(k, 0)
            rem -= q[k]
            active.discard(k)
    return q if rem == 0 else None


def windows(sizes, s_lo, s_hi, t_lo, t_hi, min_side):
    """박스 (w, h) 목록 -> 축소 비율 s 의 구간마다 (목표 크기 t_lo ≤ s·√(wh) < t_hi 이고 한 변 ≥ min_side 인 박스 수,
    한 변 < min_side 로 빠지는 박스 수). 가장 좋은 (목표 박스 수 최대, 같으면 빠지는 수 최소) 구간들과 그 두 값.
    구간 경계는 박스마다 t_lo/d, t_hi/d, min_side/m 이라 구간 안에서는 두 값이 일정함 (가운데 한 점으로 셈)"""
    dm, bps = [], {s_lo, s_hi}
    for w, h in sizes:
        d, m = math.sqrt(w * h), min(w, h)
        dm.append((d, m))
        for v in (t_lo / d, t_hi / d, min_side / m):
            if s_lo < v < s_hi:
                bps.add(v)
    bps = sorted(bps)
    best, win = None, []
    for lo, hi in zip(bps, bps[1:]):
        s = math.sqrt(lo * hi)
        on = drop = 0
        for d, m in dm:
            if s * m < min_side:
                drop += 1
            elif t_lo <= s * d < t_hi:
                on += 1
        key = (on, -drop)
        if best is None or key > best:
            best, win = key, [(lo, hi)]
        elif key == best:
            win.append((lo, hi))
    return best[0], -best[1], win


def b3_name(src: str) -> str:
    return f"b3_{Path(src).stem}.png"


# --------------------------------------------------------------------------
# 계획: 후보 -> 칸별 장수 -> 고르게 뽑기 -> 이미지마다 비율·위치·옮긴 박스 (그림은 아직 안 만듦)
# --------------------------------------------------------------------------
def make_plan(a, deb, meta, boxes, cond_w, s_rng, min_frac, wcache) -> dict:
    CW, CH = a.canvas
    t_lo, t_hi = a.target
    if s_rng not in wcache:
        wcache[s_rng] = {n: windows([(b[3] - b[1], b[4] - b[2]) for b in boxes[n]], *s_rng, t_lo, t_hi, a.min_side)
                         for n in deb}
    W = wcache[s_rng]
    elig = [n for n in deb if W[n][0] >= 1 and Fraction(W[n][0], len(boxes[n])) >= min_frac]
    caps = collections.Counter(meta[n]["cond"] for n in elig)
    quota = alloc_capped(cond_w, caps, a.n)
    plan = {"s_range": s_rng, "min_frac": min_frac, "elig": elig, "caps": dict(caps), "quota": quota}
    if quota is None:
        return plan
    rng = random.Random(a.seed)
    by_c = collections.defaultdict(list)
    for n in elig:
        by_c[meta[n]["cond"]].append(meta[n])
    picked = []
    for c in sorted(quota):
        got = B1S.spread_pick(by_c[c], quota[c], rng)
        if len(got) != quota[c]:
            sys.exit(f"[오류] {c} 칸에서 {quota[c]}장을 못 뽑았습니다 ({len(got)}장)")
        picked += [r["image"] for r in got]
    per = {}
    for n in sorted(picked):
        on, _drop, win = W[n]
        r = random.Random(f"{a.seed}:{n}")
        lo, hi = win[r.choices(range(len(win)), weights=[math.log(y / x) for x, y in win])[0]]
        s = math.exp(r.uniform(math.log(lo), math.log(hi)))
        nw, nh = max(1, round(CW * s)), max(1, round(CH * s))
        x0, y0 = r.randint(0, CW - nw), r.randint(0, CH - nh)
        sx, sy = nw / CW, nh / CH
        bx = []
        for k, (cls, x1, y1, x2, y2, _line) in enumerate(boxes[n]):
            nb = (x0 + x1 * sx, y0 + y1 * sy, x0 + x2 * sx, y0 + y2 * sy)
            w2, h2 = nb[2] - nb[0], nb[3] - nb[1]
            bx.append({"k": k, "cls": cls, "src": (x1, y1, x2, y2), "new": nb, "w": w2, "h": h2,
                       "d": math.sqrt(w2 * h2), "d0": math.sqrt((x2 - x1) * (y2 - y1)),
                       "keep": min(w2, h2) >= a.min_side, "orig_small": min(x2 - x1, y2 - y1) < a.min_side})
        per[n] = {"s": s, "nw": nw, "nh": nh, "x0": x0, "y0": y0, "sx": sx, "sy": sy, "boxes": bx, "plan_on": on}
    plan.update(picked=sorted(picked), per=per)
    return plan


def plan_stats(plan: dict, meta: dict, t_lo: float, t_hi: float) -> dict:
    st = {"s_range": plan["s_range"], "min_frac": plan["min_frac"], "elig": len(plan["elig"]), "ok": plan["quota"] is not None}
    if not st["ok"]:
        return st
    per = plan["per"]
    kept = [b for p in per.values() for b in p["boxes"] if b["keep"]]
    nk = len(kept)
    c4 = collections.Counter(size4(b["d"]) for b in kept)
    st.update(
        picked=len(per), groups=len({B1S.group_of(meta[n]) for n in per}), clips=len({B1S.clip_of(meta[n]) for n in per}),
        kept=nk, dropped=sum(1 for p in per.values() for b in p["boxes"] if not b["keep"]),
        target=sum(t_lo <= b["d"] < t_hi for b in kept), **{k: c4[k] for k, _, _ in SIZE4},
        per_img=nk / len(per), s_med=statistics.median(p["s"] for p in per.values()))
    return st


# --------------------------------------------------------------------------
# 그림 만들기
# --------------------------------------------------------------------------
def write_images(a, plan, meta, work: Path, out: Path):
    import cv2
    import numpy as np
    CW, CH = a.canvas
    img_dir, lab_dir = out / "images" / "train", out / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    rows_img, rows_box, n_dup = [], [], 0
    t0 = time.time()
    for i, n in enumerate(plan["picked"], 1):
        p = plan["per"][n]
        src = work / "yolo" / "images" / "train" / n  # B1 이 학습에 쓴 경로 (원본 PNG 링크)
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (CH, CW):
            sys.exit(f"[오류] 원본을 못 읽었거나 크기가 {CW}x{CH} 가 아닙니다: {src}")
        small = cv2.resize(im, (p["nw"], p["nh"]), interpolation=cv2.INTER_AREA)
        canvas = np.full((CH, CW, 3), a.fill, np.uint8)
        canvas[p["y0"]:p["y0"] + p["nh"], p["x0"]:p["x0"] + p["nw"]] = small
        name = b3_name(n)
        if not cv2.imwrite(str(img_dir / name), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            sys.exit(f"[오류] 저장 실패: {img_dir / name}")
        lines = []
        for b in p["boxes"]:
            if not b["keep"]:
                continue
            ln = MY.yolo_line(*b["new"], CW, CH)
            if ln in lines:
                n_dup += 1
            elif ln is not None:
                lines.append(ln)
        (lab_dir / f"{Path(name).stem}.txt").write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")
        m = meta[n]
        kept = [b for b in p["boxes"] if b["keep"]]
        c4 = collections.Counter(size4(b["d"]) for b in kept)
        rows_img.append({
            "b3_image": name, "source": n, "group_id": B1S.group_of(m), "clip_id": B1S.clip_of(m), "cond": m["cond"],
            "weather": m["weather"], "time": m["time"], "road": m["road"], "scale": f"{p['s']:.4f}",
            "new_w": p["nw"], "new_h": p["nh"], "x0": p["x0"], "y0": p["y0"], "n_src_boxes": len(p["boxes"]),
            "n_kept": len(lines), "n_dropped": len(p["boxes"]) - len(kept),
            "n_dropped_orig_small": sum(1 for b in p["boxes"] if not b["keep"] and b["orig_small"]),
            "n_target": sum(a.target[0] <= b["d"] < a.target[1] for b in kept),
            **{f"n_{k.lower()}": c4[k] for k, _, _ in SIZE4}, "src_path": str(src)})
        for b in p["boxes"]:
            (x1, y1, x2, y2), (X1, Y1, X2, Y2) = b["src"], b["new"]
            rows_box.append({
                "b3_image": name, "source": n, "box_idx": b["k"], "cls": b["cls"],
                "src_x1": f"{x1:.1f}", "src_y1": f"{y1:.1f}", "src_x2": f"{x2:.1f}", "src_y2": f"{y2:.1f}",
                "src_w": f"{x2 - x1:.1f}", "src_h": f"{y2 - y1:.1f}", "src_size": f"{b['d0']:.1f}",
                "x1": f"{X1:.2f}", "y1": f"{Y1:.2f}", "x2": f"{X2:.2f}", "y2": f"{Y2:.2f}",
                "w": f"{b['w']:.2f}", "h": f"{b['h']:.2f}", "size": f"{b['d']:.2f}", "size4": size4(b["d"]),
                "kept": int(b["keep"]),
                "drop_reason": "" if b["keep"] else ("원래부터 한 변 4px 미만" if b["orig_small"] else "줄여서 한 변 4px 미만")})
        if i % 250 == 0 or i == len(plan["picked"]):
            print(f"  그림 {i:,}/{len(plan['picked']):,}장 ({time.time() - t0:.0f}초)", flush=True)
    return rows_img, rows_box, n_dup


def pick_preview(plan: dict, meta: dict, k: int, seed: int) -> list[str]:
    """시간대 비율대로 나눈 뒤 시간대 안에서 그룹 -> 클립 -> 프레임 고르게"""
    k = min(k, len(plan["picked"]))
    if k <= 0:
        return []
    by_t = collections.defaultdict(list)
    for n in plan["picked"]:
        by_t[meta[n]["time"]].append(meta[n])
    q = largest_remainder({t: len(v) for t, v in by_t.items()}, k)
    rng = random.Random(f"{seed}:preview")
    out = []
    for t in sorted(q, key=lambda t: TIMES.index(t) if t in TIMES else 99):
        out += [r["image"] for r in B1S.spread_pick(by_t[t], q[t], rng)]
    return out


def draw_preview(a, items: list[dict], path: Path, title: str):
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # 옛 Pillow
            return ImageFont.load_default()

    CW, CH = a.canvas
    hw, hh, cw, ch = CW // 2, CH // 2, CW // 4, CH // 4
    gap_in, gap, cap_h, head_h, cols = 6, 18, 46, 64, 2
    tile_w = 2 * hw + gap_in
    rows_n = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * gap, head_h + rows_n * (hh + cap_h + gap) + gap),
                      (250, 250, 250))
    dr = ImageDraw.Draw(sheet)
    f_t, f_c = font(20), font(15)
    dr.text((gap, 12), title, fill=(0, 0, 0), font=f_t)
    for i, it in enumerate(items):
        r, c = divmod(i, cols)
        ox, oy = gap + c * (tile_w + gap), head_h + r * (hh + cap_h + gap)
        im = Image.open(it["path"]).convert("RGB")
        kept = [b for b in it["boxes"] if b["keep"]]
        drop = [b for b in it["boxes"] if not b["keep"]]
        ref = kept or it["boxes"]
        if ref:
            ux1, uy1 = min(b["new"][0] for b in ref), min(b["new"][1] for b in ref)
            ux2, uy2 = max(b["new"][2] for b in ref), max(b["new"][3] for b in ref)
            if ux2 - ux1 > cw or uy2 - uy1 > ch:  # 박스가 넓게 퍼져 있으면 가장 큰 박스 중심
                ux1, uy1, ux2, uy2 = max(ref, key=lambda b: b["d"])["new"]
        else:
            ux1, uy1, ux2, uy2 = it["x0"], it["y0"], it["x0"] + it["nw"], it["y0"] + it["nh"]
        zx = int(min(max((ux1 + ux2) / 2 - cw / 2, 0), CW - cw))
        zy = int(min(max((uy1 + uy2) / 2 - ch / 2, 0), CH - ch))
        A = im.resize((hw, hh), Image.Resampling.BILINEAR)
        B = im.crop((zx, zy, zx + cw, zy + ch)).resize((hw, hh), Image.Resampling.NEAREST)
        dA, dB = ImageDraw.Draw(A), ImageDraw.Draw(B)
        fa, fb = hw / CW, hw / cw
        dA.rectangle([zx * fa, zy * fa, (zx + cw) * fa, (zy + ch) * fa], outline=(255, 210, 0), width=1)
        for bs, col in ((drop, (255, 40, 40)), (kept, (40, 255, 40))):
            for b in bs:
                x1, y1, x2, y2 = b["new"]
                dA.rectangle([x1 * fa - 2, y1 * fa - 2, x2 * fa + 2, y2 * fa + 2], outline=col, width=2)
                dB.rectangle([(x1 - zx) * fb - 1, (y1 - zy) * fb - 1, (x2 - zx) * fb + 1, (y2 - zy) * fb + 1],
                             outline=col, width=2)
        sheet.paste(A, (ox, oy))
        sheet.paste(B, (ox + hw + gap_in, oy))
        ds = [b["d"] for b in kept] or [0.0]
        dr.text((ox, oy + hh + 4), f"#{it['no']:02d}  {it['time']} / {it['weather']} / {it['road']}   scale {it['s']:.3f}"
                                   f" -> {it['nw']}x{it['nh']} at ({it['x0']},{it['y0']})", fill=(0, 0, 0), font=f_c)
        dr.text((ox, oy + hh + 24), f"kept {len(kept)} (16-32px: {it['n_target']}), dropped {len(drop)}   "
                                    f"sqrt(wh) {min(ds):.0f}-{max(ds):.0f}px   group {it['group']}   {it['name'][:46]}",
                fill=(70, 70, 70), font=f_c)
    sheet.save(path)


# --------------------------------------------------------------------------
# 확인 (만든 뒤 + --check). 아무것도 쓰지 않음
# --------------------------------------------------------------------------
def run_checks(work: Path, out: Path, info: dict, extra_idx: list[int] | None = None) -> list[tuple[bool, str]]:
    import cv2
    import numpy as np
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import IMG_FORMATS, get_hash, img2label_paths, load_dataset_cache_file
    from ultralytics.utils import YAML  # 학습 때 data yaml 을 읽는 것과 같은 해석기 (venv 에 PyYAML 없음)
    res = []

    def add(ok, msg):
        res.append((bool(ok), msg))
        print(("  [통과] " if ok else "  [실패] ") + msg, flush=True)

    prm = info.get("params") or {}
    CW, CH = prm.get("canvas", [1280, 720])
    fill, min_side = prm.get("fill", 114), prm.get("min_side", 4.0)
    sp = work / "splits"
    b1_names = read_list(sp / "b1_train.txt")
    b1 = set(b1_names)
    held = {s: set(read_list(sp / f"{s}.txt")) if (sp / f"{s}.txt").exists() else None for s in ("val", "test")}
    with open(out / "b3_images.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    srcs = [r["source"] for r in rows]
    n_exp = (info.get("counts") or {}).get("images")

    # 1) 원본: b1_train 안, split=train, 검증·테스트와 안 겹침
    add(len(rows) == n_exp and len(set(srcs)) == len(srcs), f"B3 {len(rows):,}장 (기록 {n_exp}), 원본이 서로 다름")
    outside = [s for s in srcs if s not in b1]
    add(not outside, f"원본 {len(srcs) - len(outside):,}/{len(srcs):,}장이 b1_train(work/splits/b1_train.txt) 안"
                     + (f" — 밖: {outside[:3]}" if outside else ""))
    want, split_of = set(srcs), {}
    for name, split in iter_csv(work / "meta" / "images.csv", ("image", "split")):
        if name in want:
            split_of[name] = split
    bad = [s for s in srcs if split_of.get(s) != "train"]
    add(not bad, "원본이 모두 images.csv 에서 split=train" + (f" — 아님: {bad[:3]}" if bad else ""))
    for s, names in held.items():
        if names is None:
            add(False, f"splits/{s}.txt 가 없어 대조를 못 함")
            continue
        hit = [x for x in srcs if x in names]
        add(not hit, f"원본 중 {'검증' if s == 'val' else '테스트'} 분할 이미지 {len(hit)}장 (0 이어야 함)")

    # 2) 이름·목록
    names = [r["b3_image"] for r in rows]
    add(all(nm == b3_name(s) for nm, s in zip(names, srcs)), "B3 이름 = b3_<원본 이름>")
    add(read_list(out / "b3_used_sources.txt") == sorted(srcs), "b3_used_sources.txt = 원본 이름 목록")
    b3_lines = read_list(out / "b3_train.txt")
    add(b3_lines == [str(out / "images" / "train" / nm) for nm in sorted(names)],
        f"b3_train.txt {len(b3_lines):,}줄 = B3 그림 절대 경로")

    # 3) 그림·라벨 파일
    size_bad, lab_bad, coord_bad, src_bad, n_lab = [], [], [], [], 0
    for r in rows:
        nm = r["b3_image"]
        if MY.png_size(str(out / "images" / "train" / nm)) != (CW, CH):
            size_bad.append(nm)
        try:
            lines = (out / "labels" / "train" / f"{Path(nm).stem}.txt").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            lab_bad.append(nm)
            continue
        if len(lines) != int(r["n_kept"]) or int(r["n_kept"]) + int(r["n_dropped"]) != int(r["n_src_boxes"]):
            lab_bad.append(nm)
        for ln in lines:
            t = ln.split()
            ok = len(t) == 5 and t[0] == "0"
            if ok:
                cx, cy, w, h = map(float, t[1:])
                e = 1e-6
                ok = (cx - w / 2 >= -e and cx + w / 2 <= 1 + e and cy - h / 2 >= -e and cy + h / 2 <= 1 + e
                      and min(w * CW, h * CH) >= min_side - 1e-3)
            coord_bad += [] if ok else [nm]
            n_lab += 1
        src_lab = work / "yolo" / "labels" / "train" / f"{Path(r['source']).stem}.txt"
        try:
            if len(src_lab.read_text(encoding="utf-8").splitlines()) != int(r["n_src_boxes"]):
                src_bad.append(r["source"])
        except FileNotFoundError:
            src_bad.append(r["source"])
    add(not size_bad, f"B3 그림이 모두 {CW}×{CH} PNG" + (f" — 아님: {size_bad[:3]}" if size_bad else ""))
    add(not lab_bad, "라벨 txt 가 모두 있고 줄 수 = 남긴 박스, 남김 + 뺌 = 원본 박스" + (f" — 다름: {lab_bad[:3]}" if lab_bad else ""))
    add(not coord_bad, f"라벨 {n_lab:,}줄이 모두 클래스 0, 캔버스 안, 한 변 {min_side:g}px 이상"
                       + (f" — 다름: {coord_bad[:3]}" if coord_bad else ""))
    add(not src_bad, "원본 박스 수 = B1 라벨 txt(work/yolo/labels/train) 줄 수" + (f" — 다름: {src_bad[:3]}" if src_bad else ""))

    # 4) 그림 내용 (표본): 붙인 영역 = 원본을 같은 비율로 줄인 것, 나머지 = 회색
    k = min(len(rows), 50)
    idx = sorted({round(i * (len(rows) - 1) / max(k - 1, 1)) for i in range(k)} | set(extra_idx or []))
    px_bad = []
    for i in idx:
        r = rows[i]
        im = cv2.imread(str(out / "images" / "train" / r["b3_image"]), cv2.IMREAD_COLOR)
        src = cv2.imread(r["src_path"], cv2.IMREAD_COLOR)
        x0, y0, nw, nh = int(r["x0"]), int(r["y0"]), int(r["new_w"]), int(r["new_h"])
        if im is None or src is None:
            px_bad.append(r["b3_image"])
            continue
        small = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        mask = np.ones(im.shape[:2], bool)
        mask[y0:y0 + nh, x0:x0 + nw] = False
        if not (np.array_equal(im[y0:y0 + nh, x0:x0 + nw], small) and bool((im[mask] == fill).all())):
            px_bad.append(r["b3_image"])
    add(not px_bad, f"표본 {len(idx)}장: 붙인 영역 = 원본을 그 비율로 줄인 것과 픽셀까지 같음, 나머지는 모두 {fill}"
                    + (f" — 다름: {px_bad[:3]}" if px_bad else ""))

    # 5) data_b3.yaml 과 목록 (B1 목록 그대로 + B3, 검증은 val_monitor 그대로)
    b1_list, vm_list = work / "yolo" / "b1_train.txt", work / "yolo" / "val_monitor.txt"
    y = YAML.load(out / "data_b3.yaml") or {}
    tr = y.get("train")
    ok = (Path(str(y.get("path"))) == out and isinstance(tr, list) and len(tr) == 2 and Path(tr[0]) == b1_list
          and (out / tr[1]).resolve() == (out / "b3_train.txt").resolve() and Path(str(y.get("val"))) == vm_list
          and "test" not in y)
    add(ok, "data_b3.yaml: train = [work/yolo/b1_train.txt, b3_train.txt], val = work/yolo/val_monitor.txt, test 없음")
    b1_lines = read_list(b1_list)
    b1_base = [os.path.basename(x) for x in b1_lines]
    sub = load_json(sp / "b1_subset.json")
    h1 = sha1_of_list(sorted(b1_base))
    add(h1 == sha1_of_list(sorted(b1_names)) and h1 == (sub.get("b1_train") or {}).get("sha1", h1),
        f"학습 목록의 B1 부분 {len(b1_base):,}장 = b1_train (해시 {h1})")
    all_base = b1_base + [os.path.basename(x) for x in b3_lines]
    add(len(set(all_base)) == len(all_base), f"합친 학습 목록 {len(all_base):,}장, 겹치는 이름 없음 (해시 {sha1_of_list(sorted(all_base))})")
    vm_lines = read_list(vm_list)
    hv = sha1_of_list(sorted(os.path.basename(x) for x in vm_lines))
    add(hv == (sub.get("val_monitor") or {}).get("sha1", hv), f"학습 중 검증 = val_monitor {len(vm_lines):,}장 (해시 {hv})")

    # 6) Ultralytics 라벨 캐시: B3 학습 캐시는 out 안에 새로, B1 의 val_monitor 캐시는 읽기만
    def ul_files(lines):  # Ultralytics get_img_files 와 같은 정렬·거름
        return sorted(x.replace("/", os.sep) for x in lines if x.rpartition(".")[-1].lower() in IMG_FORMATS)

    tr_im = ul_files(b1_lines + b3_lines)
    tr_cache = Path(img2label_paths(tr_im[:1])[0]).parent.with_suffix(".cache")
    add(out in tr_cache.parents, f"B3 학습 라벨 캐시 = {tr_cache} (B1 캐시 아님)")
    va_im = ul_files(vm_lines)
    va_lb = img2label_paths(va_im)
    va_cache = Path(va_lb[0]).parent.with_suffix(".cache")
    try:
        c = load_dataset_cache_file(va_cache)
        same = c.get("version") == DATASET_CACHE_VERSION and c.get("hash") == get_hash(va_lb + va_im + [SCAN_ARGS])
    except Exception:  # noqa: BLE001 - 없거나 못 읽으면 Ultralytics 가 새로 씀
        same = False
    add(same, f"val_monitor 캐시 {va_cache} 와 해시가 같음 -> Ultralytics 가 읽기만 함" if same else
        f"val_monitor 캐시 {va_cache} 와 해시가 다르거나 없음 -> 학습하면 Ultralytics 가 이 파일을 다시 씀")

    # 7) B1 캐시가 만들 때와 같은지
    for rel, rec in (info.get("protected") or {}).items():
        cur = file_sha1(work / "yolo" / rel)
        add(cur == rec.get("sha1"), f"B1 캐시 work/yolo/{rel} 가 만들 때와 같음 (sha1 {str(cur)[:12]})")
    return res


# --------------------------------------------------------------------------
# 보고서
# --------------------------------------------------------------------------
def write_report(a, out: Path, work: Path, R: dict) -> str:
    CW, CH = a.canvas
    t_lo, t_hi = a.target
    st = R["stats"]
    md = [
        "# B3 학습 데이터 — 이미지 전체 축소", "",
        f"- 만든 날 {R['created']} · `data/11_make_b3.py` (seed {a.seed}) · 결과 폴더 `{out}`",
        f"- **B3 = B1 원본 b1_train {R['n_b1']:,}장(그대로) + 이 폴더의 {st['picked']:,}장** (`data_b3.yaml`). "
        f"학습 중 검증은 B1 과 같은 val_monitor {R['n_vm']:,}장",
        f"- 만드는 법: b1_train 의 낙하물 이미지를 통째로 s 배 줄여(cv2.INTER_AREA) {CW}×{CH} 회색({a.fill}) 바탕의 무작위 위치에 놓음. "
        "라벨(B1 과 같은 박스)도 같은 배율·위치로 옮김",
        f"- 원본: b1_train 낙하물 이미지 {st['picked']:,}장, 그룹 {st['groups']}개·클립 {st['clips']:,}개. **검증·테스트 이미지 0장** (7절)",
        f"- 박스: 원본 {R['n_src_boxes']:,}개 → 남김 {st['kept']:,}개 + **뺀 박스 {st['dropped']}개** "
        f"(한 변 {a.min_side:g}px 미만: 줄여서 {R['drop_by_scale']}개, 원래부터 {R['drop_orig']}개). "
        f"남긴 박스 중 **{t_lo:g}~{t_hi:g}px {pct(st['target'], st['kept'])}** ({st['target']:,}개)",
        "",
        "## 1. 근거 — 목표 크기와 축소 비율", "",
        f"- **목표**: 줄인 뒤 낙하물 크기 √(w·h) 가 {t_lo:g}~{t_hi:g}px ({t_lo:g}² ≤ 면적 < {t_hi:g}²). "
        "실패 분석(`work/reports/failure_b1_val/`, 11/25)의 S 구간으로 새 B1 이 검증에서 놓친 낙하물의 49.6%가 여기 있고 "
        "Recall 0.617. 합성 v0 와 같은 목표",
        f"- **b1_train 에는 이 크기가 적음**: 낙하물 박스 {R['b1_all_n']:,}개 중 {t_lo:g}~{t_hi:g}px 는 {R['b1_all_target_pct']}, "
        f"중앙값 {R['b1_all_med']:.0f}px → 더 큰 낙하물을 줄여서 만들어야 함. 중앙값 크기 박스를 {t_lo:g}~{t_hi:g}px 로 만드는 비율은 "
        f"{t_lo / R['b1_all_med']:.2f}~{t_hi / R['b1_all_med']:.2f}",
        f"- **축소 비율 범위 s ∈ [{a.scale[0]:g}, {a.scale[1]:g}]**",
        f"  - 아래 {a.scale[0]:g}: 장면이 {round(CW * a.scale[0])}×{round(CH * a.scale[0])} 보다 작아지지 않게 함 "
        f"(SSD 의 zoom-out 증강도 캔버스를 최대 4배 = 비율 0.25 까지). 더 줄이면 장면이 엄지손톱만 해지고 캔버스의 "
        f"{100 * (1 - a.scale[0] ** 2):.0f}% 넘게 회색",
        f"  - 위 {a.scale[1]:g}: 적어도 {100 * (1 - a.scale[1]):.0f}%는 줄여 B1 원본과 거의 같은 그림이 되지 않게 함",
        "  - 범위를 바꿔도 결과 구성은 거의 같음 (아래 표, 후보 기준은 같게)",
        f"- **이미지마다 비율**: 범위 안에서 '줄인 뒤 {t_lo:g}~{t_hi:g}px 이고 한 변 {a.min_side:g}px 이상인 박스 수' 가 가장 많은 "
        f"구간을 찾고(같으면 {a.min_side:g}px 미만으로 빠지는 박스가 적은 구간), 그 구간 안에서 로그 균등으로 뽑음 "
        f"(크기가 {t_lo:g}~{t_hi:g} 안에 고르게 퍼지게). 한 이미지의 낙하물은 모두 같은 비율로 줄어서, 크기가 다른 낙하물이 섞이면 "
        "일부만 목표 크기가 됨. 위치(왼쪽 위)는 캔버스 안에서 균등. 둘 다 seed 와 원본 이름으로 정해져 다시 돌려도 같음", "",
    ]

    def sim_table(rows, first):
        t = [f"| {first} | 후보 이미지 | {t_lo:g}~{t_hi:g}px | XS | M·L | {t_lo:g}~{t_hi:g}px 박스 수 | 뺀 박스 | 박스/장 | 그룹·클립 | s 중앙값 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, s in rows:
            if not s["ok"]:
                t.append(f"| {label} | {s['elig']:,} | 후보 부족 |" + " |" * 7)
                continue
            t.append(f"| {label} | {s['elig']:,} | {pct(s['target'], s['kept'])} | {pct(s['XS'], s['kept'])} | "
                     f"{pct(s['M'] + s['L'], s['kept'])} | {s['target']:,} | {s['dropped']} | {s['per_img']:.2f} | "
                     f"{s['groups']}·{s['clips']:,} | {s['s_med']:.2f} |")
        return t

    md += sim_table([(f"[{r[0]:g}, {r[1]:g}]" + (" **(채택)**" if r == tuple(a.scale) else ""), s)
                     for r, s in R["sim_ranges"]], f"s 범위 (후보 기준 {a.min_frac})")
    md += ["", "## 2. 근거 — 원본 선택", "",
           f"- **후보**: 그 비율에서 이미지 안 낙하물의 **{frac_ko(a.min_frac)}** 이 {t_lo:g}~{t_hi:g}px 가 되는 이미지 "
           f"(b1_train 낙하물 이미지 {R['n_deb']:,}장 중 {st['elig']:,}장). 후보 기준 비교 (s ∈ [{a.scale[0]:g}, {a.scale[1]:g}]):", ""]
    md += sim_table([(frac_ko(f) + (" **(채택)**" if f == a.min_frac else ""), s) for f, s in R["sim_fracs"]], "후보 기준")
    md += ["",
           "- 기준을 '전부'로 하면 순도는 가장 높지만 낙하물이 1~2개이고 크기가 비슷한 이미지로 치우쳐(박스/장이 가장 적음) 목표 크기 박스 수가 "
           "가장 적음. '1/2'은 목표 박스 수가 비슷하면서 XS·M·L 와 뺀 박스가 늘어남. 그래서 목표 박스 수가 많고 순도도 높은 쪽을 고름",
           "- **고르게 뽑기**: 칸(날씨×시간대)별 장수를 b1_train 낙하물 이미지 비율대로 먼저 정함(최대 나머지 방식, 후보가 모자라는 칸은 "
           "있는 만큼 쓰고 나머지 칸에 비율대로). 그룹만 고르게 하면 그룹이 많은 낮 위주가 돼 B1 과 조건 구성이 달라지기 때문"
           + (f" (칸 없이 그룹 → 클립만으로 뽑으면 낮 {pct(R['alt_time'].get('Day', 0), sum(R['alt_time'].values()))}, "
              f"밤 {pct(R['alt_time'].get('Night', 0), sum(R['alt_time'].values()))}. b1_train 은 낮 "
              f"{pct(R['deb_time'].get('Day', 0), R['n_deb'])}, 밤 {pct(R['deb_time'].get('Night', 0), R['n_deb'])})"
              if R["alt_time"] else "")
           + f". 칸 안에서는 03 과 같은 방식으로 그룹(차량+촬영일) → 클립(영상 1개) → 프레임 등간격 (물 채우기, seed {a.seed})",
           f"- 결과: 그룹 {st['groups']}개 (b1_train 낙하물 이미지의 그룹 {R['b1_groups']}개 중), 클립 {st['clips']:,}개 "
           f"({R['b1_clips']:,}개 중), 그룹당 최대 {R['max_per_group']}장, 클립당 최대 {R['max_per_clip']}장", "",
           "| 칸 | b1_train 낙하물 이미지 | 후보 | 고름 | 고른 비율 |", "|---|---:|---:|---:|---:|"]
    for c, w in sorted(R["cond_w"].items(), key=lambda kv: -kv[1]):
        md.append(f"| {cond_ko(c)} | {w:,} | {R['caps'].get(c, 0):,} | {R['quota'].get(c, 0):,} | "
                  f"{pct(R['quota'].get(c, 0), st['picked'])} |")
    md += ["", "| 시간대 | b1_train 낙하물 이미지 | 고름 | 남긴 박스 | 그중 목표 크기 | s 중앙값 |", "|---|---:|---:|---:|---:|---:|"]
    for t, d in R["by_time"]:
        md.append(f"| {ko(t)} | {pct(R['deb_time'].get(t, 0), R['n_deb'])} | {d['n']:,} ({pct(d['n'], st['picked'])}) | "
                  f"{d['kept']:,} | {pct(d['target'], d['kept'])} | {d['s_med']:.2f} |")

    md += ["", "## 3. 축소 전후 크기 분포 (√(w·h), px)", "",
           f"- 고른 {st['picked']:,}장의 낙하물 박스 {R['n_src_boxes']:,}개: 축소 전 중앙값 {R['med_wh_before']} → "
           f"축소 후(남긴 박스) {R['med_wh_after']} (가로×세로)",
           f"- **뺀 박스 {st['dropped']}개** (줄인 뒤 한 변 {a.min_side:g}px 미만: 줄여서 {R['drop_by_scale']}개 + 원래부터 "
           f"{R['drop_orig']}개). 목록은 `b3_boxes.csv` 의 kept=0", "",
           "| 구간 | b1_train 전체 | 고른 이미지, 축소 전 | 축소 후 (남긴 박스) |", "|---|---:|---:|---:|"]
    for k, lo, hi in SIZE4:
        md.append(f"| **{k}** ({lo}~{hi if hi != math.inf else ''}) | " + " | ".join(
            f"{R['c4'][col][k]:,} ({pct(R['c4'][col][k], R['n4'][col])})" for col in ("b1", "before", "after")) + " |")
    md.append("| 합계 | " + " | ".join(f"{R['n4'][col]:,}" for col in ("b1", "before", "after")) + " |")
    md.append(f"| 뺀 박스 (한 변 {a.min_side:g}px 미만) | - | - | {st['dropped']} |")
    md += ["", "세부 구간:", "", "| √(w·h) | b1_train 전체 | 고른 이미지, 축소 전 | 축소 후 (남긴 박스) |", "|---|---:|---:|---:|"]
    for i in range(len(EDGES) - 1):
        md.append(f"| {bin_label(i)} | " + " | ".join(
            f"{R['bins'][col][i]:,} ({pct(R['bins'][col][i], R['n4'][col])})" for col in ("b1", "before", "after")) + " |")

    md += ["", "## 4. 종류별", "",
           f"| 종류 | 축소 전 박스 | 남김 | 뺌 | 남긴 것 중 {t_lo:g}~{t_hi:g}px | 크기 중앙값 전 → 후 |", "|---|---:|---:|---:|---:|---:|"]
    for c, d in R["by_cls"]:
        md.append(f"| {ko(c)} | {d['n']:,} | {d['kept']:,} | {d['drop']} | {pct(d['target'], d['kept'])} | "
                  f"{d['med0']:.0f} → {d['med1']:.0f} |")

    md += ["", "## 5. 축소 비율·위치", "",
           f"- s 중앙값 {st['s_med']:.3f} (10~90%: {R['s_p10']:.3f}~{R['s_p90']:.3f}). 붙인 장면이 캔버스에서 차지하는 비율 평균 "
           f"{R['area_mean']:.1%} → **회색이 평균 {1 - R['area_mean']:.1%}**", "",
           "| s | 장수 |", "|---|---:|"]
    for label, n in R["s_hist"]:
        md.append(f"| {label} | {n:,} |")
    md += ["", "| 한 장의 남긴 박스 수 | 장수 |", "|---|---:|"]
    for label, n in R["kept_hist"]:
        md.append(f"| {label} | {n:,} |")

    md += ["", "## 6. 미리보기", "",
           f"- {', '.join(f'`preview/{p}`' for p in R['preview_files'])}: 시간대 비율대로 나눈 뒤 그룹·클립을 고르게 고른 "
           f"{len(R['preview'])}장",
           "- 장마다 왼쪽 = 캔버스 전체(1/2 크기, 노란 틀 = 오른쪽 확대 영역), 오른쪽 = 박스 주변을 2배(최근접) 확대. "
           "초록 = 남긴 박스, 빨강 = 뺀 박스", ""]

    md += ["## 7. 확인", ""]
    md += [f"- {'통과' if ok else '**실패**'}: {msg}" for ok, msg in R["checks"]]
    md += [f"- 직접 확인: `grep -vxFf {work / 'splits' / 'b1_train.txt'} {out / 'b3_used_sources.txt'}` 의 출력이 비어 있으면 "
           "원본이 모두 b1_train 안"]

    md += ["", "## 8. 학습 (B1 과 같은 설정)", "", "```yaml", R["yaml"].rstrip(), "```", "",
           "- tmux 세션 b3 에서 `bash data/b3_train_eval.sh`: 사전 점검(`11 --check`, 고정 신뢰도 0.21) → "
           "`06_train.py --data work/b3/data_b3.yaml --exp b3 --epochs 50 --batch 3 --imgsz 1280 --workers 8 --device 0 --seed 0 "
           "--name b3_yolo26s_img1280_e50` → `07_eval.py --name b3_val` (검증 분할 전체, 신뢰도 0.21) → `09_compare.py --a b1_val --b b3_val`",
           f"- 학습 이미지 {R['n_b1'] + st['picked']:,}장 (B1 의 {(R['n_b1'] + st['picked']) / R['n_b1']:.3f}배)"
           + (f" → B1 epoch 평균 {R['b1_epoch_min']:.1f}분 기준 epoch 당 약 {R['b3_epoch_min']:.1f}분, 50 epoch 약 "
              f"{R['b3_epoch_min'] * 50 / 60:.1f}시간" if R.get("b1_epoch_min") else ""),
           "- Ultralytics 증강(모자이크·HSV·좌우 뒤집기·scale 0.5 등)은 B1 과 같게 학습 중에 걸림. B3 그림 자체에는 축소·이동 말고 아무것도 안 함", "",
           "## 9. 파일", "",
           "| 파일 | 내용 |", "|---|---|",
           f"| `images/train/b3_<원본>.png` | B3 그림 {st['picked']:,}장 ({CW}×{CH} PNG) |",
           "| `labels/train/b3_<원본>.txt` | YOLO 라벨 (`0 cx cy w h`, 0~1) |",
           "| `b3_train.txt` | B3 그림 절대 경로 (학습 목록의 B3 부분) |",
           "| `b3_used_sources.txt` | 쓴 원본 이미지 이름 (b1_train 대조용) |",
           "| `data_b3.yaml` | 학습 설정: train = B1 목록 + B3, val = val_monitor |",
           "| `b3_images.csv` | 그림 1장 = 1줄: 원본, 그룹·클립, 조건, 비율, 붙인 크기·위치, 박스 수(원본·남김·뺌·크기별) |",
           "| `b3_boxes.csv` | 박스 1개 = 1줄: 종류, 원본·새 좌표와 크기, 남김 여부와 뺀 이유 |",
           "| `yolo_info.json` | 이 표의 값과 옵션·목록 해시·B1 캐시 sha1 (기계가 읽는 용, 06 이 experiment.json 에 sha1 기록) |",
           "| `preview/` | 미리보기 그림 |"]
    text = "\n".join(md) + "\n"
    (out / "b3_report.md").write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------
def clean_out(work: Path, out: Path):
    """--overwrite: 이 스크립트가 만든 폴더인지, 이 B3 로 학습한 run 이 없는지 보고 만든 파일만 지움"""
    info = load_json(out / "yolo_info.json")
    if info.get("made_by") != MADE_BY:
        sys.exit(f"[중단] {out} 는 이 스크립트가 만든 폴더가 아닙니다 (yolo_info.json 없음). 직접 확인하세요.")
    for ej in sorted((work / "runs").glob("*/experiment.json")):
        if load_json(ej).get("data_yaml") == str(out / "data_b3.yaml"):
            sys.exit(f"[중단] 이 B3 로 학습한 run 이 있습니다: {ej.parent}. 다시 만들면 그 학습과 데이터가 달라집니다.")
    n = 0
    for pat in ("images/train/b3_*.png", "labels/train/b3_*.txt", "labels/*.cache", "preview/b3_preview_*.png"):
        for p in out.glob(pat):
            p.unlink()
            n += 1
    for f in OUT_FILES:
        if (out / f).exists():
            (out / f).unlink()
            n += 1
    print(f"[덮어쓰기] {out} 에서 이 스크립트가 만든 파일 {n:,}개를 지움")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: <work>/b3)")
    ap.add_argument("--n", type=int, default=2000, help="만들 B3 그림 수")
    ap.add_argument("--scale", type=parse_pair, default=(0.25, 0.75), help="축소 비율 범위 (기본 0.25,0.75)")
    ap.add_argument("--target", type=parse_pair, default=(16.0, 32.0), help="줄인 뒤 목표 크기 √(w·h) px (기본 16,32)")
    ap.add_argument("--min-side", type=float, default=4.0, help="줄인 뒤 한 변이 이보다 작은 박스는 라벨에서 뺌 (기본 4)")
    ap.add_argument("--min-frac", type=Fraction, default=Fraction(2, 3), help="후보: 낙하물 중 목표 크기가 되는 비율 하한 (기본 2/3)")
    ap.add_argument("--canvas", type=MY.parse_wh, default=(1280, 720), help="캔버스 = 원본 크기 (기본 1280x720)")
    ap.add_argument("--fill", type=int, default=114, help="바탕 회색 값 (기본 114 = Ultralytics 여백 색)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=20, help="미리보기 그림 수")
    ap.add_argument("--overwrite", action="store_true", help="--out 에 이 스크립트가 만든 결과가 있으면 지우고 다시")
    ap.add_argument("--check", action="store_true", help="이미 만든 결과를 확인만 (아무것도 쓰지 않음)")
    a = ap.parse_args()

    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        sys.exit(f"[오류] venv 밖의 파이썬입니다 ({sys.executable}). unset PYTHONPATH; source .venv/bin/activate 후 실행하세요.")
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    out = Path(os.path.abspath(Path(a.out).expanduser())) if a.out else work / "b3"
    print(f"작업 폴더: {work} / 결과 폴더: {out}")

    if a.check:
        info = load_json(out / "yolo_info.json")
        if info.get("made_by") != MADE_BY:
            sys.exit(f"[실패] {out}/yolo_info.json 이 없습니다. 먼저 data/11_make_b3.py 로 만드세요.")
        print("[확인] (아무것도 쓰지 않음)")
        res = run_checks(work, out, info)
        bad = [m for ok, m in res if not ok]
        print(f"[확인] {len(res) - len(bad)}/{len(res)} 통과" + (" — 실패가 있습니다" if bad else ""))
        sys.exit(1 if bad else 0)

    if out.exists() and any(out.iterdir()):
        if not a.overwrite:
            sys.exit(f"[중단] {out} 가 이미 있습니다. 다시 만들려면 --overwrite (이 스크립트가 만든 파일만 지움)")
        clean_out(work, out)
    if a.n <= 0:
        sys.exit("[오류] --n 은 1 이상")
    CW, CH = a.canvas
    t_lo, t_hi = a.target
    t_start = time.time()

    # 1) 입력: b1_train, 이미지 정보, 낙하물 박스 (05 와 같은 규칙) ------------------------------------
    sp, meta_dir = work / "splits", work / "meta"
    b1_names = read_list(sp / "b1_train.txt")
    b1 = set(b1_names)
    meta = {}
    for r in iter_csv(meta_dir / "images.csv", IMG_COLS):
        if r[0] in b1:
            meta[r[0]] = dict(zip(IMG_COLS, r))
    lack = sorted(b1 - set(meta))
    if lack:
        sys.exit(f"[오류] images.csv 에 없는 b1_train 이미지 {len(lack)}장 (예: {lack[:2]})")
    not_train = [n for n in b1_names if meta[n]["split"] != "train"]
    if not_train:
        sys.exit(f"[중단] b1_train 에 split=train 이 아닌 이미지 {len(not_train)}장 (예: {not_train[:2]})")
    img_link = {n: work / "yolo" / "images" / "train" / n for n in b1_names}
    size_bad = [n for n in b1_names if MY.png_size(str(img_link[n])) != (CW, CH)]
    if size_bad:
        sys.exit(f"[중단] 크기가 {CW}x{CH} 가 아닌(또는 없는) b1_train 그림 {len(size_bad)}장 (예: {size_bad[:2]}). "
                 "work/yolo/images/train 링크를 확인하거나 --canvas 를 맞추세요.")
    raw = collections.defaultdict(list)
    for name, is_deb, cls, x1, y1, x2, y2 in iter_csv(meta_dir / "objects.csv",
                                                      ("image", "is_debris", "cls", "x1", "y1", "x2", "y2")):
        if is_deb == "1" and name in b1:
            raw[name].append((cls, x1, y1, x2, y2))
    boxes, lab_bad = {}, []
    for n in b1_names:
        m = meta[n]
        W, H = (MY.to_int(m["width"]), MY.to_int(m["height"]))
        if not (W and H):
            W, H = MY.png_size(str(img_link[n]))
        if (W, H) != (CW, CH):
            sys.exit(f"[중단] 라벨 크기 {W}x{H} 가 그림 크기와 다릅니다: {n}")
        lst, lines = [], []
        for cls, *b in raw.get(n, ()):
            try:
                x1, y1, x2, y2 = (float(v) for v in b)
            except ValueError:
                continue
            ln = MY.yolo_line(x1, y1, x2, y2, W, H)
            if ln is None or ln in lines:
                continue
            lines.append(ln)
            lst.append((cls, max(0.0, min(x1, W)), max(0.0, min(y1, H)), max(0.0, min(x2, W)), max(0.0, min(y2, H)), ln))
        boxes[n] = lst
        lab = work / "yolo" / "labels" / "train" / f"{Path(n).stem}.txt"
        try:
            if lab.read_text(encoding="utf-8").splitlines() != lines:
                lab_bad.append(n)
        except FileNotFoundError:
            lab_bad.append(n)
    if lab_bad:
        sys.exit(f"[중단] objects.csv 에서 다시 만든 박스가 B1 라벨 txt 와 다른 이미지 {len(lab_bad)}장 (예: {lab_bad[:2]}). "
                 "05_make_yolo.py 이후 메타데이터가 바뀌었는지 확인하세요.")
    deb = sorted(n for n in b1_names if boxes[n])
    cond_w = collections.Counter(meta[n]["cond"] for n in deb)
    print(f"b1_train {len(b1_names):,}장 (해시 {sha1_of_list(sorted(b1_names))}) 중 낙하물 이미지 {len(deb):,}장, "
          f"박스 {sum(len(boxes[n]) for n in deb):,}개 — B1 라벨 txt 와 모두 같음 ({time.time() - t_start:.0f}초)")

    # 2) 계획: 채택안 + 근거 표용 다른 안 --------------------------------------------------------------
    wcache = {}
    plan = make_plan(a, deb, meta, boxes, cond_w, tuple(a.scale), a.min_frac, wcache)
    if plan["quota"] is None:
        sys.exit(f"[중단] 후보가 {len(plan['elig']):,}장이라 {a.n:,}장을 못 채웁니다. --min-frac 이나 --scale 을 바꾸세요.")
    stats = plan_stats(plan, meta, t_lo, t_hi)
    sim_fracs = [(f, stats if f == a.min_frac else plan_stats(make_plan(a, deb, meta, boxes, cond_w, tuple(a.scale), f, wcache),
                                                                meta, t_lo, t_hi))
                 for f in sorted(set(ALT_FRACS) | {a.min_frac})]
    sim_ranges = [(r, stats if r == tuple(a.scale) else plan_stats(make_plan(a, deb, meta, boxes, cond_w, r, a.min_frac, wcache),
                                                                    meta, t_lo, t_hi))
                  for r in sorted(set(ALT_RANGES) | {tuple(a.scale)})]
    alt_time = collections.Counter()
    if len(plan["elig"]) >= a.n:  # 참고: 칸 없이 그룹 -> 클립만으로 뽑았을 때의 시간대 구성
        alt = B1S.spread_pick([meta[n] for n in plan["elig"]], a.n, random.Random(a.seed))
        alt_time = collections.Counter(r["time"] for r in alt)
    print(f"후보 {stats['elig']:,}장 → {stats['picked']:,}장 (그룹 {stats['groups']}, 클립 {stats['clips']:,}), "
          f"남길 박스 {stats['kept']:,}개 중 {t_lo:g}~{t_hi:g}px {pct(stats['target'], stats['kept'])}, 뺄 박스 {stats['dropped']}개")

    # 3) 그림·라벨 -------------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    rows_img, rows_box, n_dup = write_images(a, plan, meta, work, out)
    if n_dup:
        print(f"[알림] 옮긴 뒤 같은 줄이 된 박스 {n_dup}개를 합침")
    names = sorted(r["b3_image"] for r in rows_img)
    write_csv(out / "b3_images.csv", rows_img, list(rows_img[0]))
    write_csv(out / "b3_boxes.csv", rows_box, list(rows_box[0]))
    h_b3 = sha1_of_list(names)
    (out / "b3_train.txt").write_text("".join(f"{out / 'images' / 'train' / nm}\n" for nm in names), encoding="utf-8")
    (out / "b3_used_sources.txt").write_text("".join(f"{s}\n" for s in plan["picked"]), encoding="utf-8")
    created = now()
    yaml_text = "\n".join([
        f"# 11_make_b3.py 가 만듦 ({created}). B3 = B1 원본(b1_train {len(b1_names):,}장, B1 목록 파일 그대로) + "
        f"이미지 전체 축소 {len(names):,}장",
        "# 학습 중 검증은 B1 과 같은 val_monitor (06_train.py 가 split=val 로 고정). 테스트는 넣지 않음",
        f"path: {json.dumps(str(out), ensure_ascii=False)}",
        "train:",
        f"  - {json.dumps(str(work / 'yolo' / 'b1_train.txt'), ensure_ascii=False)}",
        "  - b3_train.txt",
        f"val: {json.dumps(str(work / 'yolo' / 'val_monitor.txt'), ensure_ascii=False)}",
        "names:",
        "  0: debris",
        "",
    ])
    (out / "data_b3.yaml").write_text(yaml_text, encoding="utf-8")

    # 4) 표에 쓸 값 ---------------------------------------------------------------------------------
    per = plan["per"]
    all_b1 = [math.sqrt((b[3] - b[1]) * (b[4] - b[2])) for n in deb for b in boxes[n]]
    before = [b for p in per.values() for b in p["boxes"]]
    kept = [b for b in before if b["keep"]]
    cols = {"b1": all_b1, "before": [b["d0"] for b in before], "after": [b["d"] for b in kept]}
    c4 = {k: collections.Counter(size4(d) for d in v) for k, v in cols.items()}
    bins = {k: collections.Counter(size_bin(d) for d in v) for k, v in cols.items()}
    by_cls = []
    for c in CLS + sorted({b["cls"] for b in before} - set(CLS)):
        bs = [b for b in before if b["cls"] == c]
        if bs:
            kk = [b for b in bs if b["keep"]]
            by_cls.append((c, {"n": len(bs), "kept": len(kk), "drop": len(bs) - len(kk),
                               "target": sum(t_lo <= b["d"] < t_hi for b in kk),
                               "med0": statistics.median(b["d0"] for b in bs),
                               "med1": statistics.median(b["d"] for b in kk) if kk else 0.0}))
    by_time = []
    for t in TIMES + sorted({meta[n]["time"] for n in per} - set(TIMES)):
        ns = [n for n in per if meta[n]["time"] == t]
        if ns:
            kk = [b for n in ns for b in per[n]["boxes"] if b["keep"]]
            by_time.append((t, {"n": len(ns), "kept": len(kk), "target": sum(t_lo <= b["d"] < t_hi for b in kk),
                                "s_med": statistics.median(per[n]["s"] for n in ns)}))
    svals = sorted(p["s"] for p in per.values())
    edges = [a.scale[0]] + [e for e in (0.3, 0.35, 0.4, 0.5, 0.6) if a.scale[0] < e < a.scale[1]] + [a.scale[1]]
    s_hist = [(f"{lo:g}~{hi:g}", sum(lo <= s < hi or (hi == a.scale[1] and s == hi) for s in svals))
              for lo, hi in zip(edges, edges[1:])]
    kc = collections.Counter(int(r["n_kept"]) for r in rows_img)
    kept_hist = [(lab, sum(v for k, v in kc.items() if lo <= k <= hi))
                 for lab, lo, hi in (("1개", 1, 1), ("2개", 2, 2), ("3개", 3, 3), ("4~6개", 4, 6), ("7개 이상", 7, 10 ** 9))]
    gcount = collections.Counter(B1S.group_of(meta[n]) for n in per)
    ccount = collections.Counter(B1S.clip_of(meta[n]) for n in per)
    b1_run = load_json(work / "runs" / "b1_yolo26s_img1280_e50" / "experiment.json")
    ep = [e["train_s"] + e["val_s"] for e in b1_run.get("epoch_times", []) if "train_s" in e]
    b1_epoch_min = statistics.mean(ep) / 60 if ep else None
    n_vm = len(read_list(work / "yolo" / "val_monitor.txt"))

    def med_wh(bs, kw, kh):
        return f"{statistics.median(kw(b) for b in bs):.0f}×{statistics.median(kh(b) for b in bs):.0f}" if bs else "-"

    R = {
        "created": created, "stats": stats, "n_b1": len(b1_names), "n_vm": n_vm, "n_deb": len(deb),
        "n_src_boxes": len(before), "drop_by_scale": sum(1 for b in before if not b["keep"] and not b["orig_small"]),
        "drop_orig": sum(1 for b in before if not b["keep"] and b["orig_small"]),
        "b1_all_n": len(all_b1), "b1_all_med": statistics.median(all_b1),
        "b1_all_target_pct": pct(sum(t_lo <= d < t_hi for d in all_b1), len(all_b1)),
        "sim_fracs": sim_fracs, "sim_ranges": sim_ranges, "alt_time": dict(alt_time),
        "deb_time": dict(collections.Counter(meta[n]["time"] for n in deb)),
        "b1_groups": len({B1S.group_of(meta[n]) for n in deb}), "b1_clips": len({B1S.clip_of(meta[n]) for n in deb}),
        "max_per_group": max(gcount.values()), "max_per_clip": max(ccount.values()),
        "cond_w": dict(cond_w), "caps": plan["caps"], "quota": plan["quota"], "by_time": by_time, "by_cls": by_cls,
        "c4": c4, "n4": {k: len(v) for k, v in cols.items()}, "bins": bins,
        "med_wh_before": med_wh(before, lambda b: b["src"][2] - b["src"][0], lambda b: b["src"][3] - b["src"][1]),
        "med_wh_after": med_wh(kept, lambda b: b["w"], lambda b: b["h"]),
        "s_p10": svals[int(0.1 * (len(svals) - 1))], "s_p90": svals[int(0.9 * (len(svals) - 1))],
        "area_mean": statistics.mean(p["sx"] * p["sy"] for p in per.values()), "s_hist": s_hist, "kept_hist": kept_hist,
        "yaml": yaml_text, "b1_epoch_min": b1_epoch_min,
        "b3_epoch_min": b1_epoch_min * (len(b1_names) + len(names)) / len(b1_names) if b1_epoch_min else None,
    }

    # 5) 미리보기 ----------------------------------------------------------------------------------------
    pv = pick_preview(plan, meta, a.preview, a.seed)
    (out / "preview").mkdir(exist_ok=True)
    items = []
    for i, n in enumerate(pv, 1):
        p = per[n]
        items.append({"no": i, "path": out / "images" / "train" / b3_name(n), "boxes": p["boxes"], "s": p["s"], "nw": p["nw"],
                      "nh": p["nh"], "x0": p["x0"], "y0": p["y0"], "time": meta[n]["time"], "weather": meta[n]["weather"],
                      "road": meta[n]["road"], "group": B1S.group_of(meta[n]), "name": b3_name(n),
                      "n_target": sum(t_lo <= b["d"] < t_hi for b in p["boxes"] if b["keep"])})
    pfiles = []
    for j in range(0, len(items), 10):
        chunk = items[j:j + 10]
        fn = f"b3_preview_{chunk[0]['no']:02d}-{chunk[-1]['no']:02d}.png"
        draw_preview(a, chunk, out / "preview" / fn,
                     f"B3 preview {chunk[0]['no']}-{chunk[-1]['no']} of {len(items)} (from {len(names):,}): whole image "
                     f"shrunk onto {CW}x{CH} gray {a.fill}\nleft: full canvas at 1/2, yellow = zoom area  |  right: zoom x2 "
                     f"(nearest)  |  green = kept box, red = dropped (side < {a.min_side:g}px)")
        pfiles.append(fn)
    R["preview"], R["preview_files"] = pv, pfiles

    # 6) 기록 + 확인 ------------------------------------------------------------------------------------
    sub = load_json(sp / "b1_subset.json")
    info = {
        "made_by": MADE_BY, "created": created, "work": str(work), "out": str(out),
        "params": {"n": a.n, "scale": list(a.scale), "target": list(a.target), "min_side": a.min_side,
                   "min_frac": str(a.min_frac), "canvas": [CW, CH], "fill": a.fill, "seed": a.seed, "interp": "cv2.INTER_AREA",
                   "selection": "칸(날씨×시간대) 비율 = b1_train 낙하물 이미지 -> 칸 안 그룹 -> 클립 -> 프레임 (03 spread_pick)"},
        "counts": {"images": len(names), "src_boxes": len(before), "kept": len(kept), "dropped": stats["dropped"],
                   "dropped_by_scale": R["drop_by_scale"], "dropped_orig_small": R["drop_orig"], "target": stats["target"],
                   "dup_merged": n_dup, "eligible": stats["elig"], "groups": stats["groups"], "clips": stats["clips"]},
        "lists": {"b3_train": {"file": str(out / "b3_train.txt"), "images": len(names), "sha1": h_b3},
                  "b1_train": {"file": str(work / "yolo" / "b1_train.txt"), "images": len(b1_names),
                               "sha1": sha1_of_list(sorted(b1_names))},
                  "train_combined": {"images": len(b1_names) + len(names),
                                     "sha1": sha1_of_list(sorted(list(b1_names) + names))},
                  "val_monitor": {"file": str(work / "yolo" / "val_monitor.txt"), "images": n_vm,
                                  "sha1": (sub.get("val_monitor") or {}).get("sha1")}},
        "test_sha1_fixed": load_json(sp / "split_info.json").get("test_sha1"),
        "protected": {rel: {"sha1": file_sha1(work / "yolo" / rel)} for rel in PROTECT},
        "by_cond": {c: {"b1_train": cond_w[c], "eligible": plan["caps"].get(c, 0), "picked": plan["quota"].get(c, 0)}
                    for c in sorted(cond_w)},
        "size_counts": {k: {s: c4[k][s] for s, _, _ in SIZE4} for k in c4},
        "sim": [{"s_range": list(s["s_range"]), "min_frac": str(s["min_frac"]),
                 **{k: v for k, v in s.items() if k not in ("s_range", "min_frac")}} for _, s in sim_fracs + sim_ranges],
        "preview": [b3_name(n) for n in pv],
        "versions": {"python": sys.version.split()[0], **{m: __import__(m).__version__ for m in ("cv2", "numpy", "PIL")}},
    }
    (out / "yolo_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("[확인]")
    pv_idx = [i for i, r in enumerate(rows_img) if r["source"] in set(pv)]
    R["checks"] = run_checks(work, out, info, extra_idx=pv_idx)
    info["checks"] = [{"ok": ok, "msg": m} for ok, m in R["checks"]]
    (out / "yolo_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_report(a, out, work, R)
    bad = [m for ok, m in R["checks"] if not ok]

    print(f"\n[저장] {out}/ ({time.time() - t_start:.0f}초)")
    print(f"  B3 {len(names):,}장 (목록 해시 {h_b3}), 원본 그룹 {stats['groups']}·클립 {stats['clips']:,}, "
          f"박스 {len(before):,} → 남김 {len(kept):,} + 뺌 {stats['dropped']} (줄여서 {R['drop_by_scale']}, 원래부터 {R['drop_orig']})")
    print("  크기(남긴 박스): " + ", ".join(f"{k} {pct(c4['after'][k], len(kept))}" for k, _, _ in SIZE4)
          + f" / 축소 전: " + ", ".join(f"{k} {pct(c4['before'][k], len(before))}" for k, _, _ in SIZE4))
    print(f"  보고서 {out / 'b3_report.md'}, 미리보기 {', '.join(str(out / 'preview' / f) for f in pfiles)}")
    print(f"  학습: data_b3.yaml (train {len(b1_names) + len(names):,}장 = b1_train {len(b1_names):,} + B3 {len(names):,}, "
          f"val val_monitor {n_vm:,})")
    if bad:
        sys.exit(f"[실패] 확인 {len(bad)}개가 걸렸습니다: {bad}")
    print(f"[확인] {len(R['checks'])}개 모두 통과")


if __name__ == "__main__":
    main()
