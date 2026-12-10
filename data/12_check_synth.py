#!/usr/bin/env python3
"""12. 합성 데이터 확인 + 학습 재료 - 김수민 합성 묶음(v0 파일럿, v1 제안, v1 요소별 …)을 검사하고, 통과하면 B1 목록 + 합성으로 학습할 yaml 을 만듦
--tag (기본 v0) 가 결과 파일 이름을 정함. 아래 설명의 v0 자리에 tag 가 들어감 (--tag v1 이면 v1_train.txt, data_synth_v1.yaml, v1_check.json …)

★ 하나라도 실패하면 학습 재료(yaml·목록·링크·라벨)를 만들지 않고 종료 코드 1 (보고서·미리보기는 남김)
  ★1 그림·라벨 짝(이름이 1:1), 장수(--n), 모든 그림이 열림, Ultralytics 가 읽는 라벨 형식(5열 숫자, -0.01~1.01, w·h > 0)
     (형식이 틀린 줄이 있으면 Ultralytics 가 그 장을 통째로 버려 실제 학습 장수가 줄어듦)
  ★2 배경 원본: 이름(<prefix><배경>)과 메타데이터(image_manifest.background_key)로 찾고 둘이 같아야 함.
     images.csv 에 있고 work/splits/b1_train.txt 안, split=train, val.txt·test.txt 와 0장.
     실제 그림이 그 배경과 같은 장면인지 (붙인 박스 밖, 160×90 흑백 정규화 상관 ≥ --ncc-min).
     메타데이터의 객체 원본(allocation_plan.source_image)도 같은 기준 (b1_train 안, split=train, val·test 0)
  ★3 원래 낙하물 박스: B1 라벨(work/yolo/labels/train/<배경>.txt) 박스가 합성 라벨에 모두 있음 (네 좌표 차 ≤ --tol-px, 클래스는 안 봄)
확인 필요 (있으면 종료 코드 2, 학습 재료를 만들지 않음. 사람이 보고 --accept-warnings 로 다시):
  설명 안 되는 라벨 줄(원래 박스도 메타데이터의 붙인 객체도 아님), 메타데이터에는 있는데 라벨에 없는 붙인 객체,
  붙인 흔적이 없는 박스(박스 안 픽셀이 배경과 거의 같음), 메타데이터의 장당 개수와 라벨이 다름
참고: 클래스 0 이 아닌 줄(우리 사본 라벨에서 0 으로), 해상도, 붙인 객체 크기(XS < 16² ≤ S < 32² ≤ M < 96² ≤ L, 원본 해상도 면적 =
  10 실패 분석과 같은 기준)와 B안 비율, 한 장에 붙인 개수, 종류, 배경 시간대, for_sumin 배경 안인지, 붙인 객체와 원래 박스의 겹침
미리보기 --preview 장 (<out>/preview/<tag>_preview_NN.png)
학습 재료 (통과할 때만): <out>/yolo/images/train/<이름> (풀어 놓은 그림의 심볼릭 링크), <out>/yolo/labels/train/<이름>.txt (클래스 0),
  <out>/v0_train.txt, <out>/data_synth_v0.yaml (train = [work/yolo/b1_train.txt 그대로, v0_train.txt], val = work/yolo/val_monitor.txt)
  Ultralytics 캐시: 합친 목록을 정렬하면 <out> 쪽이 먼저라 학습 캐시는 <out>/yolo/labels/train.cache 에 새로 생기고,
  val_monitor 캐시는 해시가 같아 읽기만 함 (11 과 같은 방식으로 확인)

사용 (venv. -I 로 실행해 받은 파일 쪽 코드가 섞이지 않게):
  unset PYTHONPATH; .venv/bin/python -I data/12_check_synth.py          확인 + 학습 재료 (몇 분)
  .venv/bin/python -I data/12_check_synth.py --tag v1 --src work/synth_v1/extracted/<폴더> --prefix SYN_V1_   v1 (결과 work/synth_v1)
  .venv/bin/python -I data/12_check_synth.py --check [--tag v1 --out …] 만든 재료가 그대로인지 확인만 (아무것도 안 씀)
옵션 (기본값): --tag v0 --src work/synth_<tag>/extracted/synthesis_<tag>_train_2000 --out work/synth_<tag> --n 2000 --prefix SYN_<TAG>_
             --per-image 1-3 (보고서에서 '요청 밖'으로 표시할 장당 개수 범위)
             --tol-px 1 --ncc-min 0.9 --preview 20 --seed 0 --jobs 8 --overwrite --accept-warnings
raw/·work/ 의 기존 파일은 읽기만 함 (--out 아래에만 씀). --out 에 학습 재료가 이미 있으면 중단 (--overwrite: 이 스크립트가 만든 것만 지우고 다시)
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
import shutil
import statistics
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import KO, TIMES, default_work, iter_csv, read_list, sha1_of_list, write_csv  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B1S = _load("b1_subset", "03_b1_subset.py")  # spread_pick·group_of·clip_of (03 과 같은 고르게 뽑기)
MY = _load("make_yolo", "05_make_yolo.py")  # png_size

MADE_BY = "12_check_synth.py"
SIZE4 = [("XS", 0.0, 16.0 ** 2), ("S", 16.0 ** 2, 32.0 ** 2), ("M", 32.0 ** 2, 96.0 ** 2), ("L", 96.0 ** 2, math.inf)]
SIZE4_KO = {"XS": "XS (16² 미만)", "S": "S (16²~32²)", "M": "M 중형 (32²~96²)", "L": "L 대형 (96² 이상)"}
EDGES = [0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, math.inf]  # √(w·h) 세부 구간 (11 과 같음)
LONG_EDGES = [0, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, math.inf]  # 긴 변 구간 (합성 쪽 목표: 긴 변 16~32px)
PLAN_B_DEFAULT = {"size4": {"XS": 0.146, "S": 0.575, "M": 0.232, "L": 0.047}}
CLS_ORDER = ["box", "cone", "sign", "garbage", "stone"]
PROTECT = ("labels/train.cache", "labels/val.cache")  # work/yolo 아래 B1 라벨 캐시. 합성 학습이 다시 쓰면 안 됨
SCAN_ARGS = str((False, 1, None, False))  # Ultralytics 8.4 탐지 라벨 캐시 해시의 끝 항목 (11 과 같음)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
IMG_COLS = ("image", "split", "weather", "time", "road", "group_id", "day_id", "video_id", "vehicle", "date", "clock", "cam",
            "frame", "width", "height", "img_path")
def out_files(tag: str) -> tuple:
    """학습 재료 파일 이름 (목록, yaml)"""
    return f"{tag}_train.txt", f"data_synth_{tag}.yaml"


SAME_TOL = 2          # 픽셀값 차가 이 값 이하면 '같은 픽셀'
PASTE_MIN_CHANGED = 0.05  # 붙인 박스 안에서 배경과 달라진 픽셀 비율이 이보다 작으면 '붙인 흔적 없음'


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def ko(v: str) -> str:
    return KO.get(v, v)


def pct(a, b, nd=1) -> str:
    return f"{100 * a / b:.{nd}f}%" if b else "-"


def file_sha1(path: Path) -> str | None:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def size4(area: float) -> str:
    return next(k for k, _lo, hi in SIZE4 if area < hi)


def bin_of(v: float, edges) -> int:
    for i in range(len(edges) - 1):
        if v < edges[i + 1]:
            return i
    return len(edges) - 2


def bin_label(i: int, edges) -> str:
    lo, hi = edges[i], edges[i + 1]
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


# --------------------------------------------------------------------------
# 라벨
# --------------------------------------------------------------------------
def parse_label(text: str):
    """YOLO 라벨 글 -> (줄 [(원래 줄, 클래스, cx, cy, w, h)], 형식 오류 [(줄 번호, 이유, 줄)], 중복 줄 수)
    Ultralytics 8.4 verify_image_label 과 같은 기준(5열, 숫자, 좌표 ≤ 1.01, 모든 값 ≥ -0.01)에 w·h > 0, 클래스가 정수인지를 더 봄"""
    rows, bad, seen, dup = [], [], set(), 0
    for k, ln in enumerate(text.splitlines(), 1):
        s = ln.strip()
        if not s:
            continue
        t = s.split()
        if len(t) != 5:
            bad.append((k, f"{len(t)}열", s))
            continue
        try:
            v = [float(x) for x in t]
        except ValueError:
            bad.append((k, "숫자가 아님", s))
            continue
        c, cx, cy, w, h = v
        if not all(math.isfinite(x) for x in v):
            bad.append((k, "nan/inf", s))
        elif c < 0 or not float(c).is_integer():
            bad.append((k, "클래스가 0 이상 정수가 아님", s))
        elif max(cx, cy, w, h) > 1.01 or min(cx, cy, w, h) < -0.01:
            bad.append((k, "좌표가 -0.01~1.01 밖", s))
        elif w <= 0 or h <= 0:
            bad.append((k, "w·h ≤ 0", s))
        else:
            key = tuple(round(x, 6) for x in v)
            if key in seen:
                dup += 1
            seen.add(key)
            rows.append((s, int(c), cx, cy, w, h))
    return rows, bad, dup


def fix_cls(line: str, cls: int) -> str:
    """클래스가 0 이 아니면 첫 칸만 0 으로 (나머지 글자는 그대로)"""
    if cls == 0:
        return line
    t = line.split()
    return " ".join(["0"] + t[1:])


def to_px(cx, cy, w, h, W, H):
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def clip_box(b, W, H):
    return (min(max(b[0], 0.0), W), min(max(b[1], 0.0), H), min(max(b[2], 0.0), W), min(max(b[3], 0.0), H))


def max_diff(a, b) -> float:
    return max(abs(p - q) for p, q in zip(a, b))


def greedy_match(targets, pool, tol, used=None):
    """targets 의 박스마다 pool 에서 아직 안 쓴 것 중 네 좌표 차의 최댓값이 가장 작은(≤ tol) 박스 번호 (-1 = 없음)"""
    used = used if used is not None else [False] * len(pool)
    out = []
    for t in targets:
        best, bd = -1, None
        for i, p in enumerate(pool):
            if used[i]:
                continue
            d = max_diff(t, p)
            if d <= tol and (bd is None or d < bd):
                best, bd = i, d
        if best >= 0:
            used[best] = True
        out.append((best, bd))
    return out, used


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


# --------------------------------------------------------------------------
# 픽셀 확인 (스레드, cv2 는 GIL 을 놓음)
# --------------------------------------------------------------------------
def pixel_task(task):
    import cv2
    import numpy as np
    v0_path, bg_path, pasted, W0, H0 = task
    r = {"read_v0": False, "read_bg": False}
    a = cv2.imread(v0_path, cv2.IMREAD_COLOR)
    b = cv2.imread(bg_path, cv2.IMREAD_COLOR)
    r["read_v0"], r["read_bg"] = a is not None, b is not None
    if a is None or b is None:
        return r
    H, W = a.shape[:2]
    r["v0_wh"] = (W, H)
    r["bg_wh"] = (b.shape[1], b.shape[0])
    if (b.shape[1], b.shape[0]) != (W, H):
        b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
    sx, sy = W / W0, H / H0
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(2)
    out_mask = np.ones((H, W), bool)
    changed_in = []
    for x1, y1, x2, y2 in pasted:
        X1, Y1 = max(0, int(math.floor(x1 * sx))), max(0, int(math.floor(y1 * sy)))
        X2, Y2 = min(W, int(math.ceil(x2 * sx))), min(H, int(math.ceil(y2 * sy)))
        reg = diff[Y1:Y2, X1:X2]
        changed_in.append(float((reg > SAME_TOL).mean()) if reg.size else 0.0)
        e = 6  # 알파가 기준(128) 미만인 가장자리도 바뀌므로 박스보다 조금 넓게 뺌
        out_mask[max(0, Y1 - e):min(H, Y2 + e), max(0, X1 - e):min(W, X2 + e)] = False
    r["changed_in"] = changed_in
    r["same_out"] = float((diff[out_mask] <= SAME_TOL).mean()) if out_mask.any() else float("nan")
    r["n_changed_out"] = int((diff[out_mask] > SAME_TOL).sum())
    gw, gh = 160, 90
    ga = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float64)
    gb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float64)
    m = np.ones((gh, gw), bool)
    fx, fy = gw / W0, gh / H0
    for x1, y1, x2, y2 in pasted:
        m[max(0, int(y1 * fy) - 1):min(gh, int(math.ceil(y2 * fy)) + 1),
          max(0, int(x1 * fx) - 1):min(gw, int(math.ceil(x2 * fx)) + 1)] = False
    x, y = ga[m] - ga[m].mean(), gb[m] - gb[m].mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    r["ncc"] = float((x * y).sum() / den) if den > 0 else (1.0 if np.array_equal(ga[m], gb[m]) else 0.0)
    return r


# --------------------------------------------------------------------------
# 미리보기
# --------------------------------------------------------------------------
def pick_preview(items: list, k: int, seed: int) -> list:
    """크기 구간마다 1장씩 먼저(드문 구간부터) -> 나머지는 시간대 비율대로, 시간대 안에서 그룹 -> 클립 -> 프레임 고르게"""
    rng = random.Random(f"{seed}:preview")
    k = min(k, len(items))
    chosen, used = [], set()
    rows_all = [{**it["meta"], "image": it["name"], "_it": it} for it in items]
    for s in ("L", "M", "XS", "S"):
        if len(chosen) >= k:
            break
        cand = [r for r in rows_all if s in r["_it"]["sizes"] and r["image"] not in used]
        if cand:
            got = B1S.spread_pick(cand, 1, rng)
            for r in got:
                chosen.append(r["_it"])
                used.add(r["image"])
    rest = [r for r in rows_all if r["image"] not in used]
    by_t = collections.defaultdict(list)
    for r in rest:
        by_t[r["_it"]["time"]].append(r)
    q = largest_remainder({t: len(v) for t, v in by_t.items()}, k - len(chosen))
    for t in sorted(q, key=lambda t: TIMES.index(t) if t in TIMES else 99):
        for r in B1S.spread_pick(by_t[t], q[t], rng):
            chosen.append(r["_it"])
    return sorted(chosen, key=lambda it: (TIMES.index(it["time"]) if it["time"] in TIMES else 99, it["name"]))


def draw_preview(it: dict, no: int, path: Path):
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    v0 = Image.open(it["v0_path"]).convert("RGB")
    bg = Image.open(it["bg_path"]).convert("RGB")
    W, H = v0.size
    if bg.size != (W, H):
        bg = bg.resize((W, H), Image.Resampling.BILINEAR)
    sx, sy = W / it["W0"], H / it["H0"]
    half = v0.resize((W // 2, H // 2), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(half)
    for x1, y1, x2, y2 in it["orig_px"]:
        d.rectangle([x1 * sx / 2 - 1, y1 * sy / 2 - 1, x2 * sx / 2 + 1, y2 * sy / 2 + 1], outline=(40, 120, 255), width=1)
    for j, p in enumerate(it["pasted"], 1):
        x1, y1, x2, y2 = p["px"]
        d.rectangle([x1 * sx / 2 - 2, y1 * sy / 2 - 2, x2 * sx / 2 + 2, y2 * sy / 2 + 2], outline=(255, 40, 40), width=2)
        d.text((x2 * sx / 2 + 4, y1 * sy / 2 - 4), str(j), fill=(255, 40, 40), font=font(14))
    tile, gap, pad = 150, 4, 12
    pairs = it["pasted"][:3]
    width = max(W // 2, len(pairs) * (2 * tile + gap) + (len(pairs) - 1) * pad) + 2 * pad
    height = 52 + H // 2 + 12 + 20 + tile + 40
    sheet = Image.new("RGB", (width, height), (250, 250, 250))
    ds = ImageDraw.Draw(sheet)
    ds.text((pad, 6), f"#{no:02d}  {it['name']}", fill=(0, 0, 0), font=font(15))
    ds.text((pad, 26), f"bg {it['time']} / {it['weather']} / {it['road']}  group {it['group']}  "
                       f"original {len(it['orig_px'])} (blue)  pasted {len(it['pasted'])} (red)  ncc {it['ncc']:.3f}",
            fill=(60, 60, 60), font=font(13))
    sheet.paste(half, (pad, 52))
    y0 = 52 + H // 2 + 12
    ds.text((pad, y0), "pasted objects: left = background (before), right = synthetic (after), zoom (nearest)", fill=(60, 60, 60),
            font=font(13))
    y0 += 20
    for j, p in enumerate(pairs):
        x1, y1, x2, y2 = (p["px"][0] * sx, p["px"][1] * sy, p["px"][2] * sx, p["px"][3] * sy)
        side = max(48.0, 3.0 * max(x2 - x1, y2 - y1))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        zx = int(min(max(cx - side / 2, 0), max(W - side, 0)))
        zy = int(min(max(cy - side / 2, 0), max(H - side, 0)))
        zs = int(round(side))
        f = tile / zs
        ox = pad + j * (2 * tile + gap + pad)
        for k, im in enumerate((bg, v0)):
            crop = im.crop((zx, zy, zx + zs, zy + zs)).resize((tile, tile), Image.Resampling.NEAREST)
            if k == 1:
                dc = ImageDraw.Draw(crop)
                dc.rectangle([(x1 - zx) * f - 1, (y1 - zy) * f - 1, (x2 - zx) * f + 1, (y2 - zy) * f + 1],
                             outline=(255, 40, 40), width=1)
            sheet.paste(crop, (ox + k * (tile + gap), y0))
        ds.text((ox, y0 + tile + 4), f"{j + 1}: {p['cls']}  {p['w']:.0f}x{p['h']:.0f}px  {p['size4']}  long {p['long']:.0f}px",
                fill=(0, 0, 0), font=font(13))
        ds.text((ox, y0 + tile + 21), f"zoom x{f:.1f}  changed {100 * p['changed']:.0f}%", fill=(90, 90, 90), font=font(12))
    sheet.save(path)


# --------------------------------------------------------------------------
# Ultralytics 캐시·목록 확인 (11 run_checks 6·7절과 같은 방식). 아무것도 쓰지 않음
# --------------------------------------------------------------------------
def cache_checks(work: Path, out: Path, v0_lines: list, protected: dict | None):
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import IMG_FORMATS, get_hash, img2label_paths, load_dataset_cache_file
    res = []

    def ul_files(lines):  # Ultralytics get_img_files 와 같은 정렬·거름
        return sorted(x.replace("/", os.sep) for x in lines if x.rpartition(".")[-1].lower() in IMG_FORMATS)

    b1_lines = read_list(work / "yolo" / "b1_train.txt")
    vm_lines = read_list(work / "yolo" / "val_monitor.txt")
    tr_im = ul_files(b1_lines + v0_lines)
    tr_cache = Path(img2label_paths(tr_im[:1])[0]).parent.with_suffix(".cache")
    res.append((out in tr_cache.parents, f"합성 학습 라벨 캐시 = {tr_cache} (B1 캐시 아님)"))
    lab = img2label_paths([x for x in tr_im if x.startswith(str(out) + os.sep)])
    want = [str(out / "yolo" / "labels" / "train" / (Path(x).stem + ".txt")) for x in tr_im if x.startswith(str(out) + os.sep)]
    res.append((lab == want and len(lab) == len(v0_lines),
                f"Ultralytics 가 합성 그림 {len(lab):,}장의 라벨을 {out / 'yolo' / 'labels' / 'train'} 에서 읽음"))
    va_im = ul_files(vm_lines)
    va_lb = img2label_paths(va_im)
    va_cache = Path(va_lb[0]).parent.with_suffix(".cache")
    try:
        c = load_dataset_cache_file(va_cache)
        same = c.get("version") == DATASET_CACHE_VERSION and c.get("hash") == get_hash(va_lb + va_im + [SCAN_ARGS])
    except Exception:  # noqa: BLE001 - 없거나 못 읽으면 Ultralytics 가 새로 씀
        same = False
    res.append((same, f"val_monitor 캐시 {va_cache} 와 해시가 같음 -> Ultralytics 가 읽기만 함" if same else
                f"val_monitor 캐시 {va_cache} 와 해시가 다르거나 없음 -> 학습하면 Ultralytics 가 이 파일을 다시 씀"))
    cur = {rel: file_sha1(work / "yolo" / rel) for rel in PROTECT}
    if protected:
        for rel in PROTECT:
            res.append((cur[rel] == (protected.get(rel) or {}).get("sha1"),
                        f"B1 캐시 work/yolo/{rel} 가 재료를 만들 때와 같음 (sha1 {str(cur[rel])[:12]})"))
    return res, {rel: {"sha1": v} for rel, v in cur.items()}


def yaml_text_of(work: Path, out: Path, n_b1: int, n_v0: int, created: str, tag: str = "v0") -> str:
    return "\n".join([
        f"# 12_check_synth.py 가 만듦 ({created}). B1 원본(b1_train {n_b1:,}장, B1 목록 파일 그대로) + 합성 {tag} {n_v0:,}장",
        "# 학습 중 검증은 B1·B3 와 같은 val_monitor (06_train.py 가 split=val 로 고정). 테스트는 넣지 않음",
        f"path: {json.dumps(str(out), ensure_ascii=False)}",
        "train:",
        f"  - {json.dumps(str(work / 'yolo' / 'b1_train.txt'), ensure_ascii=False)}",
        f"  - {tag}_train.txt",
        f"val: {json.dumps(str(work / 'yolo' / 'val_monitor.txt'), ensure_ascii=False)}",
        "names:",
        "  0: debris",
        "",
    ])


def labels_digest(paths: list) -> str:
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).name.encode())
        h.update(b"\0")
        h.update(Path(p).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


# --------------------------------------------------------------------------
# --check: 만든 재료가 그대로인지 (아무것도 쓰지 않음)
# --------------------------------------------------------------------------
def run_check(work: Path, out: Path, tag: str = "v0") -> int:
    list_fn, yaml_fn = out_files(tag)
    info = load_json(out / f"{tag}_check.json")
    if info.get("made_by") != MADE_BY:
        print(f"[실패] {out}/{tag}_check.json 이 없습니다. 먼저 data/12_check_synth.py --tag {tag} 로 확인하고 재료를 만드세요.")
        return 1
    res = []

    def add(ok, msg):
        res.append((bool(ok), msg))
        print(("  [통과] " if ok else "  [실패] ") + msg, flush=True)

    print("[확인] (아무것도 쓰지 않음)")
    add(info.get("star_ok") is True and info.get("materials"), f"{tag}_check.json: ★ 모두 통과로 기록, 학습 재료 기록 있음")
    mat = info.get("materials") or {}
    n = int(info.get("n_images", -1))
    lines = read_list(out / list_fn) if (out / list_fn).exists() else []
    img_dir, lab_dir = out / "yolo" / "images" / "train", out / "yolo" / "labels" / "train"
    files = sorted(str(p) for p in img_dir.iterdir()) if img_dir.exists() else []
    add(lines == files and len(lines) == n and mat.get("list_sha1") == sha1_of_list(lines),
        f"{list_fn} {len(lines):,}줄 = {img_dir} 의 그림 {len(files):,}장 = 기록 {n:,}장 (해시 {sha1_of_list(lines)})")
    src_of = mat.get("src_of") or {}
    bad_link = [p for p in lines if not (os.path.islink(p) and os.path.realpath(p) == src_of.get(Path(p).name)
                                         and os.path.exists(p))]
    add(not bad_link, "그림 링크가 모두 기록한 원본(풀어 놓은 그림)을 가리키고 열 수 있음" + (f" — 다름: {bad_link[:2]}" if bad_link else ""))
    labs = [lab_dir / f"{Path(p).stem}.txt" for p in lines]
    lab_ok = all(p.exists() for p in labs) and labels_digest(labs) == mat.get("labels_sha1")
    add(lab_ok, f"라벨 {len(labs):,}개가 재료를 만들 때와 같음")
    sp = work / "splits"
    b1 = set(read_list(sp / "b1_train.txt"))
    held = {s: set(read_list(sp / f"{s}.txt")) for s in ("val", "test")}
    for what, names in (("배경", info.get("bg_names") or []), ("객체 원본", info.get("obj_sources") or [])):
        out_b1 = [x for x in names if x not in b1]
        hit = {s: [x for x in names if x in v] for s, v in held.items()}
        add(names and not out_b1 and not hit["val"] and not hit["test"],
            f"{what} {len(names):,}장: b1_train 밖 {len(out_b1)}, 검증 {len(hit['val'])}, 테스트 {len(hit['test'])}")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.utils import YAML
    y = YAML.load(out / yaml_fn) or {}
    tr = y.get("train")
    ok = (Path(str(y.get("path"))) == out and isinstance(tr, list) and len(tr) == 2
          and Path(tr[0]) == work / "yolo" / "b1_train.txt" and (out / tr[1]).resolve() == (out / list_fn).resolve()
          and Path(str(y.get("val"))) == work / "yolo" / "val_monitor.txt" and "test" not in y
          and y.get("names") in ({0: "debris"}, ["debris"]))
    add(ok, f"{yaml_fn}: train = [work/yolo/b1_train.txt, {list_fn}], val = work/yolo/val_monitor.txt, test 없음, 0: debris")
    b1_base = [os.path.basename(x) for x in read_list(work / "yolo" / "b1_train.txt")]
    sub = load_json(sp / "b1_subset.json")
    h1 = sha1_of_list(sorted(b1_base))
    add(h1 == (sub.get("b1_train") or {}).get("sha1", h1) and set(b1_base) == b1,
        f"학습 목록의 B1 부분 {len(b1_base):,}장 = b1_train (해시 {h1})")
    all_base = b1_base + [os.path.basename(x) for x in lines]
    add(len(set(all_base)) == len(all_base), f"합친 학습 목록 {len(all_base):,}장, 겹치는 이름 없음 (해시 {sha1_of_list(sorted(all_base))})")
    cres, _ = cache_checks(work, out, lines, info.get("protected"))
    for ok, msg in cres:
        add(ok, msg)
    bad = [m for ok, m in res if not ok]
    print(f"[확인] {len(res) - len(bad)}/{len(res)} 통과" + (" — 실패가 있습니다" if bad else ""))
    return 1 if bad else 0


# --------------------------------------------------------------------------
def clean_out(work: Path, out: Path, tag: str = "v0"):
    """--overwrite: 이 스크립트가 만든 재료인지, 이 재료로 학습한 run 이 없는지 보고 만든 것만 지움"""
    info = load_json(out / f"{tag}_check.json")
    if info.get("made_by") != MADE_BY:
        sys.exit(f"[중단] {out}/{tag}_check.json 이 없어 이 스크립트가 만든 재료인지 모릅니다. 직접 확인하세요.")
    for ej in sorted((work / "runs").glob("*/experiment.json")):
        if load_json(ej).get("data_yaml") == str(out / out_files(tag)[1]):
            sys.exit(f"[중단] 이 재료로 학습한 run 이 있습니다: {ej.parent}. 다시 만들면 그 학습과 재료가 달라집니다.")
    n = 0
    for d in (out / "yolo" / "images" / "train", out / "yolo" / "labels" / "train"):
        if d.exists():
            for p in d.iterdir():
                p.unlink()
                n += 1
    for p in list((out / "yolo" / "labels").glob("*.cache")) + [out / f for f in out_files(tag)]:
        if p.exists():
            p.unlink()
            n += 1
    print(f"[덮어쓰기] {out} 에서 이 스크립트가 만든 재료 {n:,}개를 지움")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--tag", default="v0", help="결과 파일 이름에 쓰는 이름 (<tag>_train.txt, data_synth_<tag>.yaml, <tag>_check.json …)")
    ap.add_argument("--src", default=None, help="풀어 놓은 합성 묶음 (기본: <work>/synth_<tag>/extracted/synthesis_<tag>_train_2000)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: <work>/synth_<tag>)")
    ap.add_argument("--n", type=int, default=2000, help="있어야 하는 합성 그림 수")
    ap.add_argument("--prefix", default=None, help="합성 그림 이름 = <prefix><배경 이름> (기본: SYN_<TAG 대문자>_)")
    ap.add_argument("--meta-dir", default=None,
                    help="메타데이터(image_manifest·object_manifest …)를 읽을 폴더 (기본: <src>/metadata, 없으면 <src>). "
                         "요소별 묶음처럼 기준 묶음의 메타데이터를 쓸 때")
    ap.add_argument("--bg-from", choices=("auto", "name", "manifest"), default="auto",
                    help="배경 찾는 법: name = 그림 이름 <prefix><배경> (v0), manifest = image_manifest.csv 의 image·background (v1). "
                         "auto = image_manifest 에 image·background 열이 있으면 manifest")
    ap.add_argument("--per-image", default="1-3", help="장당 붙인 개수의 요청 범위 '최소-최대' (보고서 표시용, 판정 아님)")
    ap.add_argument("--tol-px", type=float, default=1.0, help="같은 박스로 보는 네 좌표 차 (원본 해상도 px)")
    ap.add_argument("--ncc-min", type=float, default=0.9, help="배경과 같은 장면으로 보는 정규화 상관 하한 (붙인 박스 밖, 160×90 흑백)")
    ap.add_argument("--preview", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8, help="그림 읽기 스레드 수")
    ap.add_argument("--for-sumin", default=str(HERE.parent / "for_sumin.zip"), help="배경 목록 대조용 (없으면 건너뜀)")
    ap.add_argument("--accept-warnings", action="store_true", help="'확인 필요' 항목을 사람이 봤으면 재료를 만듦")
    ap.add_argument("--overwrite", action="store_true", help="--out 에 이 스크립트가 만든 재료가 있으면 지우고 다시")
    ap.add_argument("--check", action="store_true", help="만든 재료가 그대로인지 확인만 (아무것도 쓰지 않음)")
    a = ap.parse_args()
    tag = a.tag
    if not tag or any(c in tag for c in "/\\ "):
        sys.exit(f"[오류] --tag 는 파일 이름에 쓸 수 있는 글자여야 합니다: {tag!r}")
    if a.prefix is None:
        a.prefix = f"SYN_{tag.upper()}_"
    try:
        pi_lo, pi_hi = (int(x) for x in a.per_image.split("-"))
    except ValueError:
        sys.exit(f"[오류] --per-image 는 '최소-최대' (예: 1-3): {a.per_image!r}")
    list_fn, yaml_fn = out_files(tag)

    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        sys.exit(f"[오류] venv 밖의 파이썬입니다 ({sys.executable}). unset PYTHONPATH; .venv/bin/python -I data/12_check_synth.py")
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    out = Path(os.path.abspath(Path(a.out).expanduser())) if a.out else work / f"synth_{tag}"
    src = Path(os.path.abspath(Path(a.src).expanduser())) if a.src else work / f"synth_{tag}" / "extracted" / f"synthesis_{tag}_train_2000"
    print(f"작업 폴더: {work} / 합성 묶음: {src} / 결과 폴더: {out} / tag {tag} / 이름 접두어 {a.prefix}")
    if a.check:
        sys.exit(run_check(work, out, tag))
    if any((out / f).exists() for f in out_files(tag)) or any((out / "yolo").glob("*/train/*")):
        if not a.overwrite:
            sys.exit(f"[중단] {out} 에 학습 재료가 이미 있습니다. 다시 만들려면 --overwrite (이 스크립트가 만든 것만 지움)")
        clean_out(work, out, tag)
    t0 = time.time()
    sp, meta_dir = work / "splits", work / "meta"

    # 0) 파일 목록 -------------------------------------------------------------------------------
    img_dir, lab_dir = src / "images", src / "labels"
    md = src / "metadata" if (src / "metadata").is_dir() else src  # v1 묶음은 메타데이터가 맨 위에 있음
    meta_other = False
    if a.meta_dir:  # 요소별 묶음: 자체 메타데이터 없이 기준(v1) 묶음의 메타데이터를 씀
        md = Path(os.path.abspath(Path(a.meta_dir).expanduser()))
        meta_other = md.resolve() not in (src.resolve(), (src / "metadata").resolve())
        if not (md / "image_manifest.csv").exists():
            sys.exit(f"[오류] --meta-dir {md} 에 image_manifest.csv 가 없습니다.")
    if not img_dir.is_dir() or not lab_dir.is_dir():
        sys.exit(f"[오류] {src} 에 images/ 와 labels/ 가 없습니다.")
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    labs = sorted(p for p in lab_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
    others = sorted(p.name for d in (img_dir, lab_dir) for p in d.iterdir()
                    if not (p.is_file() and (p.suffix.lower() in IMG_EXTS or p.suffix.lower() == ".txt")))
    links = [p for d in (img_dir, lab_dir) for p in d.iterdir() if p.is_symlink()]
    img_by = {p.stem: p for p in imgs}
    lab_by = {p.stem: p for p in labs}
    stems = sorted(img_by)
    no_lab = sorted(set(img_by) - set(lab_by))
    no_img = sorted(set(lab_by) - set(img_by))
    dup_stem = len(imgs) - len(img_by)
    print(f"그림 {len(imgs):,}장, 라벨 {len(labs):,}개 (짝 없는 그림 {len(no_lab)}, 짝 없는 라벨 {len(no_img)})")

    # 1) 메타데이터 ------------------------------------------------------------------------------
    def read_rows(fn):
        p = md / fn
        if not p.exists():
            return None
        with open(p, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    m_img, m_obj, m_alloc = read_rows("image_manifest.csv"), read_rows("object_manifest.csv"), read_rows("allocation_plan.csv")
    summary = load_json(md / "dataset_summary.json")
    qc_summary = load_json(md / "qc_summary.json") if not meta_other else {}  # v1 형식의 요약 (있으면 보고서에 대조). 기준 묶음 것은 안 씀
    variant_cfg = load_json(src / "variant_config.json")  # 요소별 묶음의 설정 (있으면 기록)
    meta_note = []
    alloc_by_slot = {r["synthetic_slot_id"]: r for r in m_alloc or []}
    m_img_cols = set(m_img[0]) if m_img else set()
    manifest_mode = a.bg_from == "manifest" or (a.bg_from == "auto" and {"image", "background"} <= m_img_cols)
    if variant_cfg:
        meta_note.append(f"variant_config.json: {json.dumps(variant_cfg, ensure_ascii=False)}")
    if meta_other:
        meta_note.append(f"메타데이터는 이 묶음이 아니라 {md} 의 것을 씀 (--meta-dir). 그림 sha256 은 대조하지 않고 라벨 sha256 만 대조")
    if a.bg_from == "manifest" and not {"image", "background"} <= m_img_cols:
        sys.exit("[오류] --bg-from manifest 인데 image_manifest.csv 에 image·background 열이 없습니다.")

    def norm_obj(r: dict) -> dict:
        """메타데이터의 붙인 객체 한 줄 -> 공통 키 (v0: allocation_plan 의 source_image, v1: object_manifest 의 source_object)"""
        slot = r.get("synthetic_slot_id", "")
        al = alloc_by_slot.get(slot) or {}
        return {"slot": slot, "object_id": r.get("object_id", ""), "cls": r.get("synthesis_class", "?"),
                "yolo_label": r.get("yolo_label") or "", "y_norm": r.get("actual_y_norm", ""),
                "source_image": al.get("source_image") or r.get("source_image") or r.get("source_object") or ""}

    placed_rows = [r for r in m_obj or [] if (r.get("placement_status") or "PLACED") == "PLACED"]
    all_objs = [norm_obj(r) for r in placed_rows]
    bg_of, unresolved = {}, []          # 합성 그림(stem) -> 배경 키 (이름 또는 메타데이터)
    objs_of = collections.defaultdict(list)  # 합성 그림(stem) -> 붙인 객체 (공통 키)
    placed_of, orig_cnt_of = {}, {}     # 메타데이터의 붙인 개수 / 원래 박스 수 (있을 때만)
    man_bg, meta_bg_bad = None, []
    if not manifest_mode:
        # v0: 그림 이름 = <prefix><배경>, 메타데이터는 배경 키로 묶임 (배경 1장 = 합성 1장)
        man_bg = collections.Counter(r["background_key"] for r in m_img) if m_img else None
        man_img = {r["background_key"]: r for r in m_img} if m_img else {}
        obj_by_bg = collections.defaultdict(list)
        for r in placed_rows:
            obj_by_bg[r["background_key"]].append(norm_obj(r))
        for s in stems:
            if s.startswith(a.prefix) and len(s) > len(a.prefix):
                bgk = s[len(a.prefix):]
                bg_of[s] = bgk
                objs_of[s] = obj_by_bg.get(bgk, [])
                if bgk in man_img and "placed_objects" in man_img[bgk]:
                    placed_of[s] = man_img[bgk]["placed_objects"]
            else:
                unresolved.append(s)
        if m_img is None:
            meta_note.append("image_manifest.csv 없음: 배경은 이름으로만 찾음")
    else:
        # v1: 그림 이름(v1_N)에는 배경이 없음 -> image_manifest 의 background (같은 배경을 여러 번 쓸 수 있음).
        # object_manifest 는 sample(= 그림 이름)로 묶고, 배경 키·source_image_member 가 image_manifest 와 같은지 봄
        row_of = {}
        for r in m_img:
            row_of.setdefault(Path(r["image"]).stem, []).append(r)
        obj_by_sample = collections.defaultdict(list)
        for r in placed_rows:
            obj_by_sample[r.get("sample", "")].append(r)
        for s in stems:
            rs = row_of.get(s) or []
            if len(rs) != 1:
                unresolved.append(s)
                if len(rs) > 1:
                    meta_bg_bad.append((s, "image_manifest 에 두 번 이상"))
                continue
            r = rs[0]
            orows = obj_by_sample.get(r.get("sample") or s, [])
            members = {Path(o["source_image_member"]).stem for o in orows if o.get("source_image_member")}
            keys = {r["background"].lower()} | {o["background_key"].lower() for o in orows if o.get("background_key")} \
                | {m.lower() for m in members}
            if len(keys) > 1:
                meta_bg_bad.append((s, sorted(keys)))
            # 대소문자가 살아 있는 source_image_member 가 하나면 그것을, 아니면 background (소문자일 수 있음)
            bg_of[s] = next(iter(members)) if len(members) == 1 else r["background"]
            objs_of[s] = [norm_obj(o) for o in orows]
            if "placed_objects" in r:
                placed_of[s] = r["placed_objects"]
            oc = {o.get("original_label_count") for o in orows if o.get("original_label_count") not in (None, "")}
            if len(oc) == 1:
                orig_cnt_of[s] = next(iter(oc))
        n_obj_rows = sum(len(v) for v in obj_by_sample.values())
        n_used = sum(len(objs_of[s]) for s in bg_of)
        meta_note.append(f"배경은 image_manifest.csv 의 background 로 찾음 (그림 이름에 배경이 없음). object_manifest PLACED {n_obj_rows:,}줄 중 "
                         f"그림과 이어진 것 {n_used:,}줄")
    if m_obj is None:
        meta_note.append("object_manifest.csv 없음: 붙인 객체는 B1 라벨과의 차이로만 셈")
    want_names = {f"{b}.png" for b in bg_of.values()} | {o["source_image"] for o in all_objs if o["source_image"]}
    want_lower = {b.lower() for b in bg_of.values()}
    meta, name_of_stem, names_of_lower = {}, {}, collections.defaultdict(set)
    for r in iter_csv(meta_dir / "images.csv", IMG_COLS):
        st = Path(r[0]).stem
        if r[0] in want_names or f"{st}.png" in want_names or st.lower() in want_lower:
            meta[r[0]] = dict(zip(IMG_COLS, r))
            name_of_stem[st] = r[0]
            names_of_lower[st.lower()].add(r[0])
    bg_name, ci_used, ci_ambig = {}, 0, []
    for s, b in bg_of.items():
        n = name_of_stem.get(b)
        if n is None and len(names_of_lower.get(b.lower(), ())) == 1:  # 메타데이터의 배경 이름이 소문자인 경우
            n = next(iter(names_of_lower[b.lower()]))
            ci_used += 1
        elif n is None and len(names_of_lower.get(b.lower(), ())) > 1:
            ci_ambig.append(s)
        bg_name[s] = n
    if ci_used:
        meta_note.append(f"배경 {ci_used:,}장은 대소문자를 무시하고 images.csv 에서 찾음 (메타데이터의 이름이 소문자)")
    if ci_ambig:
        meta_note.append(f"대소문자를 무시하면 images.csv 에 둘 이상 맞는 배경 {len(ci_ambig)}장 -> 못 찾은 것으로 셈 (예: {ci_ambig[:2]})")
    unresolved += [s for s, n in bg_name.items() if n is None]
    b1_names = read_list(sp / "b1_train.txt")
    b1 = set(b1_names)
    held = {s: set(read_list(sp / f"{s}.txt")) for s in ("val", "test")}
    vm = set(read_list(sp / "val_monitor.txt")) if (sp / "val_monitor.txt").exists() else set()
    bgs = [n for n in bg_name.values() if n]
    bg_cnt = collections.Counter(bgs)
    print(f"배경: 찾음 {len(bgs):,}/{len(stems):,}장 ({'메타데이터' if manifest_mode else '이름'}으로) (서로 다른 배경 {len(bg_cnt):,}), images.csv 에서 못 찾음 {len(unresolved)}")

    # 3) 라벨 읽기·박스 대조 ---------------------------------------------------------------------
    b1_lab_dir = work / "yolo" / "labels" / "train"
    items, fmt_bad, cls_fix, dup_lines = [], [], collections.Counter(), 0
    cls_fix_kind = collections.Counter()
    orig_missing, orig_exact, orig_tol, orig_total = [], 0, 0, 0
    unexplained, man_missing, count_mismatch, b1_lab_missing = [], [], [], []
    orig_cnt_mismatch = []
    for s in stems:
        bgn = bg_name.get(s)
        text = lab_by[s].read_text(encoding="utf-8") if s in lab_by else ""
        rows, bad, dup = parse_label(text)
        dup_lines += dup
        fmt_bad += [(s, *b) for b in bad]
        if bgn is None:
            continue
        m = meta[bgn]
        bg_link = work / "yolo" / "images" / "train" / bgn  # B1 이 학습에 쓴 경로 (원본 PNG 링크). b1_train 밖이면 images.csv 경로
        bg_path = str(bg_link) if bg_link.exists() else m["img_path"]
        W0, H0 = MY.to_int(m["width"]), MY.to_int(m["height"])
        if not (W0 and H0):  # 07 과 같이 라벨에 크기가 없으면 PNG 헤더, 그것도 없으면 1280×720
            W0, H0 = MY.png_size(bg_path) or (1280, 720)
        v0_px = [to_px(*r[2:], W0, H0) for r in rows]
        try:
            b1_rows, _b, _d = parse_label((b1_lab_dir / f"{Path(bgn).stem}.txt").read_text(encoding="utf-8"))
        except FileNotFoundError:
            b1_rows = []
            b1_lab_missing.append(bgn)
        b1_px = [to_px(*r[2:], W0, H0) for r in b1_rows]
        mt, used = greedy_match(b1_px, v0_px, a.tol_px)
        orig_total += len(b1_px)
        for (i, d), br in zip(mt, b1_rows):
            if i < 0:
                orig_missing.append((s, br[0]))
            else:
                orig_exact += fix_cls(rows[i][0], rows[i][1]) == fix_cls(br[0], br[1])
                orig_tol += 1
        orig_idx = [i for i, _d in mt if i >= 0]
        pasted_idx = [i for i in range(len(rows)) if not used[i]]
        mrows = objs_of.get(s, [])
        man_px = []
        for r in mrows:
            rr, _b, _d = parse_label(r["yolo_label"])
            man_px.append(to_px(*rr[0][2:], W0, H0) if rr else (math.nan,) * 4)
        mm, mused = greedy_match([v0_px[i] for i in pasted_idx], man_px, a.tol_px)
        for (k, _d), i in zip(mm, pasted_idx):
            if k < 0 and m_obj is not None:
                unexplained.append((s, rows[i][0]))
        man_missing += [(s, mrows[k]["slot"]) for k, u in enumerate(mused) if not u]
        if s in placed_of:
            try:
                if int(placed_of[s]) != len(pasted_idx):
                    count_mismatch.append((s, placed_of[s], len(pasted_idx)))
            except ValueError:
                pass
        if s in orig_cnt_of:  # v1: object_manifest 의 original_label_count 와 B1 라벨 박스 수
            try:
                if int(orig_cnt_of[s]) != len(b1_rows):
                    orig_cnt_mismatch.append((s, orig_cnt_of[s], len(b1_rows)))
            except ValueError:
                pass
        for i in range(len(rows)):
            if rows[i][1] != 0:
                cls_fix[rows[i][1]] += 1
                cls_fix_kind["원래 박스" if i in orig_idx else "붙인 박스"] += 1
        pasted = []
        for (k, _d), i in zip(mm, pasted_idx):
            b = clip_box(v0_px[i], W0, H0)
            # 정규화 좌표(소수 8자리)를 픽셀로 되돌릴 때 생기는 부동소수 오차(16 -> 15.99999)를 없앰. 실제 박스는 정수 픽셀
            w, h = round(b[2] - b[0], 3), round(b[3] - b[1], 3)
            mr = mrows[k] if k >= 0 else {}
            pasted.append({"px": b, "w": w, "h": h, "area": w * h, "size4": size4(w * h), "long": max(w, h), "short": min(w, h),
                           "cls": mr.get("cls", "?"), "object_id": mr.get("object_id", ""), "slot": mr.get("slot", ""),
                           "source_image": mr.get("source_image", ""), "y_norm": mr.get("y_norm", ""),
                           "line": rows[i][0], "changed": math.nan})
        orig_px = [clip_box(v0_px[i], W0, H0) for i in orig_idx]
        ov = sum(1 for p in pasted for o in orig_px if inter(p["px"], o) > 0)
        items.append({"name": s, "file": img_by[s].name, "v0_path": str(img_by[s]),
                      "bg": bgn, "bg_path": bg_path, "meta": m, "W0": W0, "H0": H0,
                      "time": m["time"], "weather": m["weather"], "road": m["road"], "group": B1S.group_of(m),
                      "clip": B1S.clip_of(m), "rows": rows, "orig_idx": orig_idx, "orig_px": orig_px, "pasted": pasted,
                      "sizes": {p["size4"] for p in pasted}, "overlap_orig": ov, "n_b1": len(b1_rows)})
    print(f"라벨: 원래 박스 {orig_total:,}개 중 남음 {orig_tol:,} (글자까지 같음 {orig_exact:,}), 빠짐 {len(orig_missing)}; "
          f"붙인 박스 {sum(len(it['pasted']) for it in items):,}개 ({time.time() - t0:.0f}초)")

    # 3b) 메타데이터의 sha256 (v1 image_manifest 에 있을 때만) -------------------------------------------
    sha_bad = []
    if m_img and {"image_sha256", "label_sha256"} <= m_img_cols:
        def sha256_of(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
        for r in m_img:
            st = Path(r.get("image", "")).stem
            for col, path in ((("image_sha256", img_by.get(st)),) if not meta_other else ()) + (("label_sha256", lab_by.get(st)),):
                if path is None:
                    sha_bad.append((st, col, "파일 없음"))
                elif sha256_of(path) != (r.get(col) or "").lower():
                    sha_bad.append((st, col))
        print(f"sha256: image_manifest {len(m_img):,}줄의 {'라벨' if meta_other else '그림·라벨'} 대조, 다른 것 {len(sha_bad)}")

    # 4) 그림 확인 (열림·해상도·같은 장면·붙인 흔적) -------------------------------------------------
    print(f"그림 확인 중 ({len(items):,}장 + 배경, 스레드 {a.jobs}) ...", flush=True)
    t1 = time.time()
    tasks = [(it["v0_path"], it["bg_path"], [p["px"] for p in it["pasted"]], it["W0"], it["H0"]) for it in items]
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        pres = list(ex.map(pixel_task, tasks))
    for it, r in zip(items, pres):
        it["pix"] = r
        it["ncc"] = r.get("ncc", float("nan"))
        for p, c in zip(it["pasted"], r.get("changed_in", [])):
            p["changed"] = c
    unread_v0 = [it["name"] for it in items if not it["pix"]["read_v0"]]
    unread_bg = [it["bg"] for it in items if not it["pix"]["read_bg"]]
    # 배경을 못 찾은 그림도 열리는지는 봄
    for s in unresolved:
        if s in img_by:
            import cv2
            if cv2.imread(str(img_by[s]), cv2.IMREAD_COLOR) is None:
                unread_v0.append(s)
    res_diff = [(it["name"], it["pix"].get("v0_wh"), (it["W0"], it["H0"])) for it in items
                if it["pix"].get("v0_wh") and tuple(it["pix"]["v0_wh"]) != (it["W0"], it["H0"])]
    bg_wh_diff = [(it["bg"], it["pix"].get("bg_wh"), (it["W0"], it["H0"])) for it in items
                  if it["pix"].get("bg_wh") and tuple(it["pix"]["bg_wh"]) != (it["W0"], it["H0"])]
    low_ncc = [(it["name"], it["ncc"]) for it in items if not (it["ncc"] >= a.ncc_min)]
    no_trace = [(it["name"], p["line"], p["changed"]) for it in items for p in it["pasted"] if not (p["changed"] >= PASTE_MIN_CHANGED)]
    nccs = [it["ncc"] for it in items if math.isfinite(it["ncc"])]
    same_out = [it["pix"].get("same_out", math.nan) for it in items]
    same_out = [v for v in same_out if math.isfinite(v)]
    print(f"그림 확인 {time.time() - t1:.0f}초: 못 연 그림 {len(unread_v0)}, 못 연 배경 {len(unread_bg)}, "
          f"상관 최소 {min(nccs) if nccs else float('nan'):.4f}, 붙인 박스 밖 같은 픽셀 평균 {statistics.mean(same_out) if same_out else 0:.4%}")

    # 5) ★ 판정 ----------------------------------------------------------------------------------
    star = collections.OrderedDict()
    s1 = []
    if len(imgs) != a.n:
        s1.append(f"그림 {len(imgs):,}장 (있어야 하는 수 {a.n:,})")
    if len(labs) != a.n:
        s1.append(f"라벨 {len(labs):,}개 (있어야 하는 수 {a.n:,})")
    if no_lab:
        s1.append(f"라벨 없는 그림 {len(no_lab)}장 (예: {no_lab[:2]})")
    if no_img:
        s1.append(f"그림 없는 라벨 {len(no_img)}개 (예: {no_img[:2]})")
    if dup_stem:
        s1.append(f"확장자만 다르고 이름이 같은 그림 {dup_stem}장")
    if links:
        s1.append(f"묶음 안의 심볼릭 링크 {len(links)}개")
    if unread_v0:
        s1.append(f"열리지 않는 그림 {len(unread_v0)}장 (예: {unread_v0[:2]})")
    if fmt_bad:
        s1.append(f"Ultralytics 가 버릴 라벨 줄 {len(fmt_bad)}개, {len({b[0] for b in fmt_bad})}장 (예: {fmt_bad[:2]})")
    star["★1"] = (not s1, f"그림 {len(imgs):,}장·라벨 {len(labs):,}개, 이름 1:1, 모두 열림, 라벨 형식 오류 0", s1)

    s2 = []
    if unresolved:
        s2.append(f"배경을 이름으로 못 찾은 그림 {len(unresolved)}장 (예: {unresolved[:2]})")
    if man_bg is not None:
        name_bg = collections.Counter(bg_of.values())
        if name_bg != man_bg:
            only_n, only_m = sorted(set(name_bg) - set(man_bg)), sorted(set(man_bg) - set(name_bg))
            s2.append(f"이름의 배경과 image_manifest 의 배경이 다름 (이름에만 {len(only_n)}, 메타데이터에만 {len(only_m)}, "
                      f"예: {(only_n or only_m)[:2]})")
    if meta_bg_bad:
        s2.append(f"메타데이터끼리 배경이 다른 그림 {len(meta_bg_bad)}장 (image_manifest·object_manifest·source_image_member, 예: {meta_bg_bad[:2]})")
    out_b1 = sorted({n for n in bgs if n not in b1})
    not_tr = sorted({n for n in bgs if meta[n]["split"] != "train"})
    hit_bg = {k: sorted({n for n in bgs if n in v}) for k, v in held.items()}
    hit_vm = sorted({n for n in bgs if n in vm})
    if out_b1:
        s2.append(f"b1_train 밖의 배경 {len(out_b1)}장 (예: {out_b1[:2]})")
    if not_tr:
        s2.append(f"images.csv 에서 split 이 train 이 아닌 배경 {len(not_tr)}장 (예: {not_tr[:2]})")
    for k, v in hit_bg.items():
        if v:
            s2.append(f"{'검증' if k == 'val' else '테스트'} 분할 배경 {len(v)}장 (예: {v[:2]})")
    if hit_vm:
        s2.append(f"val_monitor 배경 {len(hit_vm)}장")
    if unread_bg:
        s2.append(f"열리지 않는 배경 원본 {len(unread_bg)}장 (예: {unread_bg[:2]})")
    if low_ncc:
        s2.append(f"배경과 같은 장면으로 보기 어려운 그림 {len(low_ncc)}장 (상관 < {a.ncc_min}, 예: {low_ncc[:2]})")
    srcs = sorted({o["source_image"] for o in all_objs if o["source_image"]})
    no_src = [o["slot"] for o in all_objs if not o["source_image"]]
    src_unres = sorted({v for v in srcs if v not in meta})
    src_out = sorted({v for v in srcs if v in meta and v not in b1})
    src_hit = {k: sorted({v for v in srcs if v in s_}) for k, s_ in held.items()}
    if m_obj is not None and (m_alloc is not None or manifest_mode):
        if no_src:
            s2.append(f"메타데이터에서 객체 원본을 못 찾은 붙인 객체 {len(no_src)}개")
        if src_unres:
            s2.append(f"images.csv 에 없는 객체 원본 {len(src_unres)}장 (예: {src_unres[:2]})")
        if src_out:
            s2.append(f"b1_train 밖의 객체 원본 {len(src_out)}장 (예: {src_out[:2]})")
        for k, v in src_hit.items():
            if v:
                s2.append(f"{'검증' if k == 'val' else '테스트'} 분할 객체 원본 {len(v)}장 (예: {v[:2]})")
    star["★2"] = (not s2, f"배경 {len(bgs):,}장(이름 = 메타데이터)이 모두 b1_train 안·split=train, 검증·테스트 0, 같은 장면"
                          f" / 객체 원본 {len(srcs):,}장도 b1_train 안·검증·테스트 0", s2)

    s3 = []
    if b1_lab_missing:
        s3.append(f"B1 라벨 txt 가 없는 배경 {len(b1_lab_missing)}장 (예: {b1_lab_missing[:2]})")
    if orig_missing:
        s3.append(f"합성 라벨에서 빠진 원래 박스 {len(orig_missing)}개, {len({x[0] for x in orig_missing})}장 (예: {orig_missing[:2]})")
    star["★3"] = (not s3, f"원래 낙하물 박스 {orig_total:,}개가 모두 합성 라벨에 남음 (≤ {a.tol_px:g}px)", s3)
    star_ok = all(v[0] for v in star.values())

    warn = []
    if unexplained:
        warn.append(f"설명 안 되는 라벨 줄 {len(unexplained)}개 (원래 박스도 메타데이터의 붙인 객체도 아님, 예: {unexplained[:2]})")
    if man_missing:
        warn.append(f"메타데이터에는 있는데 라벨에 없는 붙인 객체 {len(man_missing)}개 (예: {man_missing[:2]})")
    if no_trace:
        warn.append(f"붙인 흔적이 없는 박스 {len(no_trace)}개 (박스 안에서 배경과 달라진 픽셀 < {PASTE_MIN_CHANGED:.0%}, 예: {no_trace[:2]})")
    if orig_cnt_mismatch:
        warn.append(f"object_manifest 의 원래 박스 수(original_label_count)와 B1 라벨 박스 수가 다른 그림 {len(orig_cnt_mismatch)}장 (예: {orig_cnt_mismatch[:2]})")
    if sha_bad:
        warn.append(f"image_manifest 의 sha256 과 파일이 다른 것 {len(sha_bad)}개 (예: {sha_bad[:2]})")
    if count_mismatch:
        warn.append(f"image_manifest 의 붙인 개수와 라벨이 다른 그림 {len(count_mismatch)}장 (예: {count_mismatch[:2]})")

    # 6) 표에 쓸 값 -------------------------------------------------------------------------------
    pasted_all = [p for it in items for p in it["pasted"]]
    n_p = len(pasted_all)
    c4 = collections.Counter(p["size4"] for p in pasted_all)
    ratios = load_json(work / "reports" / "failure_b1_val" / "synth_ratios.json")
    pb = (ratios.get("plan_b") or {})
    plan_b = dict(zip(pb["size4"]["labels"], pb["size4"]["r"])) if pb.get("size4") else PLAN_B_DEFAULT["size4"]
    plan_b_src = "work/reports/failure_b1_val/synth_ratios.json plan_b" if pb.get("size4") else "기본값(B안)"
    plan_b_cls = dict(zip(pb["cls"]["labels"], pb["cls"]["r"])) if pb.get("cls") else {}
    bins = collections.Counter(bin_of(math.sqrt(p["area"]), EDGES) for p in pasted_all)
    lbins = collections.Counter(bin_of(p["long"], LONG_EDGES) for p in pasted_all)
    per_img = collections.Counter(len(it["pasted"]) for it in items)
    cls_c = collections.Counter(p["cls"] for p in pasted_all)
    t_v0 = collections.Counter(it["time"] for it in items)
    w_v0 = collections.Counter(it["weather"] for it in items)
    t_b1 = collections.Counter()
    for r in iter_csv(meta_dir / "images.csv", ("image", "time")):
        if r[0] in b1:
            t_b1[r[1]] += 1
    in_sumin = None
    if a.for_sumin and Path(a.for_sumin).exists():
        with zipfile.ZipFile(a.for_sumin) as z:
            sumin_bg = {Path(n).name for n in z.namelist() if "/backgrounds/" in n and n.endswith(".png")}
        in_sumin = sum(1 for n in set(bgs) if n in sumin_bg)
    long_in = sum(1 for p in pasted_all if 16 <= p["long"] <= 32)
    small_side = sum(1 for p in pasted_all if p["short"] < 4)
    ov_total = sum(it["overlap_orig"] for it in items)
    groups = {it["group"] for it in items}
    clips = {it["clip"] for it in items}

    # 7) 미리보기 --------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    pv_dir = out / "preview"
    pv_dir.mkdir(exist_ok=True)
    for old in pv_dir.glob(f"{tag}_preview_*.png"):
        old.unlink()
    pv = pick_preview([it for it in items if it["pix"].get("read_v0") and it["pix"].get("read_bg")], a.preview, a.seed)
    pv_files = []
    for i, it in enumerate(pv, 1):
        fn = pv_dir / f"{tag}_preview_{i:02d}.png"
        draw_preview(it, i, fn)
        pv_files.append(fn.name)
    print(f"미리보기 {len(pv_files)}장 -> {pv_dir}")

    # 8) CSV ------------------------------------------------------------------------------------
    rows_img, rows_box = [], []
    for it in items:
        r = it["pix"]
        rows_img.append({"image": it["file"] or it["name"], "background": it["bg"], "group_id": it["group"], "clip_id": it["clip"],
                         "time": it["time"], "weather": it["weather"], "road": it["road"],
                         f"{tag}_w": (r.get("v0_wh") or ("", ""))[0], f"{tag}_h": (r.get("v0_wh") or ("", ""))[1],
                         "bg_w": it["W0"], "bg_h": it["H0"], "n_b1_boxes": it["n_b1"], "n_orig_kept": len(it["orig_idx"]),
                         "n_pasted": len(it["pasted"]), "n_label_lines": len(it["rows"]),
                         "ncc": f"{it['ncc']:.5f}", "same_px_outside": f"{r.get('same_out', math.nan):.6f}",
                         "pasted_overlap_orig": it["overlap_orig"]})
        for k in it["orig_idx"]:
            b = clip_box(to_px(*it["rows"][k][2:], it["W0"], it["H0"]), it["W0"], it["H0"])
            bw, bh = round(b[2] - b[0], 3), round(b[3] - b[1], 3)
            rows_box.append({"image": it["name"], "kind": "orig", "cls": "", "x1": f"{b[0]:.1f}", "y1": f"{b[1]:.1f}",
                             "x2": f"{b[2]:.1f}", "y2": f"{b[3]:.1f}", "w": f"{bw:.1f}", "h": f"{bh:.1f}",
                             "area": f"{bw * bh:.0f}", "size4": size4(bw * bh),
                             "long": f"{max(bw, bh):.1f}", "object_id": "", "source_image": "",
                             "changed_in_box": ""})
        for p in it["pasted"]:
            b = p["px"]
            rows_box.append({"image": it["name"], "kind": "pasted", "cls": p["cls"], "x1": f"{b[0]:.1f}", "y1": f"{b[1]:.1f}",
                             "x2": f"{b[2]:.1f}", "y2": f"{b[3]:.1f}", "w": f"{p['w']:.1f}", "h": f"{p['h']:.1f}",
                             "area": f"{p['area']:.0f}", "size4": p["size4"], "long": f"{p['long']:.1f}",
                             "object_id": p["object_id"], "source_image": p["source_image"],
                             "changed_in_box": f"{p['changed']:.3f}"})
    write_csv(out / f"{tag}_images.csv", rows_img, list(rows_img[0]) if rows_img else ["image"])
    write_csv(out / f"{tag}_boxes.csv", rows_box, list(rows_box[0]) if rows_box else ["image"])

    # 9) 학습 재료 (★ 통과 + 확인 필요 없음 또는 --accept-warnings) -------------------------------------
    created = now()
    make = star_ok and (not warn or a.accept_warnings)
    materials, cache_res, protected = None, [], None
    if make:
        yi, yl = out / "yolo" / "images" / "train", out / "yolo" / "labels" / "train"
        yi.mkdir(parents=True, exist_ok=True)
        yl.mkdir(parents=True, exist_ok=True)
        src_of, lines = {}, []
        for it in items:
            sp_img = Path(it["v0_path"])
            dst = yi / sp_img.name
            os.symlink(str(sp_img.resolve()), dst)
            src_of[dst.name] = str(sp_img.resolve())
            fixed = [fix_cls(r[0], r[1]) for r in it["rows"]]
            (yl / f"{sp_img.stem}.txt").write_text("".join(f"{ln}\n" for ln in fixed), encoding="utf-8")
            lines.append(str(dst))
        lines.sort()
        (out / list_fn).write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
        n_b1 = len(b1_names)
        (out / yaml_fn).write_text(yaml_text_of(work, out, n_b1, len(lines), created, tag), encoding="utf-8")
        cache_res, protected = cache_checks(work, out, lines, None)
        labs_out = [yl / f"{Path(x).stem}.txt" for x in lines]
        materials = {"list": str(out / list_fn), "list_sha1": sha1_of_list(lines), "n": len(lines),
                     "labels_sha1": labels_digest(labs_out), "yaml": str(out / yaml_fn),
                     "yaml_sha1": file_sha1(out / yaml_fn), "src_of": src_of,
                     "train_combined": {"images": n_b1 + len(lines),
                                        "sha1": sha1_of_list(sorted([os.path.basename(x) for x in read_list(work / "yolo" / "b1_train.txt")]
                                                                    + [os.path.basename(x) for x in lines]))}}
        if not all(ok for ok, _ in cache_res):
            print("[실패] 캐시 확인에서 걸렸습니다: " + "; ".join(m for ok, m in cache_res if not ok))

    # 10) 기록·보고서 ------------------------------------------------------------------------------
    info = {
        "made_by": MADE_BY, "created": created, "work": str(work), "src": str(src), "out": str(out), "n_images": len(stems),
        "tag": tag, "params": {"n": a.n, "prefix": a.prefix, "per_image": [pi_lo, pi_hi], "tol_px": a.tol_px, "ncc_min": a.ncc_min, "seed": a.seed,
                   "same_tol": SAME_TOL, "paste_min_changed": PASTE_MIN_CHANGED},
        "star": {k: {"ok": v[0], "what": v[1], "fail": v[2]} for k, v in star.items()}, "star_ok": star_ok,
        "warnings": warn, "accept_warnings": a.accept_warnings,
        "counts": {"images": len(imgs), "labels": len(labs), "label_lines": sum(len(it["rows"]) for it in items),
                   "orig_boxes": orig_total, "orig_kept": orig_tol, "orig_exact": orig_exact, "pasted": n_p,
                   "class_fixed": dict(cls_fix), "class_fixed_kind": dict(cls_fix_kind), "dup_lines": dup_lines,
                   "res_diff": len(res_diff), "bg_res_diff": len(bg_wh_diff), "unique_bg": len(bg_cnt),
                   "bg_reused": sum(1 for v in bg_cnt.values() if v > 1), "in_for_sumin": in_sumin,
                   "groups": len(groups), "clips": len(clips), "pasted_overlap_orig": ov_total,
                   "long_16_32": long_in, "short_lt4": small_side, "obj_sources": len(srcs),
                   "ncc_min": min(nccs) if nccs else None, "same_out_mean": statistics.mean(same_out) if same_out else None,
                   "same_out_min": min(same_out) if same_out else None},
        "size4": {k: c4[k] for k, _, _ in SIZE4}, "plan_b_size4": plan_b, "per_image": {str(k): v for k, v in sorted(per_img.items())},
        "cls": dict(cls_c), "time": dict(t_v0), "weather": dict(w_v0),
        "bg_names": sorted(set(bgs)), "obj_sources": srcs,
        "materials": materials, "protected": protected, "cache_checks": [{"ok": ok, "msg": m} for ok, m in cache_res],
        "preview": pv_files, "metadata_notes": meta_note, "dataset_summary": summary, "qc_summary": qc_summary,
        "bg_from": "manifest" if manifest_mode else "name", "meta_dir": str(md), "meta_other": meta_other, "variant_config": variant_cfg, "sha256_checked": bool(m_img and {"image_sha256", "label_sha256"} <= m_img_cols),
        "sha256_bad": len(sha_bad), "orig_count_mismatch": len(orig_cnt_mismatch),
    }
    (out / f"{tag}_check.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    def tbl(head, rows):
        return [head, "|" + "---|" * (head.count("|") - 1)] + rows

    md_ = [
        f"# 합성 {tag} 확인 — {src.name}", "",
        f"- 확인한 날 {created} · `data/12_check_synth.py` · 합성 묶음 `{src}`",
        f"- 결과: **★ {'모두 통과' if star_ok else '실패 있음 → 학습하지 않음'}**"
        + (f" · 확인 필요 {len(warn)}개" if warn else " · 확인 필요 없음")
        + (f" · 학습 재료 만듦 (`{yaml_fn}`)" if materials else " · 학습 재료 안 만듦"),
        "",
        "## 1. ★ 확인 (하나라도 실패하면 학습하지 않음)", "",
    ]
    md_ += tbl("| ★ | 확인한 것 | 결과 |", [f"| {k} | {v[1]} | {'통과' if v[0] else '**실패**: ' + ' / '.join(v[2])} |"
                                          for k, v in star.items()])
    md_ += ["",
            f"- ★2 같은 장면: 붙인 박스 밖 160×90 흑백 정규화 상관 최소 {info['counts']['ncc_min'] or 0:.4f} (기준 {a.ncc_min}), "
            f"원본 해상도에서 붙인 박스(+6px) 밖 픽셀이 배경과 같은 비율 평균 {info['counts']['same_out_mean'] or 0:.4%}, "
            f"최소 {info['counts']['same_out_min'] or 0:.4%} (차 ≤ {SAME_TOL})",
            f"- ★2 배경: 서로 다른 배경 {len(bg_cnt):,}장, 같은 배경을 두 번 이상 쓴 것 {info['counts']['bg_reused']}장, "
            + (f"for_sumin.zip 배경 2,000장 안 {in_sumin:,}장" if in_sumin is not None else "for_sumin.zip 대조 못 함"),
            f"- ★3 원래 박스: {orig_total:,}개 중 글자까지 같은 줄 {orig_exact:,}개, {a.tol_px:g}px 안 {orig_tol:,}개",
            ""]
    md_ += ["## 2. 확인 필요 (있으면 사람이 보고 결정)", ""]
    md_ += [f"- {w}" for w in warn] or ["- 없음: 라벨 줄이 모두 '원래 박스' 또는 '메타데이터의 붙인 객체'로 설명되고, 붙인 박스 안은 모두 배경과 달라짐"]
    md_ += ["", "## 3. 라벨·해상도", "",
            f"- 클래스가 0 이 아닌 줄: **{sum(cls_fix.values())}개**" + (f" ({dict(cls_fix)}, {dict(cls_fix_kind)}) → 우리 사본 라벨에서 0 으로 바꿈"
                                                                  if cls_fix else " (바꾼 것 없음)"),
            f"- 해상도: 합성 그림이 배경 원본과 다른 장 **{len(res_diff)}장**"
            + (f" (예: {res_diff[:3]})" if res_diff else f" (모두 {items[0]['pix'].get('v0_wh') if items else '-'} = 배경 원본)"),
            f"- 중복 줄 {dup_lines}개 (Ultralytics 가 학습 때 지움)"] + [f"- {x}" for x in meta_note]
    md_ += ["", "## 4. 붙인 객체 크기 (B1 실패 분석과 같은 기준: 원본 해상도 면적, 이미지 안으로 자른 박스)", "",
            f"- 붙인 객체 {n_p:,}개 = 합성 라벨 중 B1 원래 박스와 맞지 않는 줄 (메타데이터 object_manifest 와 대조). 목표 비율: {plan_b_src}", ""]
    md_ += tbl(f"| 구간 | 면적 기준 | B안 목표 | {tag} 개수 | {tag} 비율 | 차이 (%p) |",
               [f"| **{k}** | {SIZE4_KO[k]} | {100 * plan_b.get(k, 0):.1f}% | {c4[k]:,} | {pct(c4[k], n_p)} | "
                f"{(100 * c4[k] / n_p - 100 * plan_b.get(k, 0)) if n_p else 0:+.1f} |" for k, _, _ in SIZE4]
               + [f"| 합계 | | 100% | {n_p:,} | 100% | |"])
    md_ += ["", f"- 긴 변 16~32px: {long_in:,}개 ({pct(long_in, n_p)}) · 한 변 4px 미만: {small_side}개 · "
                f"√(w·h) 중앙값 {statistics.median(math.sqrt(p['area']) for p in pasted_all) if pasted_all else 0:.1f}px, "
                f"가로×세로 중앙값 {statistics.median(p['w'] for p in pasted_all) if pasted_all else 0:.0f}×"
                f"{statistics.median(p['h'] for p in pasted_all) if pasted_all else 0:.0f}px", "", "세부 구간:", ""]
    md_ += tbl("| √(w·h) px | 개수 | 비율 |", [f"| {bin_label(i, EDGES)} | {bins[i]:,} | {pct(bins[i], n_p)} |"
                                          for i in range(len(EDGES) - 1) if bins[i]])
    md_ += [""]
    md_ += tbl("| 긴 변 px | 개수 | 비율 |", [f"| {bin_label(i, LONG_EDGES)} | {lbins[i]:,} | {pct(lbins[i], n_p)} |"
                                        for i in range(len(LONG_EDGES) - 1) if lbins[i]])
    md_ += ["", f"## 5. 한 장에 붙인 객체 수 (요청 {pi_lo}~{pi_hi}개)", ""]
    md_ += tbl("| 붙인 개수 | 장수 | 비율 |", [f"| {k}개{' ← 요청 밖' if not pi_lo <= k <= pi_hi else ''} | {v:,} | {pct(v, len(items))} |"
                                         for k, v in sorted(per_img.items())])
    md_ += ["", f"- {pi_lo}~{pi_hi}개: {sum(v for k, v in per_img.items() if pi_lo <= k <= pi_hi):,}장, 요청 밖: "
                f"{sum(v for k, v in per_img.items() if not pi_lo <= k <= pi_hi):,}장", ""]
    md_ += ["## 6. 붙인 객체 종류 (메타데이터 synthesis_class, 학습 라벨은 모두 클래스 0)", ""]
    md_ += tbl("| 종류 | 개수 | 비율 | B안 종류 비율 (참고) |",
               [f"| {ko(c)} ({c}) | {cls_c[c]:,} | {pct(cls_c[c], n_p)} | "
                f"{(f'{100 * plan_b_cls[ko(c)]:.1f}%' if ko(c) in plan_b_cls else '-')} |"
                for c in CLS_ORDER + sorted(set(cls_c) - set(CLS_ORDER)) if cls_c[c]])
    md_ += ["", "## 7. 배경", ""]
    md_ += tbl(f"| 시간대 | {tag} 배경 | 비율 | b1_train 비율 |",
               [f"| {ko(t)} | {t_v0[t]:,} | {pct(t_v0[t], len(items))} | {pct(t_b1[t], sum(t_b1.values()))} |" for t in TIMES if t_v0[t] or t_b1[t]])
    md_ += ["", f"- 날씨: " + ", ".join(f"{ko(w)} {v:,}" for w, v in w_v0.most_common()),
            f"- 그룹(차량+촬영일) {len(groups)}개, 클립 {len(clips):,}개",
            f"- 붙인 객체가 원래 낙하물 박스와 겹친 경우: {ov_total}건", ""]
    if summary:
        smr = summary
        md_ += ["## 8. 메타데이터(dataset_summary.json)와 직접 센 값", ""]
        md_ += tbl("| 항목 | 메타데이터 | 직접 센 값 |", [
            f"| 그림 수 | {smr.get('image_count')} | {len(imgs):,} |",
            f"| 원래 박스 | {smr.get('original_annotations')} | {orig_total:,} (남음 {orig_tol:,}) |",
            f"| 붙인 박스 | {smr.get('synthetic_annotations')} | {n_p:,} |",
            f"| 전체 라벨 줄 | {smr.get('total_annotations')} | {sum(len(it['rows']) for it in items):,} |",
            f"| 장당 붙인 개수 | {smr.get('synthetic_objects_per_image')} | {dict(sorted((str(k), v) for k, v in per_img.items()))} |",
            f"| 종류 | {smr.get('synthetic_class_distribution')} | {dict(cls_c)} |",
            f"| 긴 변 16~32px | {smr.get('preferred_size_objects')} | {long_in:,} |",
            f"| 객체 원본 그림 | {smr.get('unique_foreground_source_images')} | {len(srcs):,} |",
            f"| B안(V1) 비율 적용 | {smr.get('official_v1_corner_ratios_applied')} | (4절 표) |"])
        md_ += [""]
    if qc_summary:
        q = qc_summary
        md_ += ["## 8. 메타데이터(qc_summary.json)와 직접 센 값", ""]
        md_ += tbl("| 항목 | 메타데이터 | 직접 센 값 |", [
            f"| 그림 수 | {q.get('images')} | {len(imgs):,} |",
            f"| 크기 XS/S/M/L | {q.get('actual_sizes')} | { {k: c4[k] for k, _, _ in SIZE4} } |",
            f"| 서로 다른 배경 | {q.get('unique_backgrounds')} | {len(bg_cnt):,} |",
            f"| 원래 박스 보존 | {q.get('original_labels')} ({q.get('original_labels_preserved_count')}개) | {orig_tol:,}/{orig_total:,} |",
            f"| 누출 검사 | {q.get('leakage_check')} | ★2 {'통과' if star['★2'][0] else '실패'} |",
            f"| 외관 처리 | {q.get('appearance_switches')} | - |",
            f"| 배치 방식 | {q.get('perspective_placement')} (calibration_approval {q.get('calibration_approval')}) | - |"])
        md_ += [f"- sha256: image_manifest 의 {'라벨' if meta_other else '그림·라벨'} sha256 과 파일 대조 — 다른 것 {len(sha_bad)}개"
                + (f" (메타데이터는 `{md}` 의 것)" if meta_other else "") if info["sha256_checked"] else
                "- sha256: 메타데이터에 없음", ""]
    md_ += ["## 9. 미리보기", "",
            f"- `preview/` {len(pv_files)}장: 크기 구간마다 1장씩 먼저, 나머지는 시간대 비율대로 그룹·클립을 고르게",
            "- 장마다 위 = 합성 그림 전체(1/2), 파랑 = 원래 박스, 빨강 = 붙인 박스(번호). 아래 = 붙인 객체 확대 (왼쪽 배경 원본, 오른쪽 합성)", ""]
    md_ += ["## 10. 학습 재료", ""]
    if materials:
        md_ += ["```yaml", (out / yaml_fn).read_text(encoding="utf-8").rstrip(), "```", "",
                f"- `{list_fn}` {materials['n']:,}줄 (해시 {materials['list_sha1']}), 합친 학습 목록 {materials['train_combined']['images']:,}장 "
                f"(해시 {materials['train_combined']['sha1']})",
                f"- 그림 = `yolo/images/train/` 의 심볼릭 링크 (원본 `{img_dir}`), 라벨 = `yolo/labels/train/` (클래스 0)"]
        md_ += [f"- {'통과' if ok else '**실패**'}: {m}" for ok, m in cache_res]
    else:
        md_ += ["- 만들지 않음" + (" (★ 실패)" if not star_ok else " (확인 필요 항목이 있음: 보고 나서 --accept-warnings)")]
    (out / f"{tag}_check_report.md").write_text("\n".join(md_) + "\n", encoding="utf-8")

    print(f"\n[저장] {out}/ {tag}_check_report.md, {tag}_check.json, {tag}_images.csv, {tag}_boxes.csv, preview/ ({time.time() - t0:.0f}초)")
    for k, v in star.items():
        print(f"  {k} {'통과' if v[0] else '실패'}: {v[1] if v[0] else ' / '.join(v[2])}")
    for w in warn:
        print(f"  [확인 필요] {w}")
    print("  크기: " + ", ".join(f"{k} {c4[k]:,} ({pct(c4[k], n_p)}, B안 {100 * plan_b.get(k, 0):.1f}%)" for k, _, _ in SIZE4))
    print("  장당 붙인 개수: " + ", ".join(f"{k}개 {v:,}장" for k, v in sorted(per_img.items())))
    print(f"  클래스 0 이 아닌 줄 {sum(cls_fix.values())}개, 해상도가 다른 그림 {len(res_diff)}장")
    if not star_ok:
        sys.exit("[중단] ★ 실패가 있어 학습 재료를 만들지 않았습니다.")
    if warn and not a.accept_warnings:
        print("[멈춤] 확인 필요 항목이 있어 학습 재료를 만들지 않았습니다. 보고서를 본 뒤 --accept-warnings 로 다시 실행하세요.")
        sys.exit(2)
    if materials and not all(ok for ok, _ in cache_res):
        sys.exit(1)
    print(f"[완료] 학습 재료: {out / yaml_fn}")


if __name__ == "__main__":
    main()
