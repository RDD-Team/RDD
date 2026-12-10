#!/usr/bin/env python3
"""18. B2 Zero-DCE 보정본 - 테스트 목록 전체를 팀 스크립트의 ZeroDCE·enhance() 그대로 보정 (venv, python -I)

팀 스크립트: RDD-Team/RDD 커밋 4e433337a8a0 demo/prepare_zero_dce_b2.py (B2 검증 평가 때 쓴 것). 프로젝트 밖에 받은 파일을
importlib 로 불러와(sha256 확인) 그 안의 load_model·ZeroDCE·enhance·comparison_sheet 를 그대로 씀
  - 가중치: load_model(<--weights-root>, device) -> <weights-root>/weights/zero_dce_epoch99.pth (공식 Epoch99.pth, 스크립트가 sha256 확인,
    weights_only=True). 파일이 없으면 이 스크립트는 받지 않고 중단 (미리 curl 로 받고 sha256sum 확인)
  - 이미지마다 Image.open().convert("RGB") -> enhance() (리사이즈 없음, /255, 모델, clamp, ×255 반올림, uint8)
    -> <--out>/<원본 파일 이름>.png (PIL 기본 PNG 저장 = 팀 스크립트의 corrected.save 와 같음)
  - 한 장씩 보정 (배치로 묶지 않음 = 팀 스크립트와 같은 수치). 읽기·PNG 쓰기만 프로세스 여러 개
  - 먼저 미리보기: 테스트 낙하물 이미지 3장(밤·일몰(없으면 일출)·낮, 이름순 첫 장) -> comparison_sheet() ->
    <--preview-dir>/zero_dce_before_after.png (+ 3장 원본·보정 PNG). 이어서 바로 전체 보정
  - .png.part 에 쓴 뒤 이름 바꿈. 다시 실행하면 이미 다 된 것(PNG 로 열리고 크기가 원본과 같은 것)은 건너뜀
  - 목록은 splits/test.txt 안에 있어야 함. work/yolo·splits·meta·runs 에는 쓰지 않음. 검출 모델은 쓰지 않음

사용 (새 터미널: cd <프로젝트 폴더>; unset PYTHONPATH):
  .venv/bin/python -I train/18_zerodce_test.py --code <받은 prepare_zero_dce_b2.py> --code-sha256 <sha256>
결과: work/b2_test_zerodce/*.png, work/b2_test_zerodce_info.json, work/reports/b2_test_zerodce_preview/
07 (내일): python train/07_eval.py --list work/yolo/test.txt --allow-test --image-root work/b2_test_zerodce --name b2_test
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))  # common.py
from common import default_work, read_list, sha1_of_list  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

WEIGHT_SHA256 = "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path: str):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def save_png(arr, out_path: str):
    tmp = out_path + ".part"
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, out_path)
    return out_path


def done_ok(out_path: str, size) -> bool:
    try:
        with Image.open(out_path) as im:
            return im.format == "PNG" and im.size == size
    except (OSError, ValueError):
        return False


def full_ok(args):
    """보정본을 끝까지 읽어 봄 (잘린 PNG 찾기) -> (경로, 문제 없으면 None)"""
    out_path, size = args
    try:
        with Image.open(out_path) as im:
            if im.format != "PNG" or im.size != tuple(size):
                return out_path, "형식·크기 다름"
            im.load()
        return out_path, None
    except FileNotFoundError:
        return out_path, "없음"
    except (OSError, ValueError, SyntaxError) as e:
        return out_path, f"읽기 실패 {type(e).__name__}"


def png_wh(path: str):
    with Image.open(path) as im:
        return im.size


def gpu_apps() -> list[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        return ["nvidia-smi 실행 실패"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--list", default=None, help="보정할 목록 (기본 work/yolo/test.txt)")
    ap.add_argument("--out", default=None, help="출력 폴더 (기본 work/b2_test_zerodce)")
    ap.add_argument("--preview-dir", default=None, help="기본 work/reports/b2_test_zerodce_preview")
    ap.add_argument("--info", default=None, help="기록 (기본 work/b2_test_zerodce_info.json)")
    ap.add_argument("--code", required=True, help="받은 prepare_zero_dce_b2.py (프로젝트 밖)")
    ap.add_argument("--code-sha256", required=True)
    ap.add_argument("--weights-root", default=None, help="<여기>/weights/zero_dce_epoch99.pth (기본 work/zero_dce)")
    ap.add_argument("--workers", type=int, default=6, help="읽기·쓰기 프로세스 수 (각각)")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--allow-non-test", action="store_true", help="splits/test.txt 밖 이미지도 허용 (가짜 데이터 시험용)")
    a = ap.parse_args()
    t_start = time.time()
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    list_path = Path(a.list).expanduser().resolve() if a.list else work / "yolo" / "test.txt"
    out = Path(a.out).expanduser().resolve() if a.out else work / "b2_test_zerodce"
    pv_dir = Path(a.preview_dir).expanduser().resolve() if a.preview_dir else work / "reports" / "b2_test_zerodce_preview"
    info_path = Path(a.info).expanduser().resolve() if a.info else work / "b2_test_zerodce_info.json"
    wroot = Path(a.weights_root).expanduser().resolve() if a.weights_root else work / "zero_dce"
    code = Path(a.code).expanduser().resolve()
    for p in (out, pv_dir, info_path):
        for bad in ("yolo", "splits", "meta", "runs"):
            if (work / bad) in p.parents or p == work / bad:
                sys.exit(f"[중단] 출력 경로가 work/{bad} 안입니다: {p}")

    # 1) 코드·가중치 확인 ----------------------------------------------------------------------
    if not code.is_file():
        sys.exit(f"[중단] 팀 스크립트가 없습니다: {code}")
    code_sha = sha256_of(code)
    if code_sha != a.code_sha256:
        sys.exit(f"[중단] 팀 스크립트 sha256 {code_sha} != {a.code_sha256}")
    wpath = wroot / "weights" / "zero_dce_epoch99.pth"
    if not wpath.is_file():
        sys.exit(f"[중단] 가중치가 없습니다: {wpath} (curl 로 받고 sha256sum 확인 후 다시)")
    w_sha = sha256_of(wpath)
    if w_sha != WEIGHT_SHA256:
        sys.exit(f"[중단] 가중치 sha256 {w_sha} 가 공식 값 {WEIGHT_SHA256} 과 다릅니다")

    # 2) 목록 -------------------------------------------------------------------------------
    lines = read_list(list_path)
    names = [os.path.basename(x) for x in lines]
    if len(set(names)) != len(names):
        sys.exit("[중단] 목록에 같은 파일명이 있습니다")
    stems = [os.path.splitext(n)[0] for n in names]
    if len(set(stems)) != len(stems):
        sys.exit("[중단] 확장자만 다른 같은 이름이 있습니다 (보정본 이름이 겹침)")
    if not a.allow_non_test:
        T = set(read_list(work / "splits" / "test.txt"))
        bad = [n for n in names if n not in T]
        if bad:
            sys.exit(f"[중단] 테스트 분할이 아닌 이미지 {len(bad)}장 (예: {bad[:2]})")
    paths = []
    for ln in lines:
        p = os.path.realpath(ln)
        if not os.path.isfile(p):
            sys.exit(f"[중단] 원본이 없습니다: {ln}")
        paths.append(p)
    print(f"목록 {list_path} {len(names):,}장 (해시 {sha1_of_list(names)}), 출력 {out}")
    gpu0 = gpu_apps()
    print(f"GPU 연산 프로세스: {gpu0 or '없음'}")

    # 3) 팀 스크립트 불러오기 (import·정의만 실행됨, main 은 __main__ 일 때만) ------------------------------
    spec = importlib.util.spec_from_file_location("rdd_prepare_zero_dce_b2", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.WEIGHT_SHA256 != WEIGHT_SHA256:
        sys.exit("[중단] 팀 스크립트의 WEIGHT_SHA256 이 예상과 다릅니다")

    # 프로세스는 CUDA 를 켜기 전에 fork
    ctx = mp.get_context("fork")
    readers = ctx.Pool(a.workers)
    writers = ctx.Pool(a.workers)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mod.load_model(wroot, device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Zero-DCE: {device} ({gpu_name}), torch {torch.__version__}")

    # 4) 미리보기 3장 ---------------------------------------------------------------------------
    lab_dir = work / "yolo" / "labels" / "test"

    def is_debris(n):
        f = lab_dir / (os.path.splitext(n)[0] + ".txt")
        return f.exists() and f.stat().st_size > 0

    def time_of(n):
        parts = os.path.splitext(n)[0].rsplit("_", 2)
        return parts[1] if len(parts) == 3 else ""

    order = sorted(range(len(names)), key=lambda i: names[i])
    pick = []
    for want in (("Night",), ("Sunset", "Sunrise"), ("Day",)):
        for t in want:
            i = next((i for i in order if time_of(names[i]) == t and is_debris(names[i]) and i not in pick), None)
            if i is not None:
                pick.append(i)
                break
    for i in order:  # 모자라면 아무 낙하물 이미지로
        if len(pick) >= 3:
            break
        if i not in pick and is_debris(names[i]):
            pick.append(i)
    for i in order:
        if len(pick) >= 3:
            break
        if i not in pick:
            pick.append(i)
    pv_dir.mkdir(parents=True, exist_ok=True)
    pairs, pv_rows = [], []
    t0 = time.time()
    for i in pick[:3]:
        with Image.open(paths[i]) as original:
            original = original.convert("RGB")
        corrected = mod.enhance(original, model, device)
        stem = os.path.splitext(names[i])[0]
        shutil.copy2(paths[i], pv_dir / f"{stem}_original{os.path.splitext(paths[i])[1]}")
        corrected.save(pv_dir / f"{stem}_zerodce.png")
        pairs.append((original, corrected))
        o, c = np.asarray(original, np.float32), np.asarray(corrected, np.float32)
        pv_rows.append({"image": names[i], "time": time_of(names[i]), "mean_before": round(float(o.mean()), 1),
                        "mean_after": round(float(c.mean()), 1)})
    sheet = pv_dir / "zero_dce_before_after.png"
    mod.comparison_sheet(pairs).save(sheet)
    print(f"[미리보기] {sheet} ({time.time() - t0:.1f}초): "
          + ", ".join(f"{r['time']} 평균 밝기 {r['mean_before']}→{r['mean_after']}" for r in pv_rows))
    if a.preview_only:
        readers.terminate()
        writers.terminate()
        return

    # 5) 전체 보정 ------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    stale = [e.name for e in os.scandir(out) if e.name.endswith(".part")]
    for s in stale:
        os.remove(out / s)
    want_names = {os.path.splitext(n)[0] + ".png" for n in names}
    extra = [e.name for e in os.scandir(out) if e.name not in want_names]
    if extra:
        sys.exit(f"[중단] 출력 폴더에 목록에 없는 파일 {len(extra)}개 (예: {extra[:3]})")
    outs = [str(out / (os.path.splitext(n)[0] + ".png")) for n in names]
    todo, skipped = [], 0
    for i, op in enumerate(outs):
        if os.path.exists(op) and done_ok(op, png_wh(paths[i])):
            skipped += 1
        else:
            todo.append(i)
    free_gb = shutil.disk_usage(out).free / 1e9
    need_gb = len(todo) * 1.6e-3 + 20
    print(f"보정할 것 {len(todo):,}장 (이미 된 것 {skipped:,}장), 남은 디스크 {free_gb:.0f}GB (필요 약 {need_gb:.0f}GB)")
    if free_gb < need_gb:
        sys.exit("[중단] 디스크가 모자랍니다")
    t1 = time.time()
    # 읽기·쓰기 모두 미리 걸어 두는 개수를 묶어 둠 (12/4: imap 은 끝없이 미리 읽어 26GB 까지 쌓여 OOM)
    window = 4 * a.workers
    src = iter(todo)
    reading = collections.deque()

    def fill():
        while len(reading) < window:
            j = next(src, None)
            if j is None:
                return
            reading.append((j, readers.apply_async(load_rgb, (paths[j],))))

    fill()
    pending = collections.deque()
    n_done = 0
    while reading:
        i, r = reading.popleft()
        arr = r.get()
        fill()
        corrected = mod.enhance(Image.fromarray(arr), model, device)
        pending.append(writers.apply_async(save_png, (np.asarray(corrected), outs[i])))
        while len(pending) > window:
            pending.popleft().get()
        n_done += 1
        if n_done % 2000 == 0 or n_done == len(todo):
            el = time.time() - t1
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(f"  {n_done:,}/{len(todo):,}장 ({n_done / el:.1f}장/초, 남은 시간 약 {(len(todo) - n_done) / max(n_done / el, 1e-6) / 60:.0f}분, "
                  f"최대 메모리 {rss_gb:.1f}GB)", flush=True)
    while pending:
        pending.popleft().get()
    writers.close()
    writers.join()
    sec = time.time() - t1

    # 6) 확인 (모든 보정본을 끝까지 읽음, 원본 크기와 같은지)·기록 -----------------------------------------------
    t2 = time.time()
    sizes = readers.map(png_wh, paths, chunksize=64)
    missing, wrong = [], []
    for op, why in readers.imap_unordered(full_ok, list(zip(outs, sizes)), chunksize=16):
        if why == "없음":
            missing.append(op)
        elif why:
            wrong.append(op)
    readers.close()
    readers.join()
    for op in wrong:  # 깨진 것은 지움 -> 다시 실행하면 그 장들만 다시 만듦
        os.remove(op)
    print(f"확인: 보정본 {len(outs):,}장을 끝까지 읽음 ({(time.time() - t2) / 60:.1f}분)")
    left_part = [e.name for e in os.scandir(out) if e.name.endswith(".part")]
    n_png = sum(1 for e in os.scandir(out) if e.name.endswith(".png"))
    info = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "list": str(list_path), "list_images": len(names),
        "list_sha1": sha1_of_list(names), "out": str(out), "png_in_out": n_png, "made_now": len(todo), "skipped": skipped,
        "missing": len(missing), "broken_or_size_mismatch_removed": len(wrong), "part_left": len(left_part),
        "verified": "all outputs fully decoded, PNG, same size as original",
        "code": {"repo": "https://github.com/RDD-Team/RDD", "commit": "4e433337a8a0237f1f0c002c0c6cf467c5695000",
                 "file": "demo/prepare_zero_dce_b2.py", "local": str(code), "sha256": code_sha},
        "weights": {"path": str(wpath), "sha256": w_sha, "url": mod.WEIGHT_URL},
        "method": "team enhance(): no resize, /255, ZeroDCE, clamp(0,1)*255 round uint8, PIL PNG default save, batch 1",
        "device": str(device), "gpu": gpu_name, "gpu_apps_at_start": gpu0, "torch": torch.__version__,
        "seconds": round(sec, 1), "max_rss_gb_main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), "images_per_sec": round(len(todo) / sec, 2) if sec > 0 and todo else None,
        "preview": {"sheet": str(sheet), "images": pv_rows},
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[보정본] 목록 {len(names):,}장 / 폴더 PNG {n_png:,}장 (이번에 {len(todo):,}장, {sec / 60:.1f}분), "
          f"빠짐 {len(missing)}, 깨짐·크기 다름 {len(wrong)}(지움), .part {len(left_part)} → {info_path}")
    if missing or wrong or left_part or n_png != len(names):
        sys.exit("[실패] 보정본이 목록과 맞지 않습니다 (같은 명령을 다시 실행하면 빠진·지운 것만 다시 만듦)")
    print(f"[완료] 전체 {time.time() - t_start:.0f}초")


if __name__ == "__main__":
    main()
