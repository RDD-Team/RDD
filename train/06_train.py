#!/usr/bin/env python3
"""06. YOLO 학습 (Ultralytics) - 실험 설정·시간·결과를 run 폴더의 experiment.json 에 남김

venv 에서만 실행 (~/.local 에 옛 ultralytics 8.2.69 가 있어서 venv 밖 python3 로는 YOLO26 을 못 읽음):
  unset PYTHONPATH; source .venv/bin/activate
  python train/06_train.py --trial                  시험 학습: 1 epoch, 학습 목록의 10%로 전체 epoch 시간 추정
  python train/06_train.py --epochs 100 --batch 6   본 학습 (tmux 안에서. batch 는 시험 학습에서 정해진 정수로 고정)
주요 옵션 (기본값):
  --data work/yolo/data_b1.yaml  --exp b1  --model yolo26s.pt  --imgsz 1280  --batch 0.7
  --workers 8  --device 0  --seed 0  --fraction (시험 0.1 / 본 학습 1.0)  --name (자동)
  --extra k=v ...  Ultralytics 인자 추가 (예: --extra cache=disk mosaic=0.5). 전용 옵션·고정값과 겹치는 인자는 막음
  batch: 정수 = 배치 크기, 0~1 = GPU 메모리 비율로 AutoBatch, -1 = AutoBatch 기본(60%)
고정:
  split=val    학습 중 검증은 data yaml 의 val 목록으로만 (test 로 바뀌면 best.pt 를 테스트셋으로 고르게 됨)
  patience=0   early stopping 끔 (B1·B3·제안 모두 같은 epoch)
  학습 목록에 테스트·검증 이미지가, 검증 목록에 테스트 이미지가 있으면 학습 전에 중단
결과:
  work/runs/<name>/  Ultralytics 결과(weights/best.pt, results.csv, args.yaml ...) + experiment.json
  사전학습 가중치는 이름만 주면(yolo26s.pt) work/weights/ 에 받음
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))  # common.py
from common import default_work, read_list, sha1_of_list  # noqa: E402

IMG_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
# 전용 옵션이 있거나 실험 조건이라 --extra 로 바꾸면 안 되는 Ultralytics 인자
FIXED = {"data", "split", "epochs", "time", "imgsz", "project", "name", "exist_ok", "model", "fraction",
         "batch", "patience", "device", "workers", "seed", "resume"}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def parse_value(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def parse_batch(s: str):
    try:
        b = float(s)
    except ValueError:
        b = None
    if b == -1:
        return -1
    if b is not None and 0 < b < 1:
        return b
    if b is not None and b >= 1 and b.is_integer():
        return int(b)
    raise argparse.ArgumentTypeError("정수(배치 크기), 0~1 사이 소수(GPU 메모리 비율), -1(AutoBatch) 중 하나")


def file_sha1(path, n: int = 12) -> str | None:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:n]
    except OSError:
        return None


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def check_env():
    """venv 안인지, ultralytics 8.4 이상인지 확인하고 ultralytics 모듈을 돌려줌"""
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # Ultralytics 가 스스로 pip 설치하지 않게 (pip 는 venv 에서 직접)
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        sys.exit(f"[오류] venv 밖의 파이썬입니다 ({sys.executable}). ~/.local 의 옛 ultralytics 가 잡힙니다.\n"
                 "       unset PYTHONPATH; source .venv/bin/activate 후 python train/06_train.py ... 로 실행하세요.")
    if "ros" in os.environ.get("PYTHONPATH", "").lower():
        print("[주의] PYTHONPATH 에 ROS 경로가 있습니다. 학습 터미널에서는 unset PYTHONPATH 후 activate 를 권장합니다.")
    try:
        import ultralytics
    except ImportError:
        sys.exit("[오류] ultralytics 를 못 찾았습니다. venv 안에서 pip install ultralytics")
    try:
        ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:2])
    except ValueError:
        ver = (0, 0)
    if ver < (8, 4):
        sys.exit(f"[오류] ultralytics {ultralytics.__version__} ({Path(ultralytics.__file__).parent}): YOLO26 은 8.4 이상 필요")
    return ultralytics


def resolve_model(model: str, work: Path) -> str:
    """있는 파일이면 그 경로, 'yolo26s.pt' 처럼 이름만 주면 work/weights/ 아래 (없으면 Ultralytics 가 거기에 받음)"""
    p = Path(model).expanduser()
    if p.exists():
        return str(p.resolve())
    if len(p.parts) == 1 and p.suffix == ".pt":
        (work / "weights").mkdir(parents=True, exist_ok=True)
        return str(work / "weights" / p.name)
    return model  # yolo26s.yaml (처음부터 학습) 등


def list_images(spec) -> list[str]:
    """data yaml 의 train/val 값(목록 txt, 폴더, 이미지 또는 그 리스트) -> 이미지 경로 (Ultralytics 와 같은 규칙)"""
    out = []
    for s in spec if isinstance(spec, (list, tuple)) else [spec]:
        p = Path(s)
        if p.is_dir():
            out += [f for f in glob.glob(str(p / "**" / "*.*"), recursive=True) if f.lower().endswith(IMG_SUFFIXES)]
        elif p.is_file() and p.suffix.lower() in IMG_SUFFIXES:
            out.append(str(p))
        elif p.is_file():
            parent = str(p.parent) + os.sep
            for x in p.read_text(encoding="utf-8").strip().splitlines():
                x = x.strip()
                if x:
                    out.append(x.replace("./", parent, 1) if x.startswith("./") else x)
        else:
            sys.exit(f"[오류] 목록이 없습니다: {p}")
    return out


def leak_check(sp_dir: Path, train_imgs: list[str], val_imgs: list[str]):
    """이미지 이름으로 분할 기록과 대조. 어기면 학습 전에 중단"""
    tr = [os.path.basename(p) for p in train_imgs]
    va = [os.path.basename(p) for p in val_imgs]
    test = set(read_list(sp_dir / "test.txt")) if (sp_dir / "test.txt").exists() else None
    val = set(read_list(sp_dir / "val.txt")) if (sp_dir / "val.txt").exists() else None
    errs = []
    if not tr or not va:
        errs.append(f"학습 목록 {len(tr)}장, 검증 목록 {len(va)}장 (비어 있으면 학습할 수 없음)")
    if test is None:
        print(f"[주의] {sp_dir}/test.txt 가 없어 테스트 누출 검사를 못 했습니다.")
    else:
        for what, names in (("학습", tr), ("검증", va)):
            bad = [n for n in names if n in test]
            if bad:
                errs.append(f"{what} 목록에 테스트 이미지 {len(bad):,}장: {bad[:3]}")
    if val is not None:
        bad = [n for n in tr if n in val]
        if bad:
            errs.append(f"학습 목록에 검증 분할 이미지 {len(bad):,}장: {bad[:3]}")
    miss = [p for p in train_imgs + val_imgs if not os.path.exists(p)]
    if miss:
        errs.append(f"없는(또는 링크가 깨진) 이미지 {len(miss):,}장: {miss[:2]} (05_make_yolo.py 를 다시 실행)")
    if errs:
        sys.exit("[중단] 학습 전 검사에서 걸렸습니다. 학습하지 않았습니다.\n  " + "\n  ".join(errs))
    if len(set(tr)) != len(tr):
        print(f"[주의] 학습 목록에 같은 이름이 {len(tr) - len(set(tr)):,}장 겹칩니다.")
    print(f"[누출 검사] 통과: 학습 {len(tr):,}장·검증 {len(va):,}장이 테스트"
          f"{'' if test is not None else '(검사 못 함)'}와 안 겹치고, 학습 목록에 검증 분할 이미지 없음")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--data", default=None, help="data yaml (기본: work/yolo/data_b1.yaml)")
    ap.add_argument("--exp", default="b1", help="실험 이름 (b1, b2, b3, prop ...). run 이름과 기록에 들어감")
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=None, help="본 학습에서는 꼭 지정 (--trial 은 1)")
    ap.add_argument("--batch", type=parse_batch, default=0.7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=None, help="학습 목록 중 쓸 비율 (기본: 시험 0.1, 본 학습 1.0)")
    ap.add_argument("--name", default=None, help="run 폴더 이름 (기본: 자동, 같은 이름이 있으면 뒤에 숫자)")
    ap.add_argument("--trial", action="store_true", help="시험 학습: 1 epoch, 전체 epoch 시간 추정")
    ap.add_argument("--extra", nargs="*", default=[], metavar="k=v", help="Ultralytics 인자 추가")
    args = ap.parse_args()

    if args.trial:
        if args.epochs not in (None, 1):
            print("[알림] --trial 은 1 epoch 입니다 (--epochs 무시).")
        epochs = 1
        fraction = args.fraction if args.fraction is not None else 0.1
    else:
        if args.epochs is None:
            sys.exit("[오류] 본 학습은 --epochs 를 정해 주세요. 먼저 --trial 로 epoch당 시간을 재 보세요.")
        epochs = args.epochs
        fraction = args.fraction if args.fraction is not None else 1.0
    if not 0 < fraction <= 1:
        sys.exit("[오류] --fraction 은 0 초과 1 이하")
    extra = {}
    for kv in args.extra:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            sys.exit(f"[오류] --extra 는 k=v 형식: {kv}")
        if k in FIXED:
            sys.exit(f"[오류] --extra {k} 는 쓸 수 없습니다 (전용 옵션이 있거나 실험 조건이라 고정).")
        extra[k] = parse_value(v)

    work = Path(os.path.abspath(Path(args.work).expanduser()))
    data_yaml = Path(os.path.abspath(Path(args.data).expanduser())) if args.data else work / "yolo" / "data_b1.yaml"
    print(f"작업 폴더: {work}")
    if not data_yaml.exists():
        sys.exit(f"[오류] {data_yaml} 가 없습니다. 05_make_yolo.py 를 먼저 실행하세요.")

    ultralytics = check_env()
    import torch
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    if args.device != "cpu" and not torch.cuda.is_available():
        sys.exit("[오류] CUDA 를 쓸 수 없습니다 (nvidia-smi 확인). CPU 로 돌리려면 --device cpu")

    # 목록 확인: Ultralytics 와 같은 방식으로 yaml 경로를 풀어서 실제로 학습할 이미지를 검사 -----------------
    data = check_det_dataset(str(data_yaml))
    train_imgs, val_imgs = list_images(data["train"]), list_images(data["val"])
    sp_dir = work / "splits"
    leak_check(sp_dir, train_imgs, val_imgs)
    tr_names = sorted(os.path.basename(p) for p in train_imgs)
    va_names = sorted(os.path.basename(p) for p in val_imgs)

    model_path = resolve_model(args.model, work)
    stem = Path(args.model).stem
    if args.name:
        name = args.name
    elif args.trial:
        name = f"trial_{args.exp}_{stem}_img{args.imgsz}"
    else:
        name = f"{args.exp}_{stem}_img{args.imgsz}_e{epochs}"
    kw = dict(data=str(data_yaml), epochs=epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
              device=args.device, seed=args.seed, fraction=fraction, patience=0, split="val",
              project=str(work / "runs"), name=name, exist_ok=False, **extra)

    b1_info = load_json(sp_dir / "b1_subset.json")
    yolo_info = data_yaml.parent / "yolo_info.json"
    rec = {
        "exp": args.exp, "trial": args.trial, "status": "starting", "created": now(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "model": args.model, "model_path": model_path, "model_sha1": None,
        "imgsz": args.imgsz, "epochs": epochs, "batch_requested": args.batch, "batch_used": None,
        "fraction": fraction, "workers": args.workers, "device": args.device, "seed": args.seed,
        "patience": 0, "split": "val", "extra": extra,
        "data_yaml": str(data_yaml), "data_yaml_sha1": file_sha1(data_yaml),
        "train_list": {"spec": data["train"], "images": len(tr_names), "sha1": sha1_of_list(tr_names)},
        "val_list": {"spec": data["val"], "images": len(va_names), "sha1": sha1_of_list(va_names)},
        "test_sha1_fixed": load_json(sp_dir / "split_info.json").get("test_sha1"),
        "yolo_info": {"file": str(yolo_info), "sha1": file_sha1(yolo_info)},
        "env": {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "host": platform.node()},
        "ultralytics_args": kw,
        "epoch_times": [],
    }
    for key, ln in (("train_list", "b1_train"), ("val_list", "val_monitor")):
        h = (b1_info.get(ln) or {}).get("sha1")
        if h:  # 03 목록과 같은 이미지 집합인지 (B1이면 같아야 함)
            rec[key][f"same_as_03_{ln}"] = rec[key]["sha1"] == h

    print(f"[설정] exp={args.exp} model={model_path} imgsz={args.imgsz} epochs={epochs} batch={args.batch} "
          f"fraction={fraction} workers={args.workers} seed={args.seed} (patience=0, split=val)"
          + (f" extra={extra}" if extra else ""))
    print(f"[목록] 학습 {len(tr_names):,}장 (해시 {rec['train_list']['sha1']}) / 검증 {len(va_names):,}장 "
          f"(해시 {rec['val_list']['sha1']}) / 고정 테스트 해시 {rec['test_sha1_fixed']}")

    # 기록: 학습이 시작되면 run 폴더에 experiment.json 을 쓰고 epoch마다 갱신 ------------------------------
    state = {"path": None, "t0": time.time(), "t_ep": None, "t_tr": None}

    def save():
        if state["path"]:
            tmp = state["path"].with_name("experiment.json.tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            os.replace(tmp, state["path"])

    def on_pretrain_routine_start(tr):
        save_dir = Path(tr.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        state["path"] = save_dir / "experiment.json"
        rec.update(status="setup", save_dir=str(save_dir))
        save()

    def on_train_start(tr):
        rec.update(status="running", started=now(), setup_s=round(time.time() - state["t0"], 1),
                   batch_used=int(tr.batch_size), n_train_used=len(tr.train_loader.dataset),
                   n_val=len(tr.test_loader.dataset) if getattr(tr, "test_loader", None) else None,
                   model_sha1=file_sha1(model_path))
        save()

    def on_train_epoch_start(tr):
        state["t_ep"] = time.time()

    def on_train_epoch_end(tr):
        state["t_tr"] = time.time()

    def on_fit_epoch_end(tr):
        if state["t_ep"] is None or state["t_tr"] is None:  # 끝난 뒤 best.pt 검증(final_eval)도 이 콜백을 부름
            return
        ep = {"epoch": tr.epoch + 1, "train_s": round(state["t_tr"] - state["t_ep"], 1),
              "val_s": round(time.time() - state["t_tr"], 1)}
        if torch.cuda.is_available():
            ep["gpu_mem_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        for k, v in (getattr(tr, "metrics", None) or {}).items():
            if k.startswith("metrics/"):
                ep[k.split("/", 1)[1]] = round(float(v), 4)
        rec["epoch_times"].append(ep)
        rec["batch_used"] = int(tr.batch_size)  # 첫 epoch 에 메모리가 모자라면 Ultralytics 가 줄임
        state["t_ep"] = state["t_tr"] = None
        save()

    model = YOLO(model_path)
    for fn in (on_pretrain_routine_start, on_train_start, on_train_epoch_start, on_train_epoch_end, on_fit_epoch_end):
        model.add_callback(fn.__name__, fn)
    try:
        res = model.train(**kw)
    except KeyboardInterrupt:
        rec.update(status="interrupted", finished=now())
        save()
        raise
    except BaseException as e:
        rec.update(status="failed", finished=now(), error=repr(e)[:1000])
        save()
        raise

    trainer = model.trainer
    metrics = getattr(res, "results_dict", None) or dict(getattr(trainer, "metrics", None) or {})
    rec.update(status="done", finished=now(), hours=round((time.time() - state["t0"]) / 3600, 3),
               metrics={k: round(float(v), 5) for k, v in metrics.items()},
               best=str(Path(trainer.save_dir) / "weights" / "best.pt"))
    if args.trial and rec["epoch_times"]:
        e = rec["epoch_times"][0]
        used = rec.get("n_train_used") or 0
        frac = used / len(tr_names) if tr_names and used else fraction
        full = e["train_s"] / frac + e["val_s"]
        rec["estimate"] = {"fraction_effective": round(frac, 4), "full_epoch_min": round(full / 60, 1),
                           "hours_for_epochs": {str(n): round(full * n / 3600, 1) for n in (30, 50, 100)}}
    save()

    print(f"\n[끝] {trainer.save_dir}")
    print("  지표 (검증 목록, best.pt): " + ", ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in rec["metrics"].items()))
    print(f"  batch: 요청 {args.batch} -> 실제 {rec['batch_used']}, epoch 시간 {rec['epoch_times']}")
    if "estimate" in rec:
        est = rec["estimate"]
        h = est["hours_for_epochs"]
        print(f"\n[시험 학습] 학습 {used:,}/{len(tr_names):,}장 (실제 비율 {est['fraction_effective']:.3f}): "
              f"학습 {e['train_s']:.0f}초 + 검증 {e['val_s']:.0f}초 (첫 epoch 이라 준비 시간이 조금 섞임)")
        print(f"  전체 목록 1 epoch 예상 ≈ {est['full_epoch_min']}분 -> 30 epoch {h['30']}시간, "
              f"50 epoch {h['50']}시간, 100 epoch {h['100']}시간")
        print(f"  본 학습은 batch 를 정수로 고정 (B1·B3·제안 같게): "
              f"python train/06_train.py --epochs N --batch {rec['batch_used']}")
    print(f"  기록: {state['path']}")


if __name__ == "__main__":
    main()
