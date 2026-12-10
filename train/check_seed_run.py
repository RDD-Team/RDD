#!/usr/bin/env python3
"""seed 반복 학습용 run 확인 - 기존(seed 0) run 과 같은 설정으로 seed 만 바꿔 학습하는지 (venv, -I 로 실행, 읽기만. --out 만 씀)

단계 (--stage):
  cmd     기존 run 의 experiment.json 에서 06 인자를 만들어 한 줄에 하나씩 출력 (seed·run 이름만 바꿈).
          기존 run 이 끝나지 않았거나(--extra 등) 그대로 옮길 수 없는 값이 있으면 종료 2
  caches  기존 run 의 data yaml 이 쓰는 Ultralytics 라벨 캐시(학습·검증)가 지금 목록과 해시가 같은지
          (같으면 Ultralytics 가 읽기만 함. 다르거나 없으면 학습 때 기존 캐시 파일을 다시 쓰게 되므로 종료 3)
  start   학습과 함께 띄워 둠: 새 run 의 args.yaml 과 experiment.json(status running) 이 생기기를 기다렸다가 기존 run 과 대조.
          다르면 --kill 일 때 그 run 이름의 06 프로세스에 SIGINT (06 이 status=interrupted 로 남기고 멈춤). 결과는 --out JSON
  final   학습이 끝난 뒤: status done, epoch 수(results.csv·epoch_times), batch, best.pt, 그리고 start 와 같은 대조
대조: args.yaml 은 seed·name·save_dir 만 달라야 함. experiment.json 은 data yaml(경로·sha1)·사전학습(경로·sha1)·학습/검증 목록 해시와 장수·
      imgsz·epochs·batch_used·fraction·workers·device·patience·split·extra·exp·환경(python·ultralytics·torch·cuda·GPU·host)이 같아야 함
종료 코드: 0 같음, 2 사용 오류·기존 run 이상, 3 다름, 4 학습이 시작 전에 끝남·프로세스 없음, 5 기다리다 시간 초과
사용:
  .venv/bin/python -I train/check_seed_run.py --stage cmd --ref work/runs/b1_yolo26s_img1280_e50 --name b1_s1_yolo26s_img1280_e50 --seed 1
  .venv/bin/python -I train/check_seed_run.py --stage final --run work/runs/b1_s1_yolo26s_img1280_e50 --ref work/runs/b1_yolo26s_img1280_e50 --seed 1
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


ARGS_ALLOWED = {"seed", "name", "save_dir"}  # args.yaml 에서 달라도 되는 키
SAME_TOP = ("exp", "trial", "model", "model_path", "imgsz", "epochs", "fraction", "workers", "device", "patience", "split",
            "extra", "data_yaml", "data_yaml_sha1", "test_sha1_fixed")
SAME_START = ("batch_used", "n_train_used", "n_val", "model_sha1")  # on_train_start 에 채워짐
SAME_LIST = ("spec", "images", "sha1")
SAME_ENV = ("python", "ultralytics", "torch", "cuda", "gpu", "host")


def now() -> str:
    return dt.datetime.now().strftime("%m/%d %H:%M:%S")


def load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_yaml(p: Path) -> dict:
    """args.yaml 을 Ultralytics 가 쓴 그대로 읽음 (ultralytics 8.4 의 YAML 클래스, venv 에 PyYAML 은 없음)"""
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.utils import YAML
    return dict(YAML.load(str(p)) or {})


def results_rows(run: Path) -> list[dict]:
    try:
        with open(run / "results.csv", encoding="utf-8", newline="") as f:
            return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    except FileNotFoundError:
        return []


def compare(new: Path, ref: Path, seed: int, need_start: bool) -> tuple[bool, list[str]]:
    """(같은지, 설명 줄들). need_start=True 면 on_train_start 에 채워지는 값까지 대조"""
    lines, ok = [], True

    def chk(what, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"  [{'OK' if good else '다름'}] {what}" + (f": {detail}" if detail != "" else ""))

    a0, a1 = load_yaml(ref / "args.yaml"), load_yaml(new / "args.yaml")
    diff = sorted(k for k in set(a0) | set(a1) if a0.get(k, "<없음>") != a1.get(k, "<없음>"))
    other = [k for k in diff if k not in ARGS_ALLOWED]
    chk("args.yaml: seed·name·save_dir 말고 같음", not other,
        {k: (a0.get(k, "<없음>"), a1.get(k, "<없음>")) for k in other} if other else
        f"다른 키 {diff} (args.yaml {len(a1)}개 키)")
    chk(f"args.yaml seed = {seed}", a1.get("seed") == seed, f"{a0.get('seed')} -> {a1.get('seed')}")
    chk("args.yaml name = run 폴더 이름", a1.get("name") == new.name, a1.get("name"))

    e0, e1 = load_json(ref / "experiment.json"), load_json(new / "experiment.json")
    chk(f"experiment.json seed = {seed}", e1.get("seed") == seed, f"{e0.get('seed')} -> {e1.get('seed')}")
    keys = SAME_TOP + (SAME_START if need_start else ())
    bad = {k: (e0.get(k), e1.get(k)) for k in keys if e0.get(k) != e1.get(k)}
    chk("experiment.json 설정 같음 (" + "·".join(keys) + ")", not bad, bad if bad else
        f"batch {e1.get('batch_used')} · 학습 {e1.get('n_train_used')}장 · 검증 {e1.get('n_val')}장 · 사전학습 sha1 {e1.get('model_sha1')}")
    for lk in ("train_list", "val_list"):
        l0, l1 = e0.get(lk) or {}, e1.get(lk) or {}
        bad = {k: (l0.get(k), l1.get(k)) for k in SAME_LIST if l0.get(k) != l1.get(k)}
        chk(f"{lk} 같음 (목록 파일·장수·해시)", not bad, bad if bad else f"{l1.get('images')}장 해시 {l1.get('sha1')}")
    v0, v1 = e0.get("env") or {}, e1.get("env") or {}
    bad = {k: (v0.get(k), v1.get(k)) for k in SAME_ENV if v0.get(k) != v1.get(k)}
    chk("환경 같음 (" + "·".join(SAME_ENV) + ")", not bad, bad if bad else
        f"python {v1.get('python')} · ultralytics {v1.get('ultralytics')} · torch {v1.get('torch')} · cuda {v1.get('cuda')} · "
        f"{v1.get('gpu')} · {v1.get('host')}")
    y0, y1 = (e0.get("yolo_info") or {}).get("sha1"), (e1.get("yolo_info") or {}).get("sha1")
    lines.append(f"  [참고] yolo_info.json sha1 {y0} -> {y1}" + ("" if y0 == y1 else " (학습에는 안 쓰이는 기록 파일)"))
    return ok, lines


def find_train_pids(name: str) -> list[int]:
    """cmdline 에 06_train.py 와 '--name <name>' 이 든 내 프로세스 중 맨 위 것 (데이터로더 자식은 같은 cmdline 이라 뺌)"""
    hits, ppid = [], {}
    me = os.getuid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != me:
                continue
            argv = (d / "cmdline").read_bytes().split(b"\0")
            argv = [x.decode(errors="replace") for x in argv if x]
            if not any(x.endswith("06_train.py") for x in argv):
                continue
            if not any(argv[i] == "--name" and argv[i + 1] == name for i in range(len(argv) - 1)):
                continue
            pid = int(d.name)
            ppid[pid] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            hits.append(pid)
        except (OSError, ValueError, IndexError):
            continue
    return [p for p in hits if ppid.get(p) not in hits]


def stage_cmd(a) -> int:
    ref = Path(a.ref)
    e = load_json(ref / "experiment.json")
    errs = []
    if e.get("status") != "done" or e.get("trial"):
        errs.append(f"기존 run 이 끝난 본 학습이 아닙니다 (status {e.get('status')}, trial {e.get('trial')})")
    if e.get("extra"):
        errs.append(f"기존 run 에 --extra 가 있습니다: {e.get('extra')} (이 스크립트는 옮기지 않음)")
    b = e.get("batch_used")
    if not isinstance(b, int) or b < 1:
        errs.append(f"기존 run 의 batch_used 가 정수가 아닙니다: {b}")
    elif e.get("batch_requested") != b:
        print(f"[알림] 기존 run 은 batch {e.get('batch_requested')} 를 요청해 {b} 로 학습함 -> --batch {b} 로 고정", file=sys.stderr)
    if e.get("patience") != 0 or e.get("split") != "val":
        errs.append(f"기존 run 의 patience/split 이 06 고정값과 다릅니다: {e.get('patience')} / {e.get('split')}")
    if not (ref / "args.yaml").is_file():
        errs.append(f"{ref / 'args.yaml'} 가 없습니다")
    if errs:
        print("[중단] " + "\n  ".join(errs), file=sys.stderr)
        return 2
    args = ["train/06_train.py", "--data", e["data_yaml"], "--exp", e["exp"], "--model", e["model"],
            "--imgsz", str(e["imgsz"]), "--epochs", str(e["epochs"]), "--batch", str(b), "--workers", str(e["workers"]),
            "--device", str(e["device"]), "--seed", str(a.seed), "--fraction", repr(float(e["fraction"])), "--name", a.name]
    print("\n".join(args))
    return 0


def stage_caches(a) -> int:
    """기존 run 의 data yaml 이 가리키는 학습·검증 목록의 Ultralytics 라벨 캐시가 지금 목록과 해시가 같은지 (12 cache_checks 와 같은 식)"""
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    spec = importlib.util.spec_from_file_location("check12", HERE.parent / "data" / "12_check_synth.py")
    m12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m12)
    spec6 = importlib.util.spec_from_file_location("train06", HERE / "06_train.py")
    m06 = importlib.util.module_from_spec(spec6)
    spec6.loader.exec_module(m06)
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, get_hash, img2label_paths, load_dataset_cache_file

    e = load_json(Path(a.ref) / "experiment.json")
    data = check_det_dataset(e["data_yaml"])
    ok = True
    for what in ("train", "val"):
        im = sorted(x.replace("/", os.sep) for x in m06.list_images(data[what]) if x.rpartition(".")[-1].lower() in IMG_FORMATS)
        lb = img2label_paths(im)
        cache = Path(lb[0]).parent.with_suffix(".cache")
        try:
            c = load_dataset_cache_file(cache)
            same = c.get("version") == DATASET_CACHE_VERSION and c.get("hash") == get_hash(lb + im + [m12.SCAN_ARGS])
        except Exception:  # noqa: BLE001 - 없거나 못 읽음
            same = False
        ok &= same
        print(f"  [{'OK' if same else '다름'}] {what} {len(im):,}장 캐시 {cache}: "
              + ("지금 목록과 해시가 같음 -> Ultralytics 가 읽기만 함" if same else
                 "해시가 다르거나 없음 -> 학습하면 Ultralytics 가 이 파일을 다시 씀"))
    return 0 if ok else 3


def write_out(out: str | None, rec: dict):
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def stage_start(a) -> int:
    new, ref = Path(a.run), Path(a.ref)
    t0, seen_proc = time.time(), False
    rec = {"run": str(new), "ref": str(ref), "seed": a.seed, "started_check": now(), "ok": None}
    print(f"[{now()}] [시작 확인] {new.name}: args.yaml·experiment.json 을 기다림 (최대 {a.wait}초)", flush=True)
    while True:
        e1 = load_json(new / "experiment.json")
        st = e1.get("status")
        if (new / "args.yaml").is_file() and st in ("running", "done") and e1.get("batch_used") is not None:
            ok, lines = compare(new, ref, a.seed, need_start=True)
            print(f"[{now()}] [시작 확인] {new.name} vs {ref.name}:\n" + "\n".join(lines), flush=True)
            rec.update(ok=ok, lines=lines, finished_check=now())
            if not ok:
                pids = find_train_pids(new.name) if a.kill else []
                for p in pids:
                    try:
                        os.kill(p, signal.SIGINT)
                    except OSError:
                        pass
                rec["killed"] = pids
                print(f"[{now()}] [시작 확인] 다름 -> " + (f"학습 프로세스 {pids} 에 SIGINT 를 보냄" if pids else
                                                       "멈출 학습 프로세스를 못 찾음 (--kill 이 없거나 이미 끝남)"), flush=True)
            else:
                print(f"[{now()}] [시작 확인] OK - seed 말고 같은 설정으로 학습 중", flush=True)
            write_out(a.out, rec)
            return 0 if ok else 3
        if st in ("failed", "interrupted", "done"):
            rec.update(ok=None, note=f"학습이 시작 확인 전에 끝남 (status {st})")
            print(f"[{now()}] [시작 확인] {rec['note']}", flush=True)
            write_out(a.out, rec)
            return 4
        alive = bool(find_train_pids(new.name))
        seen_proc |= alive
        if not alive and (seen_proc or time.time() - t0 > 180):
            rec.update(ok=None, note="학습 프로세스가 없음 (시작하지 못했거나 이미 끝남)")
            print(f"[{now()}] [시작 확인] {rec['note']}", flush=True)
            write_out(a.out, rec)
            return 4
        if time.time() - t0 > a.wait:
            rec.update(ok=None, note=f"{a.wait}초 안에 학습이 시작되지 않음")
            print(f"[{now()}] [시작 확인] [경고] {rec['note']}", flush=True)
            write_out(a.out, rec)
            return 5
        time.sleep(a.poll)


def stage_final(a) -> int:
    new, ref = Path(a.run), Path(a.ref)
    e0, e1 = load_json(ref / "experiment.json"), load_json(new / "experiment.json")
    rows = results_rows(new)
    ep = e1.get("epochs")
    lines, ok = [], True

    def chk(what, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"  [{'OK' if good else '다름'}] {what}" + (f": {detail}" if detail != "" else ""))

    chk("status done", e1.get("status") == "done", e1.get("status"))
    last = int(float(rows[-1]["epoch"])) if rows else 0
    chk(f"epoch {ep} 까지 기록 (results.csv·epoch_times)",
        ep is not None and last == ep and len(rows) == ep and len(e1.get("epoch_times") or []) == ep,
        f"results.csv 끝 epoch {last}, {len(rows)}줄, epoch_times {len(e1.get('epoch_times') or [])}")
    if a.expect_epochs:
        chk(f"epochs = {a.expect_epochs}", ep == int(a.expect_epochs), ep)
    if a.expect_batch:
        chk(f"batch_used = {a.expect_batch}", e1.get("batch_used") == int(a.expect_batch), e1.get("batch_used"))
    chk("best.pt 있음", (new / "weights" / "best.pt").is_file(), "")
    c_ok, c_lines = compare(new, ref, a.seed, need_start=True)
    ok &= c_ok
    lines += c_lines

    def best(rows_):
        k = "metrics/mAP50-95(B)"
        if not rows_ or k not in rows_[0]:
            return "-"
        r = max(rows_, key=lambda x: float(x[k]))
        return f"{int(float(r['epoch']))} epoch (mAP50-95 {float(r[k]):.4f})"

    for nm, e, rr in ((ref.name, e0, results_rows(ref)), (new.name, e1, rows)):
        m = e.get("metrics") or {}
        lines.append(f"  [기록] {nm}: seed {e.get('seed')} · {e.get('started')} ~ {e.get('finished')} ({e.get('hours')}시간) · "
                     f"best {best(rr)} · val_monitor best.pt mAP50 {m.get('metrics/mAP50(B)')} · mAP50-95 {m.get('metrics/mAP50-95(B)')} · "
                     f"Recall {m.get('metrics/recall(B)')} · Precision {m.get('metrics/precision(B)')}")
    print(f"[{now()}] [끝 확인] {new.name} vs {ref.name}:\n" + "\n".join(lines), flush=True)
    write_out(a.out, {"run": str(new), "ref": str(ref), "seed": a.seed, "ok": ok, "lines": lines, "checked": now()})
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("cmd", "caches", "start", "final"))
    ap.add_argument("--ref", required=True, help="기존(seed 0) run 폴더")
    ap.add_argument("--run", default=None, help="새 run 폴더 (start·final)")
    ap.add_argument("--name", default=None, help="새 run 이름 (cmd)")
    ap.add_argument("--seed", type=int, default=None, help="새 run 의 seed (cmd·start·final)")
    ap.add_argument("--wait", type=int, default=1800, help="start: 학습 시작을 기다리는 최대 초")
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--kill", action="store_true", help="start: 다르면 그 run 의 06 프로세스에 SIGINT")
    ap.add_argument("--expect-epochs", default="", help="final: epochs 가 이 값이어야 함 (빈 값이면 안 봄)")
    ap.add_argument("--expect-batch", default="", help="final: batch_used 가 이 값이어야 함 (빈 값이면 안 봄)")
    ap.add_argument("--out", default=None, help="start·final 결과 JSON")
    a = ap.parse_args()
    if not (Path(a.ref) / "experiment.json").is_file():
        print(f"[오류] {a.ref}/experiment.json 이 없습니다", file=sys.stderr)
        sys.exit(2)
    if a.stage == "cmd":
        if not a.name or a.seed is None:
            sys.exit("[오류] cmd 는 --name 과 --seed 가 필요합니다")
        sys.exit(stage_cmd(a))
    if a.stage == "caches":
        sys.exit(stage_caches(a))
    if not a.run or a.seed is None:
        sys.exit("[오류] start·final 은 --run 과 --seed 가 필요합니다")
    sys.exit(stage_start(a) if a.stage == "start" else stage_final(a))


if __name__ == "__main__":
    main()
