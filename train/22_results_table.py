#!/usr/bin/env python3
"""22. 결과표·그림 (발표·전달용) - 모델마다 run 여러 개(seed)를 받아 seed별 값과 평균으로 표와 그림을 만든다

- 입력: work/reports/eval_<exp>_<split>/ (07 결과: gt_det.npz, predictions.npz, metrics.csv, eval_info.json). 읽기만 함
- 13 의 load_eval·score_set·paired_ci·judgments 를 그대로 써서 다시 채점 (CPU, 모델은 다시 안 돌림)
  run 마다 다시 채점한 검출 배열·전체/S/M/L 값이 07 의 gt_det.npz·metrics.csv 와 같은지 먼저 확인 (다르면 중단)
- 모델 값 = run 값의 평균 (run 이 2개 이상이면 표준편차도). run 이 1개면 13 의 값과 같음
- B1 대비 소형 Recall 차이 95% 구간: 차량+촬영일 그룹을 짝지어 부트스트랩 (13 과 같은 시드 키).
  run 이 여럿이면 정답마다 '찾은 run 의 비율'(평균 검출)로 같은 부트스트랩을 함 → run 1개면 13 과 같은 구간
- 판정 ①②③ 은 13 과 같은 규칙 (평균 값, 반올림 안 함, '경계' = 반올림 기준과 정확한 기준 사이)
- 표: 검증 전체 / 테스트 전체 / 테스트에서 --exclude-group 을 뺀 것. 각각 csv·md·png
- 그림: 테스트 소형 Recall 막대 + B1 대비 짝 구간(오차 막대 = B1 + [하한, 상한]) + B1 기준선·목표선(B1 + 5%p)

사용 (venv, CPU만, 몇 분):
  unset PYTHONPATH; .venv/bin/python -I -B train/22_results_table.py --out share/results_1206 \\
      --crosscheck work/reports/compare3_val_b1_all_v2 work/reports/compare3_test_b1_all_v2
  run 여러 개 (12/8): --model "B1=b1,b1_s1" --model "Proposal v1=proposal_v1,proposal_v1_s1" ... (--model 을 하나라도 주면 기본 목록 대신 씀)
  같은 PC 기준 (12/8): --pc-base lab=b1 --pc-base home=b1_home → run 이 1개인 모델은 그 run 을 학습한 PC(experiment.json host)의
      B1 run 하나(기준 모델의 run 중 하나여야 함)를 기준으로 ΔS Recall·구간·판정 ①②③. run 이 여럿인 모델은 기준 모델 평균 대비.
      표에 'B1 ref' 열(어느 기준인지)이 생기고, 그림의 오차 막대는 각 모델 기준값 + Δ 에 그림. 주지 않으면 12/6 과 같음
  --crosscheck-seeds <seeds_ 폴더…> (12/8): 20 결과(seeds.json)의 두 모델 평균값·평균 차이·구간·평균 판정이 이 계산과 같은지 대조
  --note-ko: md 에 넣을 한국어 주석 (PNG 는 --note 영어)
결과: <out>/tables/results_{val,test,test_wo_<그룹>}.{csv,md,png}, tables/results_runs.csv, figures/test_small_recall.png, results_info.json
--out 은 work/·raw/ 밖이어야 함 (다른 세션이 work/ 전체 지문을 비교하는 중)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # GPU 안 씀

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))  # common.py
from common import default_work, write_csv  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("cmp13", "13_compare_runs.py")  # 13 의 채점·구간·판정을 그대로 씀
E = C.E
KEYS = [k for k, _ in C.ROWS]  # all, S, XS, S16, M, L
DEFAULT_MODELS = [
    ("B1", ["b1"]),
    ("B2 (Zero-DCE)", ["b2"]),
    ("B3 (image downscale)", ["b3"]),
    ("Pilot v0", ["pilot_v0"]),
    ("Proposal v1", ["proposal_v1"]),
    ("Abl. no color matching", ["abl_no_color_matching"]),
    ("Abl. no blur", ["abl_no_gaussian_blur"]),
    ("Abl. no sensor noise", ["abl_no_sensor_noise"]),
    ("Proposal v1 (home rerun)", ["proposal_v1_home"]),
    ("v2 (brightness match)", ["v2"]),
]
DEFAULT_NOTE = "B1 and Proposal v1: single run (seed 0), to be replaced by multi-seed mean on 12/8"
NOT_EVAL_WHY = {"b2": "Zero-DCE enhanced images exist for the test split only"}
PLACE = {"x-B650M-K": "lab", "seunghun-pc": "home"}
SPLIT_EN = {"val": "Validation split", "test": "Test split"}
SPLIT_KO = {"val": "검증", "test": "테스트"}
VERDICT_EN = {"통과": "Pass", "미달": "Fail", "경계": "Borderline"}
# 색 (dataviz 기본 팔레트: 계열 1 파랑, 글자·축은 text 토큰, 판정 칸은 status 색의 옅은 바탕 + 글자)
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES1, BASE_BAR = "#257de0", "#9c9c9c"
CELL_BG = {"Pass": "#dcf2df", "Fail": "#fadcdc", "Borderline": "#fdefc8", "base": "#f2f2f2", "na": "#f2f2f2"}
HEAD_BG = "#eceff3"


def fnum(v, nd=3) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def fpp(v, nd=1) -> str:
    """비율 차이 -> %p 문자열 (− 는 유니코드 빼기)"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    s = f"{v * 100:+.{nd}f}"
    return s.replace("-", "−")


def parse_models(specs: list[str] | None) -> list[tuple[str, list[str]]]:
    if not specs:
        return [(lab, list(ex)) for lab, ex in DEFAULT_MODELS]
    out = []
    for s in specs:
        lab, sep, rest = s.rpartition("=")
        exps = [e.strip() for e in rest.split(",") if e.strip()]
        if not sep or not lab.strip() or not exps:
            sys.exit(f"[오류] --model 은 \"이름=exp1,exp2\" 형식이어야 합니다: {s!r}")
        out.append((lab.strip(), exps))
    labs = [m[0] for m in out]
    if len(set(labs)) != len(labs):
        sys.exit(f"[오류] --model 이름이 겹칩니다: {labs}")
    return out


def outside_data_dirs(out: Path, work: Path):
    for d in (work, PROJ / "raw"):
        try:
            out.relative_to(d.resolve())
        except ValueError:
            continue
        sys.exit(f"[중단] --out {out} 이 {d} 안입니다. 결과는 work/·raw/ 밖(예: share/)에 씁니다.")


def run_info(ev: dict) -> dict:
    """eval_info.json 의 모델 경로 -> run 폴더의 experiment.json (seed, PC)"""
    info = ev["info"]
    model = info.get("model") or ""
    exp_json = Path(model).parent.parent / "experiment.json" if model else None
    d = {"eval": ev["name"], "model": model, "model_sha1": info.get("model_sha1", ""), "run_dir": "", "seed": "",
         "host": "", "gpu": "", "place": "?", "image_root": info.get("image_root") or ""}
    if exp_json and exp_json.exists():
        try:
            j = json.loads(exp_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            j = {}
        env = j.get("env", {}) or {}
        d.update({"run_dir": str(exp_json.parent), "seed": j.get("seed", ""), "host": env.get("host", ""),
                  "gpu": env.get("gpu", "")})
        d["place"] = PLACE.get(d["host"], d["host"] or "?")
    return d


def runs_desc(infos: list[dict]) -> str:
    """[lab s0, lab s1, home s2] -> 'lab s0,s1 · home s2' (run 이 여럿이면 앞에 개수)"""
    by = {}
    for i in infos:
        by.setdefault(i["place"], []).append(f"s{i['seed']}" if i["seed"] != "" else "s?")
    s = " · ".join(f"{p} {','.join(v)}" for p, v in by.items())
    return s if len(infos) == 1 else f"{len(infos)} runs: {s}"


def same_gt(g, g0) -> bool:
    return (g["names"].tolist() == g0["names"].tolist() and np.array_equal(g["g_img"], g0["g_img"])
            and np.array_equal(g["g_xyxy"], g0["g_xyxy"]) and np.array_equal(g["g_size"], g0["g_size"])
            and np.array_equal(g["g_cls"], g0["g_cls"]) and g["group"].tolist() == g0["group"].tolist())


def check_vs_metrics(name: str, ev: dict, R0: dict, det0_new: np.ndarray):
    """13 L285-298 과 같은 대조: 다시 채점한 det·전체/S/M/L 지표 = 07 결과"""
    det0 = ev["g"]["det"].astype(bool)
    if not np.array_equal(det0_new, det0):
        sys.exit(f"[중단] {name}: 다시 채점한 검출 배열이 07 의 gt_det.npz 와 다릅니다 ({int((det0_new != det0).sum())}개).")
    for key, mk in (("all", ("all", "all")), ("S", ("size", "S")), ("M", ("size", "M")), ("L", ("size", "L"))):
        m, r = ev["metrics"].get(mk), R0[key]
        if m is None and r["n_gt"] == 0:
            continue
        if m is None:
            sys.exit(f"[중단] {name} metrics.csv 에 {mk} 가 없습니다.")
        for k in ("n_gt", "ap50", "ap50_95", "recall", "recall_lo", "recall_hi", "precision"):
            if not (abs(float(r[k]) - m[k]) <= 1e-9 or (math.isnan(float(r[k])) and math.isnan(m[k]))):
                sys.exit(f"[중단] {name} {mk} {k}: 다시 채점 {r[k]} vs metrics.csv {m[k]}")


def parse_pc_base(specs: list[str] | None) -> dict:
    out = {}
    for s in specs or []:
        place, sep, exp = s.partition("=")
        if not sep or not place.strip() or not exp.strip():
            sys.exit(f"[오류] --pc-base 는 \"PC=exp\" 형식이어야 합니다 (예: lab=b1): {s!r}")
        out[place.strip()] = exp.strip()
    return out


def mean_sd(vals: list[float]) -> tuple[float, float]:
    v = np.asarray(vals, np.float64)
    if np.isnan(v).any():
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) >= 2 else float("nan"))


# --------------------------------------------------------------------------
# 한 분할 채점
# --------------------------------------------------------------------------
def score_split(split: str, models, rep: Path, tau: float, a) -> dict:
    present, missing = [], []
    for lab, exps in models:
        names = [f"{e}_{split}" for e in exps]
        have = [(rep / f"eval_{n}").is_dir() for n in names]
        if all(have):
            present.append((lab, names))
        elif not any(have):
            missing.append(lab)
        else:
            sys.exit(f"[중단] {split}: '{lab}' 의 run 중 일부만 평가가 있습니다 "
                     f"(없음: {[n for n, h in zip(names, have) if not h]}). 평균을 섞지 않으려고 멈춥니다.")
    base_lab = a.base
    if base_lab not in [p[0] for p in present]:
        sys.exit(f"[중단] {split}: 기준 모델 '{base_lab}' 의 평가가 없습니다.")
    all_names = list(dict.fromkeys(n for _lab, ns in present for n in ns))
    EV = {n: C.load_eval(rep, n) for n in all_names}
    g0 = EV[all_names[0]]["g"]
    for n in all_names:
        g = EV[n]["g"]
        if not same_gt(g, g0):
            sys.exit(f"[중단] {n} 의 이미지·정답이 {all_names[0]} 와 다릅니다.")
        if abs(float(g["conf"]) - tau) > 1e-12:
            sys.exit(f"[중단] {n} 의 신뢰도 {float(g['conf'])} 가 eval_config.json {tau} 와 다릅니다.")
        sp = EV[n]["info"].get("split", "val")
        if sp != split:
            sys.exit(f"[중단] {n} 의 분할이 {sp} 입니다 ({split} 이어야 함).")
    gx = g0["g_xyxy"].astype(np.float32)
    area = (gx[:, 2] - gx[:, 0]) * (gx[:, 3] - gx[:, 1])
    gs = g0["g_size"]
    g_size4 = np.where((gs == 0) & (area < C.XS_AREA), 0, np.where(gs == 0, 1, np.where(gs == 1, 2, 3))).astype(np.int8)
    G = {"g_img": g0["g_img"].astype(np.int64), "g_xyxy": g0["g_xyxy"], "g_size": gs, "g_size4": g_size4,
         "g_cls": g0["g_cls"], "group": g0["group"]}
    n_img = len(g0["names"])
    sets = [(split, f"{SPLIT_EN[split]}", np.ones(n_img, bool), "", split)]
    if split == "test" and a.exclude_group:
        keep = G["group"] != a.exclude_group
        if keep.all():
            print(f"[알림] 그룹 {a.exclude_group} 이 테스트 목록에 없어 '제외' 표는 만들지 않습니다.")
        else:  # 시드 키 접두어는 13 과 같게 ("wo:<그룹>:")
            sets.append((f"test_wo_{a.exclude_group}", f"Test split without group {a.exclude_group}", keep,
                         f"wo:{a.exclude_group}:", "wo"))

    RUN = {n: run_info(EV[n]) for n in all_names}
    out = {"split": split, "present": present, "missing": missing, "sets": [], "runs": RUN, "EV_info": {
        n: {"model_sha1": EV[n]["info"].get("model_sha1"), "names_sha1": EV[n]["info"].get("names_sha1"),
            "created": EV[n]["info"].get("created"), "image_root": EV[n]["info"].get("image_root")} for n in all_names}}
    for sk, title, keep, prefix, c3key in sets:
        R, DET = {}, {}
        S = None
        for n in all_names:
            S = C.subset(G, EV[n], keep)
            R[n], DET[n] = C.score_set(S, tau, a.boot, prefix)
            if sk == split:
                check_vs_metrics(n, EV[n], R[n], DET[n])
        grp = S["group"][S["g_img"]]
        meta = {"n_img": S["n_img"], "n_gt": len(S["g_img"]), "n_groups": len(np.unique(grp)),
                "n_gt_by": {k: int(C.row_mask(S, k).sum()) for k in KEYS}}
        # 모델 평균
        M = {}
        for lab, names in present:
            agg = {}
            for k in KEYS:
                agg[k] = {}
                for m in ("recall", "ap50", "precision", "ap50_95"):
                    mu, sd = mean_sd([R[n][k][m] for n in names])
                    agg[k][m], agg[k][m + "_sd"] = mu, sd
            M[lab] = {"names": names, "agg": agg, "det": np.mean([DET[n].astype(np.float64) for n in names], axis=0)}
        base = M[base_lab]
        n_base = len(base["names"])
        for lab, names in present:
            mm = M[lab]
            mm["d"], mm["J"] = {}, None
            # 기준: 기본은 기준 모델(B1) 평균. --pc-base 가 있고 run 이 1개면 같은 PC 의 B1 run 하나 (12/8)
            ref = {"kind": "mean", "names": list(base["names"]), "agg": base["agg"], "det": base["det"],
                   "label": f"{base_lab} mean ({n_base} runs)" if n_base >= 2 else base_lab, "short": "mean" if n_base >= 2 else ""}
            if a.pc_base and lab != base_lab and len(names) == 1:
                place = RUN[names[0]]["place"]
                bexp = a.pc_base.get(place)
                if bexp is None:
                    sys.exit(f"[중단] {split}: '{lab}' 의 run 은 PC '{place}' 에서 학습했는데 --pc-base 에 그 PC 가 없습니다.")
                bn = f"{bexp}_{split}"
                if bn not in base["names"]:
                    sys.exit(f"[중단] {split}: --pc-base {place}={bexp} 의 평가 {bn} 가 기준 모델 '{base_lab}' 의 run 이 아닙니다.")
                bi = RUN[bn]
                if bi["place"] != place:
                    sys.exit(f"[중단] {split}: {bn} 은 PC '{bi['place']}' run 입니다 (--pc-base {place}={bexp}).")
                ref = {"kind": "run", "names": [bn], "agg": {k: {m: R[bn][k][m] for m in ("recall", "ap50", "precision", "ap50_95")}
                                                             for k in KEYS},
                       "det": np.mean([DET[bn].astype(np.float64)], axis=0),
                       "label": f"{base_lab} {place} s{bi['seed']}", "short": f"{place} s{bi['seed']}"}
            mm["ref"] = ref
            if lab == base_lab:
                continue
            for k in KEYS:
                lo, hi, kk = C.paired_ci(ref["det"], mm["det"], grp, C.row_mask(S, k), C.ci_key(prefix, k), a.boot)
                d = mm["agg"][k]["recall"] - ref["agg"][k]["recall"]
                mm["d"][k] = {"d_recall": d, "lo": lo, "hi": hi, "k": kk,
                              "sig": int(not math.isnan(lo) and (lo > 0 or hi < 0)),
                              "d_ap50": mm["agg"][k]["ap50"] - ref["agg"][k]["ap50"]}
            mm["J"] = C.judgments(ref["agg"], mm["agg"], a)
        out["sets"].append({"key": sk, "title": title, "c3key": c3key, "prefix": prefix, "meta": meta, "R": R, "M": M})
        print(f"[채점] {title}: 이미지 {meta['n_img']:,}장, 정답 {meta['n_gt']:,}개 (소형 {meta['n_gt_by']['S']:,}), "
              f"그룹 {meta['n_groups']}개, 모델 {len(present)}개 (run {len(all_names)}개)")
    print(f"[확인] {split}: run 마다 다시 채점한 검출 배열·전체/S/M/L 지표가 07 metrics.csv 와 같음 ({len(all_names)}개 평가)")
    del EV
    return out


# --------------------------------------------------------------------------
# compare3 와 대조 (run 1개인 모델만)
# --------------------------------------------------------------------------
def crosscheck(dirs: list[Path], results: list[dict], base_lab: str) -> list[dict]:
    reports = []
    for d in dirs:
        js = json.loads((d / "compare3.json").read_text(encoding="utf-8"))
        rows = {}
        with open(d / "compare3.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows[(r["set"], r["row"])] = r
        n_cells, n_j = 0, 0
        for res in results:
            for st in res["sets"]:
                c3 = st["c3key"]
                if c3 not in js["sets"]:
                    continue
                if c3 == "wo" and not js["sets"]["wo"]["title"].startswith(st["key"].replace("test_wo_", "")):
                    continue  # 다른 그룹을 뺀 표
                if c3 != "wo" and c3 != res["split"]:
                    continue
                M = st["M"]
                c3base = js["base"]
                for lab, mm in M.items():
                    if len(mm["names"]) != 1 or mm["names"][0] not in js["evals"]:
                        continue
                    n = mm["names"][0]
                    bnames = mm["ref"]["names"]  # 이 모델의 차이·판정 기준 (기준 모델 평균 또는 같은 PC 의 B1 run 하나)
                    for k in KEYS:
                        row = rows.get((c3, k))
                        if row is None:
                            continue
                        r = st["R"][n][k]
                        for m in ("recall", "recall_lo", "recall_hi", "ap50", "precision"):
                            a_, b_ = float(r[m]), float(row[f"{m}_{n}"])
                            if not (abs(a_ - b_) <= 1e-9 or (math.isnan(a_) and math.isnan(b_))):
                                sys.exit(f"[중단] 대조 {d.name} {c3}/{k} {n} {m}: 22 {a_} vs compare3 {b_}")
                            n_cells += 1
                        if lab != base_lab and len(bnames) == 1 and bnames[0] == c3base:
                            col = f"d_recall_{n}-{c3base}"
                            if col in row:
                                dd = mm["d"][k]
                                for ours, theirs in ((dd["d_recall"], row[col]), (dd["lo"], row[f"d_recall_lo_{n}-{c3base}"]),
                                                     (dd["hi"], row[f"d_recall_hi_{n}-{c3base}"]),
                                                     (dd["d_ap50"], row[f"d_ap50_{n}-{c3base}"])):
                                    if not abs(float(ours) - float(theirs)) <= 1e-9:
                                        sys.exit(f"[중단] 대조 {d.name} {c3}/{k} {n} 차이: 22 {ours} vs compare3 {theirs}")
                                    n_cells += 1
                    jk = f"{c3}:{n}"
                    if lab != base_lab and len(bnames) == 1 and bnames[0] == c3base and jk in js["judgments"]:
                        for ours, theirs in zip(mm["J"], js["judgments"][jk]):
                            if ours["verdict"] != theirs["verdict"] or abs(ours["value"] - theirs["value"]) > 1e-9 \
                                    or abs(ours["thr"] - theirs["thr"]) > 1e-9:
                                sys.exit(f"[중단] 대조 {d.name} {jk} 판정: 22 {ours} vs compare3 {theirs}")
                            n_j += 1
        if n_cells == 0:
            sys.exit(f"[중단] 대조 {d}: 비교한 칸이 없습니다 (평가 이름·기준이 맞는지 확인).")
        reports.append({"dir": str(d), "cells": n_cells, "judgments": n_j})
        print(f"[대조] {d.name}: 값 {n_cells:,}칸 · 판정 {n_j}개 모두 같음")
    return reports


def crosscheck_seeds(dirs: list[Path], results: list[dict], base_lab: str) -> list[dict]:
    """20 결과(seeds.json)와 대조: 두 모델의 평균값, 평균 차이·구간, 평균 판정 (같은 평가 목록인 모델끼리)"""
    reports = []
    for d in dirs:
        js = json.loads((d / "seeds.json").read_text(encoding="utf-8"))
        (lb, eb), (lp, ep) = list(js["models"].items())
        n_cells, n_j = 0, 0
        for res in results:
            for st in res["sets"]:
                c3 = st["c3key"]
                if c3 not in js["sets"]:
                    continue
                if c3 == "wo" and not js["sets"]["wo"]["title"].startswith(st["key"].replace("test_wo_", "")):
                    continue
                if c3 != "wo" and c3 != res["split"]:
                    continue
                M = st["M"]
                lab_of = {tuple(mm["names"]): lab for lab, mm in M.items()}
                b22, p22 = lab_of.get(tuple(eb)), lab_of.get(tuple(ep))
                if b22 is None or p22 is None:
                    continue
                for l20, l22 in ((lb, b22), (lp, p22)):
                    v20 = js["values"][f"{c3}:{l20}"]
                    for k in KEYS:
                        for m in ("recall", "ap50", "precision", "ap50_95"):
                            a_, b_ = float(M[l22]["agg"][k][m]), float(v20[k][m])
                            if not (abs(a_ - b_) <= 1e-12 or (math.isnan(a_) and math.isnan(b_))):
                                sys.exit(f"[중단] 대조 {d.name} {c3}/{k} {l22} 평균 {m}: 22 {a_} vs 20 {b_}")
                            n_cells += 1
                mm = M[p22]
                if b22 == base_lab and mm["ref"]["names"] == M[b22]["names"]:
                    d20 = js["diffs"][f"{c3}:{lp}−{lb} 평균"]
                    for k in KEYS:
                        for m in ("d_recall", "lo", "hi", "d_ap50"):
                            a_, b_ = float(mm["d"][k][m]), float(d20[k][m])
                            if not (abs(a_ - b_) <= 1e-12 or (math.isnan(a_) and math.isnan(b_))):
                                sys.exit(f"[중단] 대조 {d.name} {c3}/{k} {p22}−{b22} {m}: 22 {a_} vs 20 {b_}")
                            n_cells += 1
                    for ours, theirs in zip(mm["J"], js["judgments"][f"{c3}:평균"]):
                        if ours["verdict"] != theirs["verdict"] or abs(ours["value"] - theirs["value"]) > 1e-12 \
                                or abs(ours["thr"] - theirs["thr"]) > 1e-12:
                            sys.exit(f"[중단] 대조 {d.name} {c3} 평균 판정: 22 {ours} vs 20 {theirs}")
                        n_j += 1
        if n_cells == 0:
            sys.exit(f"[중단] 대조 {d}: 비교한 칸이 없습니다 (모델 run 목록이 20 과 같은지 확인).")
        reports.append({"dir": str(d), "cells": n_cells, "judgments": n_j})
        print(f"[대조] {d.name}: 평균값·평균 차이 {n_cells:,}칸 · 평균 판정 {n_j}개 모두 같음")
    return reports


# --------------------------------------------------------------------------
# 표 (csv·md·png)
# --------------------------------------------------------------------------
COLS_EN = ["Model", "Runs", "S Recall", "M Recall", "L Recall", "mAP50", "S AP50", "Precision",
           "ΔS Recall vs B1\n[95% CI] (%p)", "① S Recall\n≥ B1 + 5%p", "② M, L Recall\ndrop ≤ 2%p", "③ S AP50\n≥ B1 + 3%p"]
REF_COL = 8  # --pc-base 일 때 'B1 ref' 열이 들어가는 자리 (Precision 다음)
COLS_EN_REF = COLS_EN[:REF_COL] + ["B1 ref\n(for Δ and ①②③)"] + COLS_EN[REF_COL:]


def cell_val(agg, k, m, n_runs) -> str:
    v = agg[k][m]
    if n_runs >= 2:
        return f"{fnum(v)}±{fnum(agg[k][m + '_sd'])}"
    return fnum(v)


def table_rows(res: dict, st: dict, models, base_lab: str, pc_mode: bool = False) -> list[dict]:
    """모델마다 표 한 줄: 화면용 글자(cells)와 칸 색(kinds), csv 용 숫자(num)"""
    rows = []
    present = dict(res["present"])
    for lab, _exps in models:
        if lab not in present:
            exp0 = _exps[0]
            why = NOT_EVAL_WHY.get(exp0, f"no eval_{exp0}_{res['split']}")
            cells = [lab, "—"] + ["n/a"] * 6 + (["—"] if pc_mode else []) + ["not evaluated", "—", "—", "—"]
            rows.append({"label": lab, "cells": cells, "kinds": ["na"] * len(cells), "num": {"model": lab, "evaluated": 0,
                                                                                            "note": why}, "why": why})
            continue
        mm = st["M"][lab]
        n_runs = len(mm["names"])
        agg = mm["agg"]
        infos = [res["runs"][n] for n in mm["names"]]
        cells = [lab, runs_desc(infos), cell_val(agg, "S", "recall", n_runs), cell_val(agg, "M", "recall", n_runs),
                 cell_val(agg, "L", "recall", n_runs), cell_val(agg, "all", "ap50", n_runs), cell_val(agg, "S", "ap50", n_runs),
                 cell_val(agg, "all", "precision", n_runs)]
        kinds = [""] * 8
        num = {"model": lab, "evaluated": 1, "evals": " ".join(mm["names"]), "n_runs": n_runs, "runs": runs_desc(infos),
               "seeds": " ".join(str(i["seed"]) for i in infos), "places": " ".join(i["place"] for i in infos)}
        for nm, (k, m) in {"s_recall": ("S", "recall"), "m_recall": ("M", "recall"), "l_recall": ("L", "recall"),
                           "map50": ("all", "ap50"), "s_ap50": ("S", "ap50"), "precision": ("all", "precision"),
                           "all_recall": ("all", "recall"), "xs_recall": ("XS", "recall"), "s16_recall": ("S16", "recall"),
                           "map50_95": ("all", "ap50_95")}.items():
            num[nm], num[nm + "_sd"] = agg[k][m], agg[k][m + "_sd"]
        if pc_mode:
            ref = mm["ref"]
            cells.append("—" if lab == base_lab else ref["label"])
            kinds.append("base" if lab == base_lab else "")
            num.update({"base_ref": "" if lab == base_lab else ref["label"],
                        "base_ref_evals": "" if lab == base_lab else " ".join(ref["names"])})
        if lab == base_lab:
            cells += ["— (baseline)", "baseline", "baseline", "baseline"]
            kinds += ["base"] * 4
        else:
            d = mm["d"]["S"]
            cells.append(f"{fpp(d['d_recall'], 2)} [{fpp(d['lo'])}, {fpp(d['hi'])}]" + (" *" if d["sig"] else ""))
            kinds.append("")
            J = mm["J"]
            v1, v2m, v2l, v3 = (VERDICT_EN[j["verdict"]] for j in J)
            cells.append(f"{v1} ({fpp(J[0]['diff'], 2)})")
            kinds.append(v1)
            if v2m == "Pass" and v2l == "Pass":
                v2, t2 = "Pass", "Pass"
            else:
                order = ["Fail", "Borderline", "Pass"]
                v2 = min((v2m, v2l), key=order.index)
                t2 = f"{v2} (M {fpp(J[1]['diff'], 2)}, L {fpp(J[2]['diff'], 2)})"
            cells.append(t2)
            kinds.append(v2)
            cells.append(f"{v3} ({fpp(J[3]['diff'], 2)})")
            kinds.append(v3)
            num.update({"d_s_recall": d["d_recall"], "d_s_recall_lo": d["lo"], "d_s_recall_hi": d["hi"], "d_s_sig": d["sig"],
                        "d_s_groups": d["k"], "d_s_ap50": mm["d"]["S"]["d_ap50"],
                        "goal1": v1, "goal1_value": J[0]["value"], "goal1_thr": J[0]["thr"],
                        "goal2_M": v2m, "goal2_M_value": J[1]["value"], "goal2_M_thr": J[1]["thr"],
                        "goal2_L": v2l, "goal2_L_value": J[2]["value"], "goal2_L_thr": J[2]["thr"],
                        "goal3": v3, "goal3_value": J[3]["value"], "goal3_thr": J[3]["thr"]})
        rows.append({"label": lab, "cells": cells, "kinds": kinds, "num": num})
    return rows


CSV_FIELDS = ["set", "set_title", "n_images", "n_gt", "n_gt_S", "n_groups", "model", "evaluated", "note", "evals", "n_runs",
              "runs", "seeds", "places",
              "s_recall", "s_recall_sd", "m_recall", "m_recall_sd", "l_recall", "l_recall_sd", "map50", "map50_sd",
              "s_ap50", "s_ap50_sd", "precision", "precision_sd", "all_recall", "all_recall_sd", "xs_recall", "xs_recall_sd",
              "s16_recall", "s16_recall_sd", "map50_95", "map50_95_sd",
              "d_s_recall", "d_s_recall_lo", "d_s_recall_hi", "d_s_sig", "d_s_groups", "d_s_ap50",
              "goal1", "goal1_value", "goal1_thr", "goal2_M", "goal2_M_value", "goal2_M_thr", "goal2_L", "goal2_L_value",
              "goal2_L_thr", "goal3", "goal3_value", "goal3_thr"]
CSV_FIELDS_REF = CSV_FIELDS + ["base_ref", "base_ref_evals"]  # --pc-base 일 때 끝에 붙임


def footnotes(res, st, rows, base_lab, a) -> list[str]:
    meta = st["meta"]
    pl = {r["label"]: r["num"].get("places", "").split() for r in rows if r["num"].get("evaluated")}
    home = [lab for lab, v in pl.items() if v and all(x == "home" for x in v)]
    mixed = [lab for lab, v in pl.items() if "home" in v and any(x != "home" for x in v)]
    vs = f"the {base_lab} reference in column 'B1 ref'" if a.pc_base else base_lab
    notes = ["Size by GT box area at 1280×720: S < 32², M 32²–96², L ≥ 96² px. mAP50 = AP50 of the single debris class. "
             f"Recall and Precision at conf {a.tau:g}, IoU ≥ 0.5.",
             f"ΔS Recall: difference vs {vs}; 95% CI by paired bootstrap over vehicle+date groups ({a.boot:,} draws); "
             "* = CI excludes 0.",
             f"Team goals vs {vs}: ① S Recall +{a.small_recall_gain:g}%p or more  ② M and L Recall each drop ≤ "
             f"{a.max_drop:g}%p  ③ S AP50 +{a.small_ap50_gain:g}%p or more. Judged on unrounded values; "
             "Borderline = between the rounded and the exact threshold. Values in ( ) are the differences in %p.",
             "Runs: lab = lab PC (RTX 4060 Ti), home = home PC (RTX 5070 Ti); s = training seed."
             + (f" Trained on the home PC: {', '.join(home)}." if home else "")
             + (f" Lab and home runs mixed: {', '.join(mixed)}." if mixed else "")]
    for r in rows:
        if not r["num"].get("evaluated"):
            notes.append(f"{r['label']}: not evaluated on this split ({r['why']}).")
    if any(r["num"].get("n_runs", 1) >= 2 for r in rows):
        notes.append("Models with several runs: mean ± SD over runs; the CI uses the per-box detection rate averaged over runs.")
    if a.pc_base:
        refs = ref_values(st, base_lab)
        notes.append(f"B1 ref: models with several runs are compared with the {base_lab} mean; single-run models with {base_lab} seed 0 "
                     "trained on the same PC (" + "; ".join(
                         f"{lbl}: S {v['S']['recall']:.3f} · M {v['M']['recall']:.3f} · L {v['L']['recall']:.3f} Recall, "
                         f"S AP50 {v['S']['ap50']:.3f}" for lbl, v in refs if lbl != f"{base_lab} mean ({len(st['M'][base_lab]['names'])} runs)")
                     + ").")
    notes.append(a.note)
    return notes


def ref_values(st: dict, base_lab: str) -> list[tuple[str, dict]]:
    """표에 쓰인 기준들 (이름, 값) — 기준 모델 평균 먼저, 그다음 run 하나짜리 기준 (나온 순서)"""
    seen = {}
    for lab, mm in st["M"].items():
        if lab == base_lab or "ref" not in mm:
            continue
        seen.setdefault(mm["ref"]["label"], mm["ref"]["agg"])
    order = sorted(seen.items(), key=lambda kv: not kv[0].endswith("runs)"))  # 평균 먼저, 나머지는 나온 순서
    return order


def write_table_png(path: Path, title: str, subtitle: str, rows: list[dict], notes: list[str], pc_mode: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    n = len(rows)
    widths = [0.140, 0.095, 0.056, 0.056, 0.056, 0.053, 0.053, 0.058, 0.118, 0.088, 0.140, 0.088]
    cols = COLS_EN
    fig_w = 20.0
    if pc_mode:  # 'B1 ref' 열 + 넓은 Runs 열
        widths = [0.112, 0.128, 0.054, 0.054, 0.054, 0.051, 0.054, 0.056, 0.080, 0.106, 0.076, 0.108, 0.072]
        cols = COLS_EN_REF
        fig_w = 22.5
    row_h = 0.34
    fig_h = 1.05 + row_h * (n + 1.4) + 0.24 * len(notes)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=170, facecolor=SURF)
    top = 1 - 0.80 / fig_h
    bottom = (0.24 * len(notes) + 0.25) / fig_h
    ax = fig.add_axes([0.01, bottom, 0.98, top - bottom])
    ax.axis("off")
    fig.text(0.012, 1 - 0.28 / fig_h, title, ha="left", va="center", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.58 / fig_h, subtitle, ha="left", va="center", fontsize=10.5, color=INK2)
    tb = ax.table(cellText=[r["cells"] for r in rows], colLabels=cols, colWidths=widths, loc="upper center",
                  cellLoc="center", bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.8)
        cell.get_text().set_color(INK)
        if ri == 0:
            cell.set_facecolor(HEAD_BG)
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(9.5)
            continue
        r = rows[ri - 1]
        kind = r["kinds"][ci]
        cell.set_facecolor(CELL_BG.get(kind, SURF))
        if ci == 0:
            cell.get_text().set_ha("left")
            cell._loc = "left"
            cell.PAD = 0.04
            cell.get_text().set_fontweight("bold")
        if kind == "na":
            cell.get_text().set_color(INK2)
    tb[(0, 0)].get_text().set_ha("center")
    for i, t in enumerate(notes):
        fig.text(0.012, (0.24 * (len(notes) - i) - 0.05) / fig_h, t, ha="left", va="center", fontsize=9.2,
                 color=INK if t == notes[-1] else INK2, fontweight="bold" if t == notes[-1] else "normal")
    fig.savefig(path, dpi=170, facecolor=SURF)
    plt.close(fig)


def write_tables(out: Path, res: dict, st: dict, models, base_lab: str, a, stamp: str) -> dict:
    meta = st["meta"]
    pc_mode = bool(a.pc_base)
    rows = table_rows(res, st, models, base_lab, pc_mode)
    notes = footnotes(res, st, rows, base_lab, a)
    stem = f"results_{st['key']}"
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    common = {"set": st["key"], "set_title": st["title"], "n_images": meta["n_img"], "n_gt": meta["n_gt"],
              "n_gt_S": meta["n_gt_by"]["S"], "n_groups": meta["n_groups"]}
    write_csv(tdir / f"{stem}.csv", [{**common, **r["num"]} for r in rows], CSV_FIELDS_REF if pc_mode else CSV_FIELDS)
    subtitle = (f"{meta['n_img']:,} images · {meta['n_gt']:,} GT boxes (S {meta['n_gt_by']['S']:,} · "
                f"M {meta['n_gt_by']['M']:,} · L {meta['n_gt_by']['L']:,}) · {meta['n_groups']} vehicle+date groups · "
                f"conf {a.tau:g} · made {stamp}")
    write_table_png(tdir / f"{stem}.png", st["title"], subtitle, rows, notes, pc_mode)
    # md (한국어 설명 + 같은 표)
    ko_title = {"val": "검증 전체", "test": "테스트 전체"}.get(st["key"], f"테스트 ({a.exclude_group} 제외)")
    md = [f"# 결과표 — {ko_title} ({stamp})", "",
          f"- 이미지 {meta['n_img']:,}장 · 정답 {meta['n_gt']:,}개 (소형 {meta['n_gt_by']['S']:,} · 중형 {meta['n_gt_by']['M']:,} · "
          f"대형 {meta['n_gt_by']['L']:,}) · 차량+촬영일 그룹 {meta['n_groups']}개 · 고정 신뢰도 {a.tau:g}",
          ("- 07 결과(12/5~12/8)를 다시 채점한 값 (모델은 다시 안 돌림). run 마다 07 metrics.csv 와 같은지 확인함" if pc_mode else
           "- 12/5 07 결과를 다시 채점한 값 (모델은 다시 안 돌림). run 마다 07 metrics.csv 와 같은지 확인함"),
          f"- 크기: 원본 1280×720 면적 기준 S < 32², M 32²~96², L ≥ 96². mAP50 = 전체 AP50 (클래스 1개). Precision 은 전체",
          f"- ΔS Recall: {base_lab} 대비 소형 Recall 차이(%p), [95% 구간] 은 차량+촬영일 그룹을 짝지은 부트스트랩 {a.boot:,}번, "
          "* = 구간이 0 을 포함하지 않음",
          f"- 판정 ①②③ ({base_lab} 대비, 반올림 안 한 값): ① 소형 Recall +{a.small_recall_gain:g}%p 이상 · "
          f"② 중형·대형 Recall 감소 {a.max_drop:g}%p 이내(각각) · ③ 소형 AP50 +{a.small_ap50_gain:g}%p 이상. "
          "Borderline(경계) = 반올림 기준과 정확한 기준 사이. 괄호 안은 차이(%p)",
          "- Runs: lab = 연구실 PC(RTX 4060 Ti), home = 집 PC(RTX 5070 Ti), s = 학습 seed. run 이 여럿이면 평균±표준편차"]
    if pc_mode:
        md.append(f"- **B1 ref** (ΔS Recall·판정 ①②③ 의 기준): run 이 여럿인 모델은 {base_lab} 평균, run 이 1개인 모델은 "
                  f"같은 PC 에서 학습한 {base_lab} seed 0 (" + ", ".join(f"{k}={v}" for k, v in a.pc_base.items()) + ")")
    md += [f"- **{t}**" for t in a.note_ko] + [""]
    hdr = [c.replace("\n", " ") for c in (COLS_EN_REF if pc_mode else COLS_EN)]
    md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * 2 + "---:|" * 6 + ("---|" if pc_mode else "") + "---|" * 4]
    for r in rows:
        md.append("| " + " | ".join(c.replace("|", "/") for c in r["cells"]) + " |")
    md += ["", "주석 (PNG 와 같음):", ""] + [f"- {t}" for t in notes] + [""]
    refs = ref_values(st, base_lab) if pc_mode else [(base_lab, st["M"][base_lab]["agg"])]
    for rl, base_agg in refs:
        md += [f"기준값 ({rl}): 소형 Recall {base_agg['S']['recall']:.4f} → ① 기준 {base_agg['S']['recall'] + a.small_recall_gain / 100:.4f}, "
               f"중형 {base_agg['M']['recall']:.4f}·대형 {base_agg['L']['recall']:.4f} → ② 기준 "
               f"{base_agg['M']['recall'] - a.max_drop / 100:.4f}·{base_agg['L']['recall'] - a.max_drop / 100:.4f}, "
               f"소형 AP50 {base_agg['S']['ap50']:.4f} → ③ 기준 {base_agg['S']['ap50'] + a.small_ap50_gain / 100:.4f}"
               if pc_mode else
               f"기준값: {base_lab} 소형 Recall {base_agg['S']['recall']:.4f} → ① 기준 {base_agg['S']['recall'] + a.small_recall_gain / 100:.4f}, "
               f"중형 {base_agg['M']['recall']:.4f}·대형 {base_agg['L']['recall']:.4f} → ② 기준 "
               f"{base_agg['M']['recall'] - a.max_drop / 100:.4f}·{base_agg['L']['recall'] - a.max_drop / 100:.4f}, "
               f"소형 AP50 {base_agg['S']['ap50']:.4f} → ③ 기준 {base_agg['S']['ap50'] + a.small_ap50_gain / 100:.4f}", ""]
    md += [f"값 전체(반올림 안 함, XS·S16 Recall·AP50-95 포함): `{stem}.csv` · run 별 값: `results_runs.csv`"]
    (tdir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"stem": stem, "rows": rows, "notes": notes}


# --------------------------------------------------------------------------
# 그림: 테스트 소형 Recall
# --------------------------------------------------------------------------
def write_figure(path: Path, res: dict, st: dict, models, base_lab: str, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    labs = [lab for lab, _ in models if lab in st["M"]]
    meta = st["meta"]
    base = st["M"][base_lab]["agg"]["S"]["recall"]
    goal = base + a.small_recall_gain / 100
    n = len(labs)
    fig_h = 2.05 + 0.44 * n + 0.62 + (0.25 if a.pc_base else 0)
    fig, ax = plt.subplots(figsize=(11.5, fig_h), dpi=200, facecolor=SURF)
    fig.subplots_adjust(left=0.205, right=0.975, top=1 - 1.05 / fig_h, bottom=(1.32 + (0.25 if a.pc_base else 0)) / fig_h)
    ys = np.arange(n)[::-1]
    xmax = goal
    labels_at = []
    for y, lab in zip(ys, labs):
        mm = st["M"][lab]
        v = mm["agg"]["S"]["recall"]
        is_base = lab == base_lab
        ax.barh(y, v, height=0.46, color=BASE_BAR if is_base else SERIES1, zorder=2)
        right = v
        if not is_base:
            d = mm["d"]["S"]
            rb = mm["ref"]["agg"]["S"]["recall"]  # 이 모델의 기준값 (기본은 B1 평균 = base)
            lo, hi = rb + d["lo"], rb + d["hi"]
            if a.pc_base and mm["ref"]["kind"] == "run":  # 같은 PC 의 B1 run 기준: 그 값에 짧은 회색 눈금
                ax.plot([rb, rb], [y - 0.3, y + 0.3], color=INK2, lw=1.6, zorder=4)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.3, zorder=4, solid_capstyle="butt")
            ax.plot([lo, lo], [y - 0.13, y + 0.13], color=INK, lw=1.3, zorder=4)
            ax.plot([hi, hi], [y - 0.13, y + 0.13], color=INK, lw=1.3, zorder=4)
            right = max(right, hi)
        if len(mm["names"]) >= 2:
            pv = [st["R"][nm]["S"]["recall"] for nm in mm["names"]]
            ax.scatter(pv, [y] * len(pv), s=34, color=INK2, edgecolors=SURF, linewidths=1.4, zorder=5)
            right = max(right, max(pv))
        txt = f"{v:.3f}" if is_base else f"{v:.3f} ({fpp(mm['d']['S']['d_recall'])}%p" + (
            f" vs {mm['ref']['short']})" if a.pc_base and mm["ref"]["short"] else ")")
        labels_at.append((y, txt))
        xmax = max(xmax, right)
    x_lab = xmax + 0.012  # 값은 오른쪽 한 열에 (기준선·목표선과 안 겹치게)
    for y, txt in labels_at:
        ax.text(x_lab, y, txt, va="center", ha="left", fontsize=9.5, color=INK)
    ax.axvline(base, color=INK2, lw=1.2, zorder=3)
    ax.axvline(goal, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=3)
    nb = len(st["M"][base_lab]["names"])
    bname = f"{base_lab} mean" if nb >= 2 else base_lab
    ax.text(base, n - 0.35, f"{bname} {base:.3f}", ha="right", va="bottom", fontsize=9, color=INK2,
            bbox={"facecolor": SURF, "edgecolor": "none", "pad": 1.0})
    ax.text(goal, n - 0.35, f"Goal ①: {bname} + {a.small_recall_gain:g}%p = {goal:.3f}", ha="left", va="bottom", fontsize=9,
            color=INK, bbox={"facecolor": SURF, "edgecolor": "none", "pad": 1.0})
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{lab}" + (f"  (n={len(st['M'][lab]['names'])})" if len(st['M'][lab]['names']) >= 2 else "")
                        for lab in labs], fontsize=10, color=INK)
    ax.set_xlim(0, max(0.5, math.ceil((x_lab + 0.085) * 20) / 20))
    ax.set_ylim(-0.6, n + 0.25)
    ax.set_xlabel("Small-object (S, < 32² px) Recall at conf 0.21", fontsize=10, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, labelsize=9)
    ax.tick_params(axis="y", length=0)
    fig.text(0.012, 1 - 0.32 / fig_h, f"{st['title']}: small-object Recall vs {base_lab}", ha="left", va="center",
             fontsize=14, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.66 / fig_h,
             f"{meta['n_img']:,} images · {meta['n_gt_by']['S']:,} small GT boxes · {meta['n_groups']} vehicle+date groups",
             ha="left", va="center", fontsize=10, color=INK2)
    multi = any(len(st["M"][lab]["names"]) >= 2 for lab in labs)
    if a.pc_base:
        refs = [(lbl, v["S"]["recall"]) for lbl, v in ref_values(st, base_lab) if not lbl.endswith("runs)")]
        fig.text(0.012, 0.75 / fig_h,
                 f"Bars: S Recall{' (mean over runs; dots = runs)' if multi else ''}. Error bars: 95% CI of Δ vs the model's B1 reference "
                 f"(paired bootstrap over vehicle+date groups, {a.boot:,} draws), drawn at reference + Δ.",
                 ha="left", va="center", fontsize=8.6, color=INK2)
        fig.text(0.012, 0.50 / fig_h,
                 f"B1 reference: models with several runs → {bname} {base:.3f}; single-run models → {base_lab} seed 0 from the same PC "
                 "(grey tick: " + ", ".join(f"{lbl} {v:.3f}" for lbl, v in refs) + ").",
                 ha="left", va="center", fontsize=8.6, color=INK2)
    else:
        fig.text(0.012, 0.50 / fig_h,
                 f"Bars: S Recall{' (mean over runs; dots = individual runs)' if multi else ''}. Error bars: 95% CI of the difference "
                 f"vs {base_lab} (paired bootstrap over vehicle+date groups, {a.boot:,} draws), drawn at {base_lab} + Δ.",
                 ha="left", va="center", fontsize=8.6, color=INK2)
    fig.text(0.012, 0.22 / fig_h, a.note, ha="left", va="center", fontsize=8.8, color=INK, fontweight="bold")
    fig.savefig(path, dpi=200, facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--out", default=str(PROJ / "share" / "results_1206"))
    ap.add_argument("--model", action="append", default=None,
                    help='"이름=exp1,exp2" (여러 번). eval 이름은 <exp>_<split>. 주지 않으면 12/6 기본 10모델')
    ap.add_argument("--base", default="B1", help="기준 모델 이름 (--model 의 이름)")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--exclude-group", default="V0F_20201230", help="테스트에서 뺀 표를 따로 만들 그룹 (빈 값이면 안 만듦)")
    ap.add_argument("--figure-set", default="test", help="그림에 쓸 표 (val, test, test_wo_<그룹>)")
    ap.add_argument("--note", default=DEFAULT_NOTE, help="표·그림 아래 주석 (영어)")
    ap.add_argument("--small-recall-gain", type=float, default=5.0)
    ap.add_argument("--small-ap50-gain", type=float, default=3.0)
    ap.add_argument("--max-drop", type=float, default=2.0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--crosscheck", nargs="*", default=[], help="compare3 폴더: run 1개인 모델의 값·차이·판정이 같은지 확인")
    ap.add_argument("--pc-base", action="append", default=None, metavar="PC=EXP",
                    help="run 1개인 모델의 기준을 같은 PC 의 B1 run 하나로 (예: --pc-base lab=b1 --pc-base home=b1_home)")
    ap.add_argument("--crosscheck-seeds", nargs="*", default=[], help="20 결과 폴더(seeds_…): 두 모델 평균값·평균 차이·판정 대조")
    ap.add_argument("--note-ko", action="append", default=[], help="md 에 넣을 한국어 주석 (여러 번)")
    a = ap.parse_args()
    a.pc_base = parse_pc_base(a.pc_base)

    work = Path(os.path.abspath(Path(a.work).expanduser()))
    rep = work / "reports"
    out = Path(os.path.abspath(Path(a.out).expanduser()))
    outside_data_dirs(out, work.resolve())
    models = parse_models(a.model)
    if a.base not in [m[0] for m in models]:
        sys.exit(f"[오류] 기준 모델 '{a.base}' 가 --model 이름에 없습니다.")
    cfg = C.load_json(rep / "eval_config.json")
    a.tau = float(cfg.get("conf", "nan"))
    if math.isnan(a.tau):
        sys.exit(f"[오류] {rep / 'eval_config.json'} 에 conf 가 없습니다.")
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"작업 폴더 {work} (읽기만) / 결과 {out} / 신뢰도 {a.tau} / 기준 {a.base}")
    for lab, exps in models:
        print(f"  {lab}: {', '.join(exps)}")

    results = [score_split(sp, models, rep, a.tau, a) for sp in a.splits]
    cc = crosscheck([Path(os.path.abspath(Path(d).expanduser())) for d in a.crosscheck], results, a.base) if a.crosscheck else []
    if a.crosscheck_seeds:
        cc += crosscheck_seeds([Path(os.path.abspath(Path(d).expanduser())) for d in a.crosscheck_seeds], results, a.base)

    out.mkdir(parents=True, exist_ok=True)
    written, runs_rows = [], []
    fig_done = None
    for res in results:
        for st in res["sets"]:
            t = write_tables(out, res, st, models, a.base, a, stamp)
            written.append(t["stem"])
            base_agg = st["M"][a.base]["agg"]
            for lab, mm in st["M"].items():
                for nm in mm["names"]:
                    ri, r = res["runs"][nm], st["R"][nm]
                    runs_rows.append({"set": st["key"], "model": lab, "eval": nm, "run_dir": ri["run_dir"], "seed": ri["seed"],
                                      "place": ri["place"], "host": ri["host"], "gpu": ri["gpu"], "model_sha1": ri["model_sha1"],
                                      "image_root": ri["image_root"],
                                      "s_recall": r["S"]["recall"], "m_recall": r["M"]["recall"], "l_recall": r["L"]["recall"],
                                      "map50": r["all"]["ap50"], "s_ap50": r["S"]["ap50"], "precision": r["all"]["precision"],
                                      "xs_recall": r["XS"]["recall"], "s16_recall": r["S16"]["recall"],
                                      "d_s_recall_vs_base_mean": r["S"]["recall"] - base_agg["S"]["recall"],
                                      "d_s_ap50_vs_base_mean": r["S"]["ap50"] - base_agg["S"]["ap50"]})
            if st["key"] == a.figure_set:
                (out / "figures").mkdir(parents=True, exist_ok=True)
                write_figure(out / "figures" / f"{st['key']}_small_recall.png", res, st, models, a.base, a)
                fig_done = f"figures/{st['key']}_small_recall.png"
    write_csv(out / "tables" / "results_runs.csv", runs_rows, list(runs_rows[0]))
    info = {"created": stamp, "script": "train/22_results_table.py", "argv": sys.argv[1:], "work": str(work), "conf": a.tau,
            "boot": a.boot, "base": a.base, "note": a.note, "exclude_group": a.exclude_group,
            "targets_pp": {"small_recall_gain": a.small_recall_gain, "max_drop": a.max_drop, "small_ap50_gain": a.small_ap50_gain},
            "models": [{"label": lab, "exps": exps} for lab, exps in models], "pc_base": a.pc_base, "note_ko": a.note_ko,
            "refs": {res["split"]: {st["key"]: {lab: {"label": mm["ref"]["label"], "evals": mm["ref"]["names"]}
                                                for lab, mm in st["M"].items() if lab != a.base} for st in res["sets"]}
                     for res in results},
            "splits": {res["split"]: {"present": [{"label": lab, "evals": ns} for lab, ns in res["present"]],
                                      "not_evaluated": res["missing"], "evals": res["EV_info"],
                                      "runs": res["runs"],
                                      "sets": {st["key"]: st["meta"] for st in res["sets"]}} for res in results},
            "crosscheck": cc, "tables": written, "figure": fig_done}
    (out / "results_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # 화면 요약
    for res in results:
        for st in res["sets"]:
            print(f"\n■ {st['title']}  (소형 정답 {st['meta']['n_gt_by']['S']:,})")
            for lab, _ in models:
                if lab not in st["M"]:
                    print(f"  {lab:28s} not evaluated")
                    continue
                mm = st["M"][lab]
                g = mm["agg"]
                s = (f"  {lab:28s} S {g['S']['recall']:.4f} M {g['M']['recall']:.4f} L {g['L']['recall']:.4f} "
                     f"mAP50 {g['all']['ap50']:.4f} S-AP50 {g['S']['ap50']:.4f} P {g['all']['precision']:.4f}")
                if mm["J"]:
                    d = mm["d"]["S"]
                    s += f" | vs {mm['ref']['label']}: ΔS {fpp(d['d_recall'], 2)} [{fpp(d['lo'], 1)}, {fpp(d['hi'], 1)}] " + \
                         "".join(f"{j['id']}{VERDICT_EN[j['verdict']][0]}" for j in mm["J"])
                print(s)
    print(f"\n[저장] {out}/ tables/{{{','.join(written)}}}.{{csv,md,png}}, tables/results_runs.csv, {fig_done}, results_info.json")


if __name__ == "__main__":
    main()
