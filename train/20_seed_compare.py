#!/usr/bin/env python3
"""20. seed 반복 비교 - 두 모델(기준 B1·비교 제안)을 seed 만 바꿔 여러 번 학습한 07 결과를 한 표로

- 13_compare_runs.py 를 그대로 불러 씀 (load_eval·subset·score_set·paired_ci·ci_key·judgments). 13 파일은 바꾸지 않음
- 먼저 13 과 같은 확인: 모든 평가의 이미지·정답·고정 신뢰도·분할이 같고, 다시 채점한 값이 각 metrics.csv 와 같음 (다르면 중단)
- 행: 13 과 같음 (전체 / 소형 S / XS / S16~32 / 중형 M / 대형 L), 표: 분할 전체와 --exclude-group 을 뺀 것
- 값: seed 별 Recall·AP50 과 모델별 평균(seed 값의 단순 평균)
- 차이 (%p, 모두 비교 − 기준 또는 뒤 seed − 첫 seed):
    같은 seed 끼리 제안−B1 [그룹 짝 부트스트랩 95% 구간, 13·09 와 같은 시드 키] · 두 seed 방향이 같은지
    평균 제안−B1 = seed 별 차이의 평균 [seed 들의 검출을 정답마다 평균해 같은 방식으로 뽑은 구간]
    같은 모델의 seed 간 차이 (s1 − s0 …) [같은 방식의 구간]
  구간은 평가 이미지(그룹)를 다시 뽑는 흔들림만 담음. 학습의 흔들림은 seed 간 차이로 따로 봄 (seed 2개면 표준편차 ≈ |차이|/√2 정도)
- 판정 ①②③ (13 과 같은 기준): seed 별(같은 seed 의 B1 대비)과 평균(B1 평균 대비). 참고용
- 요약 표 (12/8 추가, 표마다 맨 앞): 소형·중형·대형 Recall, mAP50(전체 AP50), 소형 AP50, Precision(전체) 의
  run 별 값 · 모델 평균 · 최소~최대 · 같은 seed 짝 제안−B1 · 그 평균 · 방향 개수(+ 몇 개, − 몇 개).
  seed 이름은 자유 (예: lab_s0 lab_s1 home_s0 home_s1 = PC 2대 × seed 2개). 기존 열·값은 그대로, 새 열은 csv 끝에 붙임
- --crosscheck <compare3 이름 …>: 그 13 결과(compare3.csv)에 같은 평가 짝의 열이 있으면 Recall·AP50·차이·구간이 이 계산과
  완전히 같은지 대조 (seed 0 의 제안−B1 이 12/5 표와 같은지 등). 다르거나 대조할 열이 하나도 없으면 종료 1

사용 (venv, CPU만. 몇 분):
  unset PYTHONPATH; .venv/bin/python -I train/20_seed_compare.py --model B1 b1_test b1_s1_test \\
      --model 제안v1 proposal_v1_test proposal_v1_s1_test --seed-labels s0 s1 --exclude-group V0F_20201230 \\
      --name test_lab --crosscheck test_lab_seed01 test_b1_all
결과: work/reports/seeds_<name>/ seeds.md, seeds.csv, seeds.json, summary_kakao.txt (다른 파일은 읽기만 함)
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))  # common.py
from common import default_work, write_csv  # noqa: E402

_spec = importlib.util.spec_from_file_location("compare13", HERE / "13_compare_runs.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)  # 13 (안에서 07 도 불러옴)
ROWS, f3, f4, dpp = C.ROWS, C.f3, C.f4, C.dpp
MEAN_KEYS = ("recall", "ap50", "ap50_95", "precision")


def isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def sign(v: float) -> int:
    return 0 if isnan(v) or v == 0 else (1 if v > 0 else -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--model", nargs="+", action="append", required=True, metavar=("LABEL", "EVAL"),
                    help="모델 이름과 seed 순서대로의 07 평가 이름 (두 번: 첫째가 기준 B1, 둘째가 비교 제안)")
    ap.add_argument("--seed-labels", nargs="+", required=True, help="seed 이름 (예: s0 s1), 평가 순서와 같게")
    ap.add_argument("--exclude-group", default="", help="뺀 표를 따로 만들 그룹 (빈 값이면 안 만듦)")
    ap.add_argument("--small-recall-gain", type=float, default=5.0, help="① 소형 Recall 목표 (%%p)")
    ap.add_argument("--small-ap50-gain", type=float, default=3.0, help="③ 소형 AP50 목표 (%%p)")
    ap.add_argument("--max-drop", type=float, default=2.0, help="② 중형·대형 Recall 감소 허용 (%%p)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--crosscheck", nargs="*", default=[], help="대조할 13 결과 이름 (compare3_<이름>)")
    ap.add_argument("--name", required=True, help="결과 폴더 이름 seeds_<name>")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: work/reports/seeds_<name>/)")
    a = ap.parse_args()

    if len(a.model) != 2 or any(len(m) < 3 for m in a.model):
        sys.exit("[오류] --model 은 두 번 (기준, 비교), 각각 이름과 평가 2개 이상")
    (lb, *eb), (lp, *ep) = a.model
    seeds = a.seed_labels
    if not (len(eb) == len(ep) == len(seeds)):
        sys.exit(f"[오류] 평가 수가 seed 수와 다릅니다: {lb} {len(eb)}개, {lp} {len(ep)}개, seed {len(seeds)}개")
    names = eb + ep
    if len(set(names)) != len(names):
        sys.exit("[오류] 같은 평가가 겹칩니다")
    work = Path(os.path.abspath(Path(a.work).expanduser()))
    rep = work / "reports"
    out = Path(a.out).expanduser().resolve() if a.out else rep / f"seeds_{a.name}"
    tau = float(C.load_json(rep / "eval_config.json").get("conf", "nan"))
    lab = {**{e: f"{lb} {s}" for e, s in zip(eb, seeds)}, **{e: f"{lp} {s}" for e, s in zip(ep, seeds)}}
    print(f"작업 폴더: {work} / {lb} {eb} / {lp} {ep} / seed {seeds} / 고정 신뢰도 {tau}")

    # 1) 읽기·같은 기준인지 (13 과 같음) ----------------------------------------------------------------
    EV = {n: C.load_eval(rep, n) for n in names}
    g0 = EV[names[0]]["g"]
    for n in names:
        g = EV[n]["g"]
        same = (g["names"].tolist() == g0["names"].tolist() and np.array_equal(g["g_img"], g0["g_img"])
                and np.array_equal(g["g_xyxy"], g0["g_xyxy"]) and np.array_equal(g["g_size"], g0["g_size"])
                and np.array_equal(g["g_cls"], g0["g_cls"]) and g["group"].tolist() == g0["group"].tolist())
        if not same:
            sys.exit(f"[중단] {n} 의 이미지·정답이 {names[0]} 와 다릅니다.")
        if abs(float(g["conf"]) - tau) > 1e-12:
            sys.exit(f"[중단] {n} 의 신뢰도 {float(g['conf'])} 가 eval_config.json {tau} 와 다릅니다.")
    splits = {EV[n]["info"].get("split", "val") for n in names}
    if len(splits) != 1:
        sys.exit(f"[중단] 평가들의 분할이 서로 다릅니다: { {n: EV[n]['info'].get('split') for n in names} }")
    K0 = splits.pop()
    SK = {"val": "검증", "test": "테스트"}.get(K0, "목록")
    gx = g0["g_xyxy"].astype(np.float32)
    area = (gx[:, 2] - gx[:, 0]) * (gx[:, 3] - gx[:, 1])
    gs = g0["g_size"]
    g_size4 = np.where((gs == 0) & (area < C.XS_AREA), 0, np.where(gs == 0, 1, np.where(gs == 1, 2, 3))).astype(np.int8)
    G = {"g_img": g0["g_img"].astype(np.int64), "g_xyxy": g0["g_xyxy"], "g_size": gs, "g_size4": g_size4, "g_cls": g0["g_cls"],
         "group": g0["group"]}
    n_img = len(g0["names"])
    sets = [(K0, f"{SK} 전체", np.ones(n_img, bool), "")]
    if a.exclude_group:
        keep = G["group"] != a.exclude_group
        if keep.all():
            print(f"[알림] 그룹 {a.exclude_group} 이 평가 목록에 없어 '제외' 표는 만들지 않습니다.")
        else:
            sets.append(("wo", f"{a.exclude_group} 제외", keep, f"wo:{a.exclude_group}:"))

    # 2) 채점 + metrics.csv 대조 (13 과 같음) ---------------------------------------------------------
    R, DET, META = {}, {}, {}
    for sk, title, keep, prefix in sets:
        for n in names:
            S = C.subset(G, EV[n], keep)
            R[(sk, n)], DET[(sk, n)] = C.score_set(S, tau, a.boot, prefix)
            META[sk] = {"n_img": S["n_img"], "n_gt": len(S["g_img"]), "grp": S["group"][S["g_img"]], "S": S,
                        "n_groups": len(np.unique(S["group"][S["g_img"]]))}
        print(f"[채점] {title}: 이미지 {META[sk]['n_img']:,}장, 정답 {META[sk]['n_gt']:,}개, 그룹 {META[sk]['n_groups']}개")
    for n in names:
        det0 = EV[n]["g"]["det"].astype(bool)
        if not np.array_equal(DET[(K0, n)], det0):
            sys.exit(f"[중단] {n}: 다시 채점한 검출 배열이 07 의 gt_det.npz 와 다릅니다.")
        for key, mk in (("all", ("all", "all")), ("S", ("size", "S")), ("M", ("size", "M")), ("L", ("size", "L"))):
            m, r = EV[n]["metrics"].get(mk), R[(K0, n)][key]
            if m is None and r["n_gt"] == 0:
                continue
            if m is None:
                sys.exit(f"[중단] {n} metrics.csv 에 {mk} 가 없습니다.")
            for k in ("n_gt", "ap50", "ap50_95", "recall", "recall_lo", "recall_hi", "precision"):
                if not (abs(float(r[k]) - m[k]) <= 1e-9 or (math.isnan(float(r[k])) and math.isnan(m[k]))):
                    sys.exit(f"[중단] {n} {mk} {k}: 다시 채점 {r[k]} vs metrics.csv {m[k]}")
    print(f"[확인] 다시 채점한 값이 각 metrics.csv 와 같음 ({len(names)}개 평가)")

    # 3) 평균·차이 ---------------------------------------------------------------------------------
    MODELS = [(lb, eb), (lp, ep)]
    MINMAX = {}  # (sk, 모델, 행) -> {지표: (최소, 최대)}  (seed 값의 범위, 12/8 추가)
    for sk, *_ in sets:
        for ml, ev in MODELS:
            R[(sk, ml)] = {key: {"n_gt": R[(sk, ev[0])][key]["n_gt"],
                                 **{m: float(np.mean([R[(sk, e)][key][m] for e in ev])) for m in MEAN_KEYS}}
                           for key, _ in ROWS}
            DET[(sk, ml)] = np.mean([DET[(sk, e)].astype(np.float64) for e in ev], axis=0)
            for key, _ in ROWS:
                MINMAX[(sk, ml, key)] = {m: (float(np.min([R[(sk, e)][key][m] for e in ev])),
                                             float(np.max([R[(sk, e)][key][m] for e in ev]))) for m in MEAN_KEYS}

    def diff(sk, x, y, key):
        rx, ry = R[(sk, x)][key], R[(sk, y)][key]
        S = META[sk]["S"]
        prefix = next(p for s, _t, _k, p in sets if s == sk)
        lo, hi, k = C.paired_ci(DET[(sk, x)], DET[(sk, y)], META[sk]["grp"], C.row_mask(S, key), C.ci_key(prefix, key), a.boot)
        return {"d_recall": ry["recall"] - rx["recall"], "lo": lo, "hi": hi, "k": k,
                "sig": int(not math.isnan(lo) and (lo > 0 or hi < 0)), "d_ap50": ry["ap50"] - rx["ap50"],
                "d_precision": ry["precision"] - rx["precision"]}

    # 짝: (이름, x, y) — 같은 seed 제안−B1, 평균 제안−B1, 같은 모델 seed 간 (뒤 seed − 첫 seed)
    PAIRS = [(f"{lp}−{lb} {s}", b, p) for s, b, p in zip(seeds, eb, ep)] + [(f"{lp}−{lb} 평균", lb, lp)]
    PAIRS += [(f"{ml} {s}−{seeds[0]}", ev[0], e) for ml, ev in MODELS for s, e in zip(seeds[1:], ev[1:])]
    D = {(sk, pn, key): diff(sk, x, y, key) for sk, *_ in sets for pn, x, y in PAIRS for key, _ in ROWS}
    same_pairs = [pn for pn, *_ in PAIRS[:len(seeds)]]

    def direction(sk, key, metric):
        sg = {sign(D[(sk, pn, key)][metric]) for pn in same_pairs}
        return "같음" if len(sg) == 1 and 0 not in sg else ("0 포함" if 0 in sg else "다름")

    def dcount(sk, key, metric) -> tuple[int, int, int]:
        """같은 seed 짝 차이 중 + 개수, − 개수, 0(또는 값 없음) 개수"""
        sg = [sign(D[(sk, pn, key)][metric]) for pn in same_pairs]
        return sg.count(1), sg.count(-1), sg.count(0)

    def dir_txt(sk, key, metric) -> str:
        npos, nneg, nz = dcount(sk, key, metric)
        n = len(same_pairs)
        return f"{direction(sk, key, metric)} (+ {npos}/{n} · − {nneg}/{n}" + (f" · 0 {nz}/{n}" if nz else "") + ")"

    J = {}
    for sk, *_ in sets:
        for s, b, p in zip(seeds, eb, ep):
            J[(sk, s)] = C.judgments(R[(sk, b)], R[(sk, p)], a)
        J[(sk, "평균")] = C.judgments(R[(sk, lb)], R[(sk, lp)], a)

    # 4) 13 결과와 대조 -------------------------------------------------------------------------------
    xc_lines, xc_bad = [], 0
    for cn in a.crosscheck:
        cdir = rep / f"compare3_{cn}"
        cj = C.load_json(cdir / "compare3.json")
        if not (cdir / "compare3.csv").is_file() or not cj:
            sys.exit(f"[중단] 대조할 {cdir}/compare3.csv·json 이 없습니다.")
        with open(cdir / "compare3.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        our_sets = {sk: t for sk, t, _k, _p in sets}
        n_cmp, n_bad, what = 0, 0, set()
        for row in rows:
            sk = row["set"]
            if sk not in our_sets or (cj.get("sets", {}).get(sk, {}).get("title") != our_sets[sk]):
                continue  # 분할이 다르거나 제외 그룹이 다른 표
            key = row["row"]
            for n in names:  # 평가별 값
                for m in ("recall", "recall_lo", "recall_hi", "ap50", "precision"):
                    col = f"{m}_{n}"
                    if col in row and row[col] != "":
                        n_cmp += 1
                        what.add(n)
                        v, ours = float(row[col]), float(R[(sk, n)][key][m])
                        if not (v == ours or (math.isnan(v) and math.isnan(ours))):
                            n_bad += 1
                            xc_lines.append(f"  [다름] {cn} {sk} {key} {col}: {v} vs {ours}")
            for pn, x, y in PAIRS:  # 짝 차이 (평가 이름 짝만)
                if x not in names or y not in names:
                    continue
                for m, col in (("d_recall", f"d_recall_{y}-{x}"), ("lo", f"d_recall_lo_{y}-{x}"), ("hi", f"d_recall_hi_{y}-{x}"),
                               ("d_ap50", f"d_ap50_{y}-{x}")):
                    if col in row and row[col] != "":
                        n_cmp += 1
                        what.add(pn)
                        v, ours = float(row[col]), float(D[(sk, pn, key)][m])
                        if not (v == ours or (math.isnan(v) and math.isnan(ours))):
                            n_bad += 1
                            xc_lines.append(f"  [다름] {cn} {sk} {key} {col}: {v} vs {ours}")
        if n_cmp == 0:
            sys.exit(f"[중단] {cn}: 대조할 열이 하나도 없습니다 (평가 이름·분할·제외 그룹 확인)")
        xc_bad += n_bad
        xc_lines.insert(0, f"  [{'같음' if n_bad == 0 else '다름'}] compare3_{cn}: 값 {n_cmp:,}개 대조, 다름 {n_bad}개 "
                           f"({', '.join(sorted(what))})")
    if a.crosscheck:
        print("[대조] 13 결과와\n" + "\n".join(xc_lines))
        if xc_bad:
            sys.exit(f"[중단] 13 결과와 다른 값이 {xc_bad}개 있습니다.")

    # 5) 저장 ---------------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    cols_val = [(e, lab[e]) for e in eb] + [(lb, f"{lb} 평균")] + [(e, lab[e]) for e in ep] + [(lp, f"{lp} 평균")]
    csv_rows = []
    for sk, title, _k, _p in sets:
        for key, rk in ROWS:
            row = {"set": sk, "set_ko": title, "row": key, "row_ko": rk, "n_gt": R[(sk, eb[0])][key]["n_gt"]}
            for c, cl in cols_val:
                r = R[(sk, c)][key]
                row.update({f"recall[{cl}]": r["recall"], f"ap50[{cl}]": r["ap50"], f"precision[{cl}]": r["precision"]})
                if "recall_lo" in r:
                    row.update({f"recall_lo[{cl}]": r["recall_lo"], f"recall_hi[{cl}]": r["recall_hi"]})
            for pn, *_ in PAIRS:
                d = D[(sk, pn, key)]
                row.update({f"d_recall[{pn}]": d["d_recall"], f"d_recall_lo[{pn}]": d["lo"], f"d_recall_hi[{pn}]": d["hi"],
                            f"d_ap50[{pn}]": d["d_ap50"]})
            row.update({"direction_recall": direction(sk, key, "d_recall"), "direction_ap50": direction(sk, key, "d_ap50")})
            # 12/8 추가 (끝에 붙임): 모델별 seed 값 최소·최대, 짝 Precision 차이, 방향 개수
            for ml, _ev in MODELS:
                for m in ("recall", "ap50", "precision"):
                    mn, mx = MINMAX[(sk, ml, key)][m]
                    row.update({f"{m}_min[{ml}]": mn, f"{m}_max[{ml}]": mx})
            for pn, *_ in PAIRS:
                row[f"d_precision[{pn}]"] = D[(sk, pn, key)]["d_precision"]
            for metric, dm in (("recall", "d_recall"), ("ap50", "d_ap50"), ("precision", "d_precision")):
                npos, nneg, nz = dcount(sk, key, dm)
                row.update({f"n_pos_{metric}": npos, f"n_neg_{metric}": nneg, f"n_zero_{metric}": nz})
            csv_rows.append(row)
    fields = list(dict.fromkeys(k for r in csv_rows for k in r))
    write_csv(out / "seeds.csv", csv_rows, fields)

    def dci(d) -> str:
        s = dpp(d["d_recall"], 2)
        if not math.isnan(d["lo"]):
            s += f" [{dpp(d['lo'])}~{dpp(d['hi'])}]" + (" *" if d["sig"] else "")
        return s + (" ⚠" if 0 < d["k"] < 5 else "")

    seed_pairs = [pn for pn, *_ in PAIRS[len(seeds) + 1:]]
    SUMCOLS = [("S", "recall", "소형 S Recall"), ("M", "recall", "중형 M Recall"), ("L", "recall", "대형 L Recall"),
               ("all", "ap50", "mAP50"), ("S", "ap50", "소형 S AP50"), ("all", "precision", "Precision")]
    DM = {"recall": "d_recall", "ap50": "d_ap50", "precision": "d_precision"}

    def summary_md(sk) -> list[str]:
        """요약 표 (12/8): run 별 · 평균 · 최소~최대 · 짝 차이 · 평균 차이 · 방향 개수"""
        out_ = ["**요약: run 별 값 · 평균 · 최소~최대 · 같은 seed 짝 차이**", "",
                "| 구분 | " + " | ".join(t for *_x, t in SUMCOLS) + " |", "|---|" + "---:|" * len(SUMCOLS)]
        for ml, ev in MODELS:
            for e in ev:
                out_.append(f"| {lab[e]} | " + " | ".join(f3(R[(sk, e)][k][m]) for k, m, _t in SUMCOLS) + " |")
            out_.append(f"| **{ml} 평균** | " + " | ".join(f"**{f3(R[(sk, ml)][k][m])}**" for k, m, _t in SUMCOLS) + " |")
            out_.append(f"| {ml} 최소~최대 | " + " | ".join(
                f"{f3(MINMAX[(sk, ml, k)][m][0])}~{f3(MINMAX[(sk, ml, k)][m][1])}" for k, m, _t in SUMCOLS) + " |")
        for s_, pn in zip([*seeds, "평균"], [*same_pairs, f"{lp}−{lb} 평균"]):
            cells = []
            for k, m, _t in SUMCOLS:
                d = D[(sk, pn, k)]
                cells.append(dci(d) if (k, m) == ("S", "recall") else dpp(d[DM[m]], 2))
            nm = f"**{lp}−{lb} 평균 (%p)**" if s_ == "평균" else f"{lp}−{lb} {s_} (%p)"
            out_.append(f"| {nm} | " + " | ".join(cells) + " |")
        out_.append(f"| 방향 (짝 {len(same_pairs)}개 중) | " + " | ".join(
            "+ {0} · − {1}".format(*dcount(sk, k, DM[m])) + (" · 0 {2}".format(*dcount(sk, k, DM[m])) if dcount(sk, k, DM[m])[2] else "")
            for k, m, _t in SUMCOLS) + " |")
        out_ += ["", f"소형 S Recall 차이의 [구간] 은 그룹 짝 부트스트랩 95% (평균 행은 seed 들의 검출을 정답마다 평균해 같은 방식). "
                 f"판정 ①②③ 은 아래 '판정' 표의 '평균' 열 ({lp} 평균 vs {lb} 평균)", ""]
        return out_

    md = [f"# {lb} · {lp} seed 반복 비교 ({stamp})", "",
          "- 평가: " + ", ".join(f"{lab[n]} = `eval_{n}` (모델 sha1 {EV[n]['info'].get('model_sha1')})" for n in names),
          f"- {SK} 분할 {META[K0]['n_img']:,}장 · 정답 {META[K0]['n_gt']:,}개 · 고정 신뢰도 {tau} (모두 같음, 07 metrics.csv 와 다시 채점한 값이 같음)",
          "- 크기·AP50·Recall 은 13 과 같은 정의 (소형 S = 32² 미만, 그 안을 XS(16² 미만)·S(16²~32²)로 나눔)",
          f"- 평균 = seed {len(seeds)}개 값의 단순 평균. 평균 차이 = seed 별 차이의 평균",
          "- [95% 구간]: 차량+촬영일 그룹을 짝지어 부트스트랩 "
          f"{a.boot:,}번 (13·09 와 같은 시드 키). 평가 이미지 표본의 흔들림만 담음 — 학습의 흔들림은 'seed 간 차이' 표로 봄. "
          "* = 구간이 0 을 포함하지 않음, ⚠ = 그룹 5개 미만",
          f"- 방향: seed {len(seeds)}개 모두에서 {lp}−{lb} 의 부호가 같으면 '같음' (괄호 안: + 인 짝 수 · − 인 짝 수)",
          f"- 요약 표: run 별 값, 평균, 최소~최대(seed {len(seeds)}개 값의 범위), 같은 seed 짝 {lp}−{lb} 차이(%p)와 그 평균·방향. "
          "Recall·Precision 은 고정 신뢰도, mAP50 = 전체 AP50 (클래스 1개), Precision 은 전체"]
    if a.crosscheck:
        md += [f"- 대조: " + "; ".join(x.strip() for x in xc_lines)]
    md.append("")
    for sk, title, _k, _p in sets:
        md += [f"## {title} (이미지 {META[sk]['n_img']:,}장, 정답 {META[sk]['n_gt']:,}개, 그룹 {META[sk]['n_groups']}개)"
               + (" — 참고" if sk != K0 else ""), ""]
        md += summary_md(sk)
        for metric, mt in (("recall", "Recall"), ("ap50", "AP50")):
            md += [f"**크기별 {mt}**", "",
                   "| 구분 | 정답 | " + " | ".join(cl for _c, cl in cols_val) + " |",
                   "|---|---:|" + "---:|" * len(cols_val)]
            for key, rk in ROWS:
                md.append(f"| {rk} | {R[(sk, eb[0])][key]['n_gt']:,} | "
                          + " | ".join(f3(R[(sk, c)][key][metric]) for c, _cl in cols_val) + " |")
            md.append("")
        md += [f"**{lp}−{lb} 차이 (%p)**", "",
               "| 구분 | " + " | ".join(f"Recall {s}" for s in seeds) + " | Recall 평균 | 방향 | "
               + " | ".join(f"AP50 {s}" for s in seeds) + " | AP50 평균 | 방향 |",
               "|---|" + "---:|" * (len(seeds) + 1) + "---|" + "---:|" * (len(seeds) + 1) + "---|"]
        for key, rk in ROWS:
            pr = [f"{lp}−{lb} {s}" for s in seeds] + [f"{lp}−{lb} 평균"]
            md.append(f"| {rk} | " + " | ".join(dci(D[(sk, pn, key)]) for pn in pr) + f" | {dir_txt(sk, key, 'd_recall')} | "
                      + " | ".join(dpp(D[(sk, pn, key)]["d_ap50"], 2) for pn in pr) + f" | {dir_txt(sk, key, 'd_ap50')} |")
        md += ["", "**같은 모델의 seed 간 차이 (%p)**", "",
               "| 구분 | " + " | ".join(f"Recall {pn}" for pn in seed_pairs) + " | " + " | ".join(f"AP50 {pn}" for pn in seed_pairs) + " |",
               "|---|" + "---:|" * (2 * len(seed_pairs))]
        for key, rk in ROWS:
            md.append(f"| {rk} | " + " | ".join(dci(D[(sk, pn, key)]) for pn in seed_pairs) + " | "
                      + " | ".join(dpp(D[(sk, pn, key)]["d_ap50"], 2) for pn in seed_pairs) + " |")
        md += ["", f"**판정 ①②③ ({lb} 대비, 참고)**", "",
               "| 판정 | " + " | ".join(f"{s} ({lp} {s} vs {lb} {s})" for s in seeds) + f" | 평균 ({lp} 평균 vs {lb} 평균) |",
               "|---|" + "---|" * (len(seeds) + 1)]
        for i, j0 in enumerate(J[(sk, seeds[0])]):
            md.append(f"| {j0['id']} {j0['what']} | " + " | ".join(
                f"**{J[(sk, s)][i]['verdict']}** {f4(J[(sk, s)][i]['value'])} ({dpp(J[(sk, s)][i]['diff'], 2)}%p, 기준 {f4(J[(sk, s)][i]['thr'])})"
                for s in [*seeds, "평균"]) + " |")
        md += ["", "전체 AP50-95 · Precision: " + " · ".join(
            f"{cl} {f3(R[(sk, c)]['all']['ap50_95'])} · {f3(R[(sk, c)]['all']['precision'])}" for c, cl in cols_val), ""]
    md += ["## 파일", "", "- `seeds.csv` 위 표의 모든 값 (반올림 안 함), `seeds.json` 판정·차이, `summary_kakao.txt` 단톡방용"]
    (out / "seeds.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    (out / "seeds.json").write_text(json.dumps({
        "created": stamp, "models": {lb: eb, lp: ep}, "seeds": seeds, "conf": tau, "boot": a.boot,
        "targets": {"small_recall_gain_pp": a.small_recall_gain, "small_ap50_gain_pp": a.small_ap50_gain, "max_drop_pp": a.max_drop},
        "sets": {sk: {"title": t, "n_img": META[sk]["n_img"], "n_gt": META[sk]["n_gt"], "n_groups": META[sk]["n_groups"]}
                 for sk, t, _k, _p in sets},
        "values": {f"{sk}:{c}": {k: {m: R[(sk, c)][k][m] for m in ("n_gt", *MEAN_KEYS)} for k, _ in ROWS}
                   for sk, *_ in sets for c, _cl in cols_val},
        "diffs": {f"{sk}:{pn}": {k: D[(sk, pn, k)] for k, _ in ROWS} for sk, *_ in sets for pn, *_ in PAIRS},
        "direction": {f"{sk}:{k}": {"recall": direction(sk, k, "d_recall"), "ap50": direction(sk, k, "d_ap50")}
                      for sk, *_ in sets for k, _ in ROWS},
        "judgments": {f"{sk}:{s}": J[(sk, s)] for sk, *_ in sets for s in [*seeds, "평균"]},
        "crosscheck": xc_lines,
        "minmax": {f"{sk}:{ml}": {k: {m: list(MINMAX[(sk, ml, k)][m]) for m in MEAN_KEYS} for k, _ in ROWS}
                   for sk, *_ in sets for ml, _ev in MODELS},
        "direction_count": {f"{sk}:{k}": {m: dict(zip(("pos", "neg", "zero"), dcount(sk, k, dm)))
                                          for m, dm in (("recall", "d_recall"), ("ap50", "d_ap50"), ("precision", "d_precision"))}
                            for sk, *_ in sets for k, _ in ROWS},
    }, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    k = [f"[seed 반복] {lb} · {lp} · {SK} · {stamp}", f"{SK} {META[K0]['n_img']:,}장, 신뢰도 {tau}, seed {' · '.join(seeds)}"]
    for sk, title, _k, _p in sets:
        k += ["", f"■ {title}" + (" (참고)" if sk != K0 else "")]
        for key, rk in (("S", "소형 S"), ("M", "중형 M"), ("L", "대형 L"), ("all", "전체")):
            for metric, mt in (("recall", "Recall"), ("ap50", "AP50")):
                if key in ("M", "L", "all") and metric == "ap50":
                    continue
                vals = " / ".join(f"{ml} " + " → ".join(f3(R[(sk, e)][key][metric]) for e in ev)
                                  + f" (평균 {f3(R[(sk, ml)][key][metric])}, {f3(MINMAX[(sk, ml, key)][metric][0])}~"
                                  f"{f3(MINMAX[(sk, ml, key)][metric][1])})" for ml, ev in MODELS)
                dm = "d_recall" if metric == "recall" else "d_ap50"
                dd = " · ".join(f"{s} {dpp(D[(sk, f'{lp}−{lb} {s}', key)][dm], 2)}" for s in seeds)
                sd = " · ".join(f"{pn} {dpp(D[(sk, pn, key)][dm], 2)}" for pn in seed_pairs)
                k.append(f"- {rk} {mt}: {vals}")
                k.append(f"  {lp}−{lb}: {dd} · 평균 {dpp(D[(sk, f'{lp}−{lb} 평균', key)][dm], 2)}%p (방향 {dir_txt(sk, key, dm)}) / "
                         f"seed 간: {sd}%p")
    k += ["", f"표: {out / 'seeds.md'}"]
    kakao = "\n".join(k) + "\n"
    (out / "summary_kakao.txt").write_text(kakao, encoding="utf-8")
    print(kakao)
    print(f"[저장] {out}/ seeds.md, seeds.csv, seeds.json, summary_kakao.txt")


if __name__ == "__main__":
    main()
