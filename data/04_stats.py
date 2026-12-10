#!/usr/bin/env python3
"""04. 데이터 통계 - 낙하물 이미지·박스 수를 날씨×시간대, 종류×시간대, 크기×시간대로 집계

범위(scope)
  all        라벨 전체            downloaded    이미지를 받은 것(has_image=1)
  train/val/test        분할별(라벨 기준)    train_dl/val_dl/test_dl   분할별(받은 것)
  b1_train/val_monitor  03이 만든 목록 (있으면)
사용:
  python3 data/04_stats.py      (히트맵 PNG는 matplotlib이 있을 때만 만듦. 표·CSV·텍스트는 표준 라이브러리만)
옵션:
  --no-plot   히트맵 PNG를 만들지 않음
결과 (work/reports/):
  stats_weather_time.csv   scope, weather, time, images, debris_images, debris_boxes
  stats_type_time.csv      scope, cls, time, debris_boxes, images_with_cls
  stats_size_time.csv      scope, size, time, debris_boxes   (크기: COCO 기준 원본 면적 S < 32² ≤ M < 96² ≤ L)
  stats.md                 표 (마크다운)
  stats_kakao.txt          단톡방용 (카톡은 마크다운 표가 안 보여서 표 없이 짧은 줄)
  heatmap_weather_time.png, heatmap_weather_time_split.png   날씨×시간대 낙하물 이미지 수 (영문 라벨, 로그 색 척도)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEBRIS_TYPES, KO, TIMES, UNKNOWN, WEATHERS, default_work, iter_csv, read_list, write_csv  # noqa: E402

SIZES = ["S", "M", "L"]
SPLITS = ["train", "val", "test"]
SCOPES = ["all", "downloaded", "train", "val", "test", "train_dl", "val_dl", "test_dl", "b1_train", "val_monitor"]
SPLIT_KO = {"train": "학습", "val": "검증", "test": "테스트"}
LISTS = ("b1_train", "val_monitor")


def ko(v: str) -> str:
    return KO.get(v, v)


def pct(a: float, b: float, nd: int = 0) -> str:
    return f"{a / b:.{nd}%}" if b else "-"


# --------------------------------------------------------------------------
# 집계
# --------------------------------------------------------------------------
def collect(work: Path) -> dict:
    meta, sp = work / "meta", work / "splits"
    member = {ln: set(read_list(sp / f"{ln}.txt")) for ln in LISTS if (sp / f"{ln}.txt").exists()}
    c = {k: collections.Counter() for k in ("img", "deb", "box", "tbox", "timg", "sbox")}
    info, interned = {}, {}
    n_split = 0
    cols = ("image", "split", "has_image", "weather", "time", "n_debris", *[f"n_{t}" for t in DEBRIS_TYPES])
    for row in iter_csv(meta / "images.csv", cols):
        name, split, has, w, t, n_deb = row[:6]
        w, t = w or UNKNOWN, t or UNKNOWN
        sc = ["all"]
        if has == "1":
            sc.append("downloaded")
        if split in SPLITS:
            n_split += 1
            sc.append(split)
            if has == "1":
                sc.append(f"{split}_dl")
        sc += [ln for ln, names in member.items() if name in names]
        sc = interned.setdefault(tuple(sc), tuple(sc))
        is_deb = int(n_deb or 0) > 0
        types = [ty for ty, v in zip(DEBRIS_TYPES, row[6:]) if int(v or 0) > 0] if is_deb else []
        for s in sc:
            c["img"][s, w, t] += 1
            if is_deb:
                c["deb"][s, w, t] += 1
                for ty in types:
                    c["timg"][s, ty, t] += 1
        if is_deb:
            info[name] = (w, t, sc)
    n_obj = orphan = 0
    for name, is_d, cls, size in iter_csv(meta / "objects.csv", ("image", "is_debris", "cls", "size")):
        if is_d != "1":
            continue
        n_obj += 1
        got = info.get(name)
        if got is None:
            orphan += 1
            continue
        w, t, sc = got
        for s in sc:
            c["box"][s, w, t] += 1
            c["tbox"][s, cls, t] += 1
            c["sbox"][s, size, t] += 1
    c.update(n_obj=n_obj, orphan=orphan, n_split=n_split, lists=list(member))
    return c


# --------------------------------------------------------------------------
# 마크다운 표
# --------------------------------------------------------------------------
def grid(get, rows, cols, rlab, clab, corner, fmt=lambda v: f"{v:,}", totals=True) -> list[str]:
    out = [f"| {corner} | " + " | ".join(clab(x) for x in cols) + (" | 합계 |" if totals else " |"),
           "|---|" + "---:|" * (len(cols) + totals)]
    for r in rows:
        vals = [get(r, x) for x in cols]
        out.append(f"| {rlab(r)} | " + " | ".join(fmt(v) for v in vals) + (f" | {fmt(sum(vals))} |" if totals else " |"))
    if totals:
        cs = [sum(get(r, x) for r in rows) for x in cols]
        out.append("| **합계** | " + " | ".join(f"**{fmt(v)}**" for v in cs) + f" | **{fmt(sum(cs))}** |")
    return out


def grid3(get3, rows, cols, rlab, clab, corner) -> list[str]:
    """칸마다 '학습 / 검증 / 테스트'"""
    f3 = lambda v: " / ".join(f"{x:,}" for x in v)  # noqa: E731
    add = lambda vs: tuple(sum(x) for x in zip(*vs)) if vs else (0, 0, 0)  # noqa: E731
    out = [f"| {corner} | " + " | ".join(clab(x) for x in cols) + " | 합계 |", "|---|" + "---:|" * (len(cols) + 1)]
    for r in rows:
        vals = [get3(r, x) for x in cols]
        if not any(sum(v) for v in vals):
            continue
        out.append(f"| {rlab(r)} | " + " | ".join(f3(v) for v in vals) + f" | {f3(add(vals))} |")
    cs = [add([get3(r, x) for r in rows]) for x in cols]
    out.append("| **합계** | " + " | ".join(f"**{f3(v)}**" for v in cs) + f" | **{f3(add(cs))}** |")
    return out


def share_grid(get, rows, cols, rlab, clab, corner) -> list[str]:
    """칸마다 '개수 (그 열 안 비율)'"""
    colsum = {x: sum(get(r, x) for r in rows) for x in cols}
    tot = sum(colsum.values())
    out = [f"| {corner} | " + " | ".join(clab(x) for x in cols) + " | 합계 |", "|---|" + "---:|" * (len(cols) + 1)]
    for r in rows:
        rs = sum(get(r, x) for x in cols)
        out.append(f"| {rlab(r)} | " + " | ".join(f"{get(r, x):,} ({pct(get(r, x), colsum[x])})" for x in cols)
                   + f" | {rs:,} ({pct(rs, tot)}) |")
    out.append("| **합계** | " + " | ".join(f"**{colsum[x]:,}**" for x in cols) + f" | **{tot:,}** |")
    return out


# --------------------------------------------------------------------------
# 히트맵 (영문 라벨)
# --------------------------------------------------------------------------
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
        "#1c5cab", "#184f95", "#104281", "#0d366b"]  # 한 가지 색(파랑) 밝음 -> 어두움
SURFACE, INK, INK2, MUTED, ZERO_FILL = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#f0efec"


def _lum(rgb) -> float:
    def lin(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(x) for x in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def plot_heatmaps(path: Path, panels, rows, cols, title: str, note: str):
    """panels: [(패널 제목, {(날씨, 시간대): 개수})]. 패널끼리 같은 색 척도(로그)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter

    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    # 이 그림의 모든 패널에서 0뿐인 Unknown 행·열은 뺌
    rows = [w for w in rows if w != "Unknown" or any(d.get((w, t), 0) for _, d in panels for t in cols)]
    cols = [t for t in cols if t != "Unknown" or any(d.get((w, t), 0) for _, d in panels for w in rows)]
    vmax = max([1] + [v for _, d in panels for v in d.values()])
    norm = LogNorm(vmin=1, vmax=max(vmax, 10))
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(1.3 + 3.3 * n, 1.5 + 0.48 * len(rows)), facecolor=SURFACE,
                             squeeze=False, layout="constrained")
    for ax, (ptitle, d) in zip(axes[0], panels):
        ax.set_facecolor(SURFACE)
        for i, w in enumerate(rows):
            for j, t in enumerate(cols):
                v = d.get((w, t), 0)
                fill = to_rgb(cmap(norm(v))) if v > 0 else to_rgb(ZERO_FILL)
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fill, edgecolor=SURFACE, linewidth=1.5))
                if v > 0:
                    L = _lum(fill)
                    ink = "#ffffff" if 1.05 / (L + 0.05) > (L + 0.05) / 0.0533 else INK
                else:
                    ink = MUTED
                ax.text(j + 0.5, i + 0.5, f"{v:,}", ha="center", va="center", fontsize=8.5, color=ink)
        ax.set_xlim(0, len(cols))
        ax.set_ylim(len(rows), 0)
        ax.set_xticks([j + 0.5 for j in range(len(cols))], cols)
        ax.set_yticks([i + 0.5 for i in range(len(rows))], rows)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, colors=INK2, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ptitle, color=INK, fontsize=10, loc="left", pad=22)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes[0].tolist(), shrink=0.85, pad=0.02, aspect=25)
    cb.set_label("Debris images (log scale)", color=INK2, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))  # 10^3 대신 1,000
    cb.ax.tick_params(colors=INK2, labelsize=8, length=2)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.01, note, color=MUTED, fontsize=8, ha="left", va="top")
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(default_work()))
    ap.add_argument("--no-plot", action="store_true", help="히트맵 PNG를 만들지 않음")
    args = ap.parse_args()

    work = Path(args.work).expanduser()
    meta, rep, sp_dir = work / "meta", work / "reports", work / "splits"
    print(f"작업 폴더: {work}")
    for p in (meta / "images.csv", meta / "objects.csv"):
        if not p.exists():
            sys.exit(f"[오류] {p} 가 없습니다. 01_build_index.py 를 먼저 실행하세요.")
    c = collect(work)
    img, deb, box, tbox, timg, sbox = (c[k] for k in ("img", "deb", "box", "tbox", "timg", "sbox"))
    present = [s for s in SCOPES if any(k[0] == s for k in img)]
    has_dl = "downloaded" in present and sum(v for k, v in deb.items() if k[0] == "downloaded") > 0
    has_split = c["n_split"] > 0
    if not has_split:
        print("[주의] images.csv 의 split 열이 비어 있습니다 (02_split.py --include-missing 을 먼저 실행하면 분할별 표가 생김)")

    found_w = {k[1] for k, v in deb.items() if v}  # 낙하물 이미지가 있는 날씨·시간대만 (빈 Unknown 행·열 안 보이게)
    found_t = {k[2] for k, v in deb.items() if v}
    W_ROWS = WEATHERS + [w for w in sorted(found_w - set(WEATHERS)) if w != UNKNOWN] + ([UNKNOWN] if UNKNOWN in found_w else [])
    T_COLS = TIMES + [t for t in sorted(found_t - set(TIMES)) if t != UNKNOWN] + ([UNKNOWN] if UNKNOWN in found_t else [])
    found_cls = {k[1] for k in tbox}
    TYPES = [t for t in DEBRIS_TYPES if t in found_cls] + sorted(found_cls - set(DEBRIS_TYPES))

    def tot(cn, s):
        return sum(v for k, v in cn.items() if k[0] == s)

    def by_time(cn, s, t):  # 날씨를 합친 시간대별
        return sum(cn[s, w, t] for w in W_ROWS)

    def by_weather(cn, s, w):
        return sum(cn[s, w, t] for t in T_COLS)

    # CSV ---------------------------------------------------------------------
    rep.mkdir(parents=True, exist_ok=True)
    write_csv(rep / "stats_weather_time.csv",
              [{"scope": s, "weather": w, "time": t, "images": img[s, w, t], "debris_images": deb[s, w, t],
                "debris_boxes": box[s, w, t]} for s in present for w in W_ROWS for t in T_COLS],
              ["scope", "weather", "time", "images", "debris_images", "debris_boxes"])
    write_csv(rep / "stats_type_time.csv",
              [{"scope": s, "cls": ty, "time": t, "debris_boxes": tbox[s, ty, t], "images_with_cls": timg[s, ty, t]}
               for s in present for ty in TYPES for t in T_COLS],
              ["scope", "cls", "time", "debris_boxes", "images_with_cls"])
    write_csv(rep / "stats_size_time.csv",
              [{"scope": s, "size": z, "time": t, "debris_boxes": sbox[s, z, t]}
               for s in present for z in SIZES for t in T_COLS],
              ["scope", "size", "time", "debris_boxes"])

    # 마크다운 -------------------------------------------------------------------
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    split_info = {}
    if (sp_dir / "split_info.json").exists():
        split_info = json.loads((sp_dir / "split_info.json").read_text(encoding="utf-8"))
    debris_set = list(DEBRIS_TYPES)
    if (meta / "index_config.json").exists():
        debris_set = json.loads((meta / "index_config.json").read_text(encoding="utf-8")).get("debris", debris_set)
    wl, tl = (lambda w: ko(w)), (lambda t: ko(t))
    dl = "downloaded"
    md = ["# 낙하물 데이터 통계", "",
          f"- 만든 시각 {stamp} (04_stats.py). 낙하물 = {', '.join(ko(t) for t in debris_set)} → 클래스 0 하나",
          "- 크기 구간: COCO 기준(원본 해상도 면적) 소형 S < 32² ≤ 중형 M < 96² ≤ 대형 L",
          f"- 라벨 전체: 이미지 {tot(img, 'all'):,}장, 낙하물 있는 이미지 {tot(deb, 'all'):,}장, 낙하물 박스 {tot(box, 'all'):,}개"]
    if has_dl:
        md.append(f"- 받은 이미지: 이미지 {tot(img, dl):,}장, 낙하물 있는 이미지 {tot(deb, dl):,}장 "
                  f"(라벨 전체의 {pct(tot(deb, dl), tot(deb, 'all'), 1)}), 낙하물 박스 {tot(box, dl):,}개")
    else:
        md.append("- 받은 이미지: 아직 없음 (has_image=1 인 행이 없음. 다운로드 후 01 → 02 --include-missing → 03 → 04)")
    if split_info:
        md.append(f"- 분할: 묶음 단위 {split_info.get('group')}, 테스트 목록 해시 `{split_info.get('test_sha1')}` (고정)")
    md += ["", "## 1. 날씨 × 시간대: 낙하물 있는 이미지 수", "", "### 라벨 전체", ""]
    md += grid(lambda w, t: deb["all", w, t], W_ROWS, T_COLS, wl, tl, "날씨 \\ 시간대")
    if has_dl:
        md += ["", "### 받은 이미지", ""]
        md += grid(lambda w, t: deb[dl, w, t], W_ROWS, T_COLS, wl, tl, "날씨 \\ 시간대")
    if has_split:
        for title, suf in ((("받은 이미지", "_dl"),) if has_dl else ()) + (("라벨 전체", ""),):
            md += ["", f"### 분할별 {title} (칸 값: 학습 / 검증 / 테스트)", ""]
            md += grid3(lambda w, t, suf=suf: tuple(deb[f"{s}{suf}", w, t] for s in SPLITS), W_ROWS, T_COLS, wl, tl,
                        "날씨 \\ 시간대")
    md += ["", "박스 수와 배경 포함 이미지 수는 `stats_weather_time.csv` 에 있음"]
    scopes23 = (((dl, "받은 이미지"),) if has_dl else ()) + (("all", "라벨 전체"),)
    md += ["", "## 2. 종류 × 시간대: 낙하물 박스 수 (칸 값: 개수 (그 시간대 안 비율))"]
    for sc, title in scopes23:
        md += ["", f"### {title}", ""]
        md += share_grid(lambda ty, t, sc=sc: tbox[sc, ty, t], TYPES, T_COLS, ko, tl, "종류 \\ 시간대")
    md += ["", "그 종류가 있는 이미지 수는 `stats_type_time.csv` 의 images_with_cls",
           "", "## 3. 크기 × 시간대: 낙하물 박스 수 (칸 값: 개수 (그 시간대 안 비율))"]
    for sc, title in scopes23:
        md += ["", f"### {title}", ""]
        md += share_grid(lambda z, t, sc=sc: sbox[sc, z, t], SIZES, T_COLS, lambda z: f"{ko(z)}({z})", tl,
                         "크기 \\ 시간대")
    if has_split:
        suf, title = ("_dl", "받은 이미지") if has_dl else ("", "라벨 기준")
        md += ["", f"## 4. 검증·테스트의 낙하물 박스 수 ({title}): 조건별 Recall 표본 크기 확인용", ""]
        for s in ("val", "test"):
            s2 = f"{s}{suf}"
            md += [f"**{SPLIT_KO[s]}**", "",
                   "| 시간대 | " + " | ".join(ko(ty) for ty in TYPES) + " | 소형 | 중형 | 대형 | 합계 |",
                   "|---|" + "---:|" * (len(TYPES) + 4)]
            for t in T_COLS:
                vals = [tbox[s2, ty, t] for ty in TYPES]
                md.append(f"| {tl(t)} | " + " | ".join(f"{v:,}" for v in vals) + " | "
                          + " | ".join(f"{sbox[s2, z, t]:,}" for z in SIZES) + f" | {sum(vals):,} |")
            md.append("")
    if c["lists"]:
        md += ["## 5. 03이 만든 목록", ""]
        for ln in c["lists"]:
            name = {"b1_train": "B1 학습셋 (b1_train.txt)", "val_monitor": "학습 중 검증용 (val_monitor.txt)"}[ln]
            md += [f"### {name}: 낙하물 이미지 {tot(deb, ln):,}장 + 배경 {tot(img, ln) - tot(deb, ln):,}장, "
                   f"박스 {tot(box, ln):,}개", ""]
            md += grid(lambda w, t, ln=ln: deb[ln, w, t], W_ROWS, T_COLS, wl, tl, "날씨 \\ 시간대")
            md.append("")
    md += ["", "CSV: `stats_weather_time.csv`, `stats_type_time.csv`, `stats_size_time.csv` (scope 열: "
           + ", ".join(present) + ")"]
    (rep / "stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 단톡방용 텍스트 ---------------------------------------------------------------
    S = dl if has_dl else "all"
    arrow = has_dl
    k = [f"[6조 낙하물 데이터 현황] {stamp} 기준", f"(낙하물 = {'·'.join(ko(t) for t in debris_set)})", "",
         "■ 라벨 전체",
         f"- 이미지 {tot(img, 'all'):,}장 중 낙하물 있는 이미지 {tot(deb, 'all'):,}장",
         f"- 낙하물 박스 {tot(box, 'all'):,}개"]
    if has_dl:
        k.append(f"- 받은 이미지: 낙하물 있는 이미지 {tot(deb, dl):,}장 ({pct(tot(deb, dl), tot(deb, 'all'))}), "
                 f"박스 {tot(box, dl):,}개")
    else:
        k.append("- 받은 이미지: 아직 없음")
    k += ["", "■ 시간대별 낙하물 이미지" + (" (라벨 전체 → 받은 것)" if arrow else "")]
    for t in T_COLS:
        a = by_time(deb, "all", t)
        k.append(f"- {tl(t)}: {a:,}" + (f" → {by_time(deb, dl, t):,}" if arrow else ""))
    k += ["", "■ 날씨별 낙하물 이미지" + (" (라벨 전체 → 받은 것)" if arrow else "")]
    for w in W_ROWS:
        a = by_weather(deb, "all", w)
        if a:
            k.append(f"- {wl(w)}: {a:,}" + (f" → {by_weather(deb, dl, w):,}" if arrow else ""))
    if has_split:
        suf = "_dl" if has_dl else ""
        k += ["", f"■ 학습 / 검증 / 테스트 ({'받은 것' if has_dl else '라벨 기준'}, 낙하물 이미지)"]
        for t in T_COLS:
            k.append(f"- {tl(t)}: " + " / ".join(f"{by_time(deb, s + suf, t):,}" for s in SPLITS))
        for w in W_ROWS:
            if w != "Sun" and any(by_weather(deb, s + suf, w) for s in SPLITS):
                k.append(f"- {wl(w)}(모든 시간대): " + " / ".join(f"{by_weather(deb, s + suf, w):,}" for s in SPLITS))
    tb = {ty: sum(tbox[S, ty, t] for t in T_COLS) for ty in TYPES}
    nb = sum(tb.values())
    k += ["", f"■ 종류별 박스 ({'받은 것' if has_dl else '라벨 전체'})",
          "- " + " · ".join(f"{ko(ty)} {pct(v, nb)}" for ty, v in sorted(tb.items(), key=lambda kv: -kv[1]))]
    zt = {z: sum(sbox[S, z, t] for t in T_COLS) for z in SIZES}
    k += ["", f"■ 크기별 박스 ({'받은 것' if has_dl else '라벨 전체'})",
          "- 전체: " + " · ".join(f"{ko(z)} {pct(zt[z], nb)}" for z in SIZES)]
    for t in T_COLS:
        n_t = sum(sbox[S, z, t] for z in SIZES)
        if n_t:
            k.append(f"- {tl(t)}: 소형 {pct(sbox[S, 'S', t], n_t)} (박스 {n_t:,}개)")
    k += ["", "표·그림: work/reports/stats.md, heatmap_weather_time.png"]
    kakao = "\n".join(k) + "\n"
    (rep / "stats_kakao.txt").write_text(kakao, encoding="utf-8")

    # 히트맵 --------------------------------------------------------------------
    pngs = []
    if not args.no_plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("[알림] matplotlib 이 없어 PNG는 건너뜁니다 (venv 에서 실행하면 생성).")
        else:
            note = ("Cells: images with at least one debris box (" + ", ".join(debris_set)
                    + "). Grey cell = 0. Color scale is logarithmic and shared by the panels.")
            cell = lambda s: {(w, t): deb[s, w, t] for w in W_ROWS for t in T_COLS}  # noqa: E731
            panels = [(f"All labels: {tot(deb, 'all'):,}", cell("all"))]
            if has_dl:
                panels.append((f"Downloaded: {tot(deb, dl):,}", cell(dl)))
            plot_heatmaps(rep / "heatmap_weather_time.png", panels, W_ROWS, T_COLS,
                          "Debris images by weather × time of day", note)
            pngs.append("heatmap_weather_time.png")
            if has_split:
                suf, what = ("_dl", "downloaded") if has_dl else ("", "all labels")
                panels = [(f"{s.capitalize()}: {tot(deb, s + suf):,}", cell(s + suf)) for s in SPLITS]
                plot_heatmaps(rep / "heatmap_weather_time_split.png", panels, W_ROWS, T_COLS,
                              f"Debris images by weather × time of day, per split ({what})", note)
                pngs.append("heatmap_weather_time_split.png")

    # 화면 ---------------------------------------------------------------------
    print(kakao)
    n_deb_box = tot(box, "all")
    print(f"검산: objects.csv 낙하물 박스 {c['n_obj']:,}개 = 집계 {n_deb_box:,}개"
          + (f" + 낙하물 없는 이미지에 걸린 박스 {c['orphan']:,}개" if c["orphan"] else ""))
    print(f"[저장] {rep}/ stats.md, stats_kakao.txt, stats_weather_time.csv, stats_type_time.csv, stats_size_time.csv"
          + (", " + ", ".join(pngs) if pngs else ""))


if __name__ == "__main__":
    main()
