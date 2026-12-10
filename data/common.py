"""공통 유틸 - AI Hub '도로장애물/표면 인지 영상(수도권 외)' (dataSetSn=178)

- 파일명에서 날씨·시간대·도로·지역·영상 ID 추출
- 라벨 파일(XML: CVAT/VOC, JSON: COCO류) 자동 판별 파서
- 낙하물 클래스 매핑 (기본: 상자·라바콘·공사표지판·쓰레기·암석 → 클래스 0 하나)

파일명 규칙 (AI Hub 설명서):
  (차량)_(영상장치)_(동영상No)_(촬영일자)_(촬영시각)_(비식별화)_(카메라)_(지역)_(날씨)_(도로)_(시간대)_(PNG No).png
  예) V1F_HY_0002_20201030_113045_E_CH0_Busan_Cloud_Mainroad_Day_0005.png
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# --------------------------------------------------------------------------
# 조건 어휘
# --------------------------------------------------------------------------
WEATHERS = ["Sun", "Cloud", "Rain", "Fog", "Snow"]
TIMES = ["Day", "Night", "Sunrise", "Sunset"]
ROADS = ["Frontback", "Highway", "Kidzone", "Mainroad", "Industrialroads"]
REGIONS = ["Seoul", "Busan"]
UNKNOWN = "Unknown"

KO = {
    "Sun": "맑음", "Cloud": "흐림", "Rain": "비", "Fog": "안개", "Snow": "눈",
    "Day": "낮", "Night": "밤", "Sunrise": "일출", "Sunset": "일몰",
    "Frontback": "도심 골목", "Highway": "고속도로", "Kidzone": "어린이보호구역",
    "Mainroad": "국도·지방도", "Industrialroads": "항만·공단",
    "Seoul": "수도권", "Busan": "광역시", UNKNOWN: "미상",
    "box": "상자", "cone": "라바콘", "sign": "공사표지판", "garbage": "쓰레기", "stone": "암석",
    "S": "소형", "M": "중형", "L": "대형",
}

_VOCAB: dict[str, tuple[str, str]] = {}
for _w in WEATHERS:
    _VOCAB[_w.lower()] = ("weather", _w)
for _t in TIMES:
    _VOCAB[_t.lower()] = ("time", _t)
for _r in ROADS:
    _VOCAB[_r.lower()] = ("road", _r)
for _g in REGIONS:
    _VOCAB[_g.lower()] = ("region", _g)
# 표기 흔들림 보정
_VOCAB.update({
    "sunny": ("weather", "Sun"), "clear": ("weather", "Sun"), "cloudy": ("weather", "Cloud"),
    "rainy": ("weather", "Rain"), "foggy": ("weather", "Fog"), "snowy": ("weather", "Snow"),
    "industrialroad": ("road", "Industrialroads"), "mainroads": ("road", "Mainroad"),
})

# --------------------------------------------------------------------------
# 클래스 매핑
# --------------------------------------------------------------------------
def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", str(s).lower())


# 낙하물 종류(short) -> 라벨 이름 후보(정규화)
DEBRIS_TYPES: dict[str, list[str]] = {
    "box": ["box", "boxes", "상자", "박스"],
    "cone": ["trafficcone", "trafficcones", "cone", "rubbercone", "라바콘"],
    "sign": ["constructionsignsparkingprohibitedboard", "constructionsignsparkingprohibitedboards",
             "constructionsigns", "constructionsign", "parkingprohibitedboard", "공사표지판"],
    "garbage": ["garbagebagsacks", "garbagebagsack", "garbagebags", "garbagebag", "garbage", "trash", "쓰레기"],
    "stone": ["stonesonroad", "stoneonroad", "stones", "stone", "rocks", "rock", "암석"],
}
OTHER_TYPES: dict[str, list[str]] = {
    "animal": ["animalsdolls", "animaldoll", "animals", "animal"],
    "person": ["person", "persons", "pedestrian"],
    "pothole": ["potholeonroad", "pothole"],
    "filled_pothole": ["filledpothole", "filledpotholes"],
    "manhole": ["manhole", "manholes"],
    "crack": ["crack", "cracks"],
}
DEFAULT_DEBRIS = ["box", "cone", "sign", "garbage", "stone"]

_CLASS_LOOKUP: dict[str, str] = {}
for _k, _vs in {**DEBRIS_TYPES, **OTHER_TYPES}.items():
    for _v in _vs:
        _CLASS_LOOKUP[_v] = _k


def class_short(label: str) -> str:
    """원본 라벨 이름 -> 짧은 종류 이름. 모르는 라벨은 'other:<정규화이름>'."""
    n = norm(label)
    if n in _CLASS_LOOKUP:
        return _CLASS_LOOKUP[n]
    # 부분 일치 (예: 'Construction signs & Parking prohibited board (fallen)')
    for key in sorted(_CLASS_LOOKUP, key=len, reverse=True):
        if len(key) >= 5 and key in n:
            return _CLASS_LOOKUP[key]
    return f"other:{n}"


def parse_debris_arg(s: str | None) -> list[str]:
    if not s:
        return list(DEFAULT_DEBRIS)
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in DEBRIS_TYPES]
    if bad:
        sys.exit(f"[오류] 알 수 없는 낙하물 종류: {bad}. 가능한 값: {list(DEBRIS_TYPES)}")
    return out


def size_bucket(area: float) -> str:
    """COCO 기준(원본 해상도 픽셀 면적): S < 32^2 <= M < 96^2 <= L"""
    if area < 32 * 32:
        return "S"
    if area < 96 * 96:
        return "M"
    return "L"


# --------------------------------------------------------------------------
# 파일명 파싱
# --------------------------------------------------------------------------
def parse_name(name: str) -> dict:
    stem = Path(name).stem
    toks = stem.split("_")
    d = {k: "" for k in ("vehicle", "device", "date", "clock", "deid", "cam",
                         "region", "weather", "road", "time", "frame")}
    for t in toks:
        hit = _VOCAB.get(t.lower())
        if hit and not d[hit[0]]:
            d[hit[0]] = hit[1]
    if toks and re.fullmatch(r"[Vv]\d+[A-Za-z]?", toks[0]):
        d["vehicle"] = toks[0].upper()
    for i, t in enumerate(toks):
        if re.fullmatch(r"(19|20)\d{6}", t):
            d["date"] = t
            if i + 1 < len(toks) and re.fullmatch(r"\d{6}", toks[i + 1]):
                d["clock"] = toks[i + 1]
                if i + 2 < len(toks) and toks[i + 2].upper() in ("N", "E"):
                    d["deid"] = toks[i + 2].upper()
            dev = toks[1:i] if d["vehicle"] else toks[:i]
            d["device"] = "_".join(dev)
            break
    for t in toks:
        tu = t.upper()
        if re.fullmatch(r"CH[0-9O][0-9]*", tu):
            d["cam"] = "CH" + tu[2:].replace("O", "0")
            break
    if len(toks) > 1 and re.fullmatch(r"\d+", toks[-1]):
        d["frame"] = toks[-1]
    veh = d["vehicle"] or "UNK"
    d["day_id"] = f"{veh}_{d['date'] or 'nodate'}"
    d["session_id"] = f"{d['day_id']}_{d['time'] or 'notime'}"
    if d["date"]:
        d["video_id"] = f"{veh}_{d['device']}_{d['date']}_{d['clock']}_{d['cam']}"
    else:
        d["video_id"] = stem.rsplit("_", 1)[0] if "_" in stem else stem
    return d


def cond_of(weather: str, time: str) -> str:
    return f"{weather or UNKNOWN}-{time or UNKNOWN}"


_META_NORM = {
    "weather": {"맑음": "Sun", "흐림": "Cloud", "비": "Rain", "안개": "Fog", "눈": "Snow"},
    "time": {"낮": "Day", "주간": "Day", "밤": "Night", "야간": "Night", "일출": "Sunrise", "새벽": "Sunrise",
             "일몰": "Sunset", "저녁": "Sunset", "dawn": "Sunrise", "dusk": "Sunset", "daytime": "Day",
             "nighttime": "Night"},
}


def norm_cond(value, kind: str) -> str:
    """라벨 메타의 날씨/시간대 값을 파일명 어휘(Sun, Night ...)로 맞춤. 모르면 ''"""
    if not isinstance(value, str) or not value.strip():
        return ""
    v = value.strip()
    if v in _META_NORM[kind]:
        return _META_NORM[kind][v]
    hit = _VOCAB.get(v.lower())
    if hit and hit[0] == kind:
        return hit[1]
    return _META_NORM[kind].get(v.lower(), "")


# --------------------------------------------------------------------------
# 라벨 파싱
#   반환: [{"image": 파일명, "width": int|None, "height": int|None,
#           "boxes": [(라벨, 종류, a, b, c, d, 출처)], "meta": {...}}]
#   종류: "xyxy" 확정 / "list4" (xywh인지 xyxy인지 모르는 4개 숫자)
# --------------------------------------------------------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
FILE_KEYS = ("file_name", "filename", "fileName", "FileName", "image_name", "imageName", "img_name",
             "image_file", "imagePath", "image_path", "name", "파일명", "이미지파일명")
W_KEYS = ("width", "Width", "img_width", "image_width", "imageWidth", "w", "이미지너비")
H_KEYS = ("height", "Height", "img_height", "image_height", "imageHeight", "h", "이미지높이")
IMG_ID_KEYS = ("id", "image_id", "imageId", "img_id", "이미지식별자")
ANN_IMG_KEYS = ("image_id", "imageId", "img_id", "imageID", "연관이미지식별자")
CLS_KEYS = ("label", "class", "class_name", "className", "category_name", "categoryName", "category",
            "name", "classname", "object_class", "type", "클래스", "객체명", "어노테이션속성")
BOX_KEYS = ("bbox", "bndbox", "box", "bounding_box", "boundingBox", "bbox_xyxy", "points",
            "coordinates", "어노테이션바운딩박스", "어노테이션 바운딩박스")
SEG_KEYS = ("segmentation", "polygon", "polygons")
META_KEYS = {
    "weather": ("weather", "Weather", "image_weather", "이미지촬영날씨", "날씨"),
    "time": ("time", "timezone", "time_zone", "daytime", "day_night", "image_time", "이미지촬영시간대", "시간대"),
}


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _first(d: dict, keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def _is_img_name(v) -> bool:
    return isinstance(v, str) and v.lower().endswith(IMG_EXTS)


def _box_from(v):
    """여러 형태의 박스 표현 -> (종류, a, b, c, d) 또는 None"""
    if v is None:
        return None
    if isinstance(v, dict):
        for ks, kind in ((("xtl", "ytl", "xbr", "ybr"), "xyxy"), (("xmin", "ymin", "xmax", "ymax"), "xyxy"),
                         (("x1", "y1", "x2", "y2"), "xyxy"), (("left", "top", "right", "bottom"), "xyxy")):
            if all(k in v for k in ks):
                vals = [_num(v[k]) for k in ks]
                if None not in vals:
                    return (kind, *vals)
        for ks in (("x", "y", "w", "h"), ("x", "y", "width", "height"), ("left", "top", "width", "height")):
            if all(k in v for k in ks):
                x, y, w, h = (_num(v[k]) for k in ks)
                if None not in (x, y, w, h):
                    return ("xyxy", x, y, x + w, y + h)
        return None
    if isinstance(v, str):
        nums = [_num(t) for t in re.split(r"[,\s;]+", v.strip()) if t]
        return _box_from(nums) if nums and None not in nums else None
    if isinstance(v, (list, tuple)):
        if len(v) == 1 and isinstance(v[0], (list, tuple, dict)):
            return _box_from(v[0])
        if v and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in v):
            xs = [_num(p[0]) for p in v]
            ys = [_num(p[1]) for p in v]
            if None in xs or None in ys:
                return None
            return ("xyxy", min(xs), min(ys), max(xs), max(ys))
        if v and all(isinstance(p, dict) and "x" in p and "y" in p for p in v):
            xs = [_num(p["x"]) for p in v]
            ys = [_num(p["y"]) for p in v]
            return ("xyxy", min(xs), min(ys), max(xs), max(ys))
        nums = [_num(t) for t in v]
        if None in nums:
            return None
        if len(nums) == 4:
            return ("list4", *nums)
        if len(nums) >= 6 and len(nums) % 2 == 0:  # 평탄화된 폴리곤
            xs, ys = nums[0::2], nums[1::2]
            return ("xyxy", min(xs), min(ys), max(xs), max(ys))
    return None


def _cls_from(ann: dict, cats: dict) -> str | None:
    if "category_id" in ann and ann["category_id"] in cats:
        return cats[ann["category_id"]]
    if "category_id" in ann and str(ann["category_id"]) in cats:
        return cats[str(ann["category_id"])]
    for k in CLS_KEYS:
        v = ann.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, dict):
            inner = _first(v, ("name", "label", "class", "class_name", "category"))
            if isinstance(inner, str):
                return inner.strip()
    attrs = ann.get("attributes") or ann.get("attribute") or ann.get("properties")
    if isinstance(attrs, dict):
        inner = _first(attrs, ("class", "label", "name", "category", "type", "object"))
        if isinstance(inner, str):
            return inner.strip()
    return None


def _parse_cvat(root) -> list[dict]:
    recs = []
    for img in root.iter("image"):
        name = img.get("name") or img.get("file_name") or ""
        if not name:
            continue
        rec = {"image": os.path.basename(name.replace("\\", "/")),
               "width": int(float(img.get("width"))) if img.get("width") else None,
               "height": int(float(img.get("height"))) if img.get("height") else None,
               "boxes": [], "meta": {}}
        for k in ("weather", "time"):
            if img.get(k):
                rec["meta"][k] = img.get(k)
        for el in img:
            tag = el.tag.lower()
            label = el.get("label") or el.get("name") or ""
            if tag == "box":
                vals = [_num(el.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
                if None not in vals:
                    rec["boxes"].append((label, "xyxy", *vals, "box"))
            elif tag in ("polygon", "polyline", "points") and el.get("points"):
                pts = []
                for p in el.get("points").split(";"):
                    xy = p.split(",")
                    if len(xy) >= 2 and _num(xy[0]) is not None and _num(xy[1]) is not None:
                        pts.append((_num(xy[0]), _num(xy[1])))
                if len(pts) >= 2:
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    rec["boxes"].append((label, "xyxy", min(xs), min(ys), max(xs), max(ys), tag))
            elif tag == "mask":
                vals = [_num(el.get(k)) for k in ("left", "top", "width", "height")]
                if None not in vals:
                    x, y, w, h = vals
                    rec["boxes"].append((label, "xyxy", x, y, x + w, y + h, "mask"))
        recs.append(rec)
    return recs


def _parse_voc(root) -> list[dict]:
    name = root.findtext("filename") or ""
    size = root.find("size")
    w = _num(size.findtext("width")) if size is not None else None
    h = _num(size.findtext("height")) if size is not None else None
    rec = {"image": os.path.basename(name), "width": int(w) if w else None, "height": int(h) if h else None,
           "boxes": [], "meta": {}}
    for obj in root.iter("object"):
        label = obj.findtext("name") or ""
        bb = obj.find("bndbox")
        if bb is None:
            continue
        vals = [_num(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if None not in vals:
            rec["boxes"].append((label, "xyxy", *vals, "box"))
    return [rec] if rec["image"] else []


def _parse_xml(path: Path) -> list[dict]:
    root = ET.parse(path).getroot()
    tag = root.tag.lower()
    if tag == "annotation" and (root.find("object") is not None or root.find("filename") is not None):
        return _parse_voc(root)
    if root.find(".//image") is not None:
        return _parse_cvat(root)
    return []


def _has_img_name(d) -> bool:
    return isinstance(d, dict) and any(_is_img_name(d.get(k)) for k in FILE_KEYS)


def _find_image_dicts(obj, depth=0) -> list[dict]:
    """JSON 안에서 이미지 정보(파일명 포함 dict)를 재귀 탐색"""
    if depth > 4:
        return []
    found = []
    if isinstance(obj, dict):
        if _has_img_name(obj):
            return [obj]
        # 'images' 같은 이미지 목록이 있으면 그것만 사용 (어노테이션 dict를 이미지로 오인하지 않게)
        for key in ("images", "image", "이미지정보"):
            v = obj.get(key)
            if isinstance(v, list):
                hits = [x for x in v if _has_img_name(x)]
                if hits:
                    return hits
            elif _has_img_name(v):
                return [v]
        for v in obj.values():
            found += _find_image_dicts(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:200000]:
            found += _find_image_dicts(v, depth + 1)
    return found


def _ann_list(obj) -> list:
    if isinstance(obj, dict):
        for k in ("annotations", "annotation", "objects", "labels", "shapes", "어노테이션정보"):
            v = obj.get(k)
            if isinstance(v, list):
                return v
            if isinstance(v, dict):
                return [v]
    return []


def _parse_json(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    cats = {}
    if isinstance(data, dict) and isinstance(data.get("categories"), list):
        for c in data["categories"]:
            if isinstance(c, dict) and "id" in c:
                cats[c["id"]] = str(_first(c, ("name", "label", "class"), c["id"]))
    imgs = _find_image_dicts(data)
    if not imgs:
        return []
    recs, by_id = [], {}
    for im in imgs:
        name = next(str(im[k]) for k in FILE_KEYS if _is_img_name(im.get(k)))
        rec = {"image": os.path.basename(name.replace("\\", "/")),
               "width": int(_num(_first(im, W_KEYS)) or 0) or None,
               "height": int(_num(_first(im, H_KEYS)) or 0) or None,
               "boxes": [], "meta": {}}
        for mk, keys in META_KEYS.items():
            v = _first(im, keys)
            if isinstance(v, str):
                rec["meta"][mk] = v
        iid = _first(im, IMG_ID_KEYS)
        if iid is not None:
            by_id[str(iid)] = rec
        # 이미지 dict 안에 어노테이션이 들어 있는 경우
        for ann in _ann_list(im):
            _add_ann(rec, ann, cats)
        # 객체 하나가 곧 레코드인 경우 (파일명 + 박스가 한 dict에)
        if not rec["boxes"] and im is not data and (any(k in im for k in BOX_KEYS) or _box_from(im)):
            _add_ann(rec, im, cats)
        recs.append(rec)
    top_is_image = any(im is data for im in imgs)
    top_anns = _ann_list(data) if isinstance(data, dict) and not top_is_image else []
    for ann in top_anns:
        if not isinstance(ann, dict):
            continue
        ref = _first(ann, ANN_IMG_KEYS)
        if ref is not None and str(ref) in by_id:
            _add_ann(by_id[str(ref)], ann, cats)
        elif len(recs) == 1:
            _add_ann(recs[0], ann, cats)
    if isinstance(data, dict) and len(recs) == 1:  # 파일 단위 메타
        for mk, keys in META_KEYS.items():
            v = _first(data, keys)
            if isinstance(v, str) and mk not in recs[0]["meta"]:
                recs[0]["meta"][mk] = v
    return recs


def _add_ann(rec: dict, ann, cats: dict):
    if not isinstance(ann, dict):
        return
    label = _cls_from(ann, cats) or ""
    b = None
    for k in BOX_KEYS:
        if k in ann:
            b = _box_from(ann[k])
            if b:
                src = "box"
                break
    if b is None:
        b = _box_from(ann)  # xtl/ytl.. 키가 바로 들어 있는 경우
        src = "box"
    if b is None:
        for k in SEG_KEYS:
            if k in ann:
                b = _box_from(ann[k])
                if b and b[0] == "list4":
                    b = None
                if b:
                    src = "polygon"
                    break
    if b is not None:
        rec["boxes"].append((label, *b, src))


def parse_label_file(path: str | Path) -> list[dict]:
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".xml":
        return _parse_xml(path)
    if suf == ".json":
        return _parse_json(path)
    return []


# --------------------------------------------------------------------------
# 4개 숫자 박스(list4)의 형식 결정
# --------------------------------------------------------------------------
def decide_bbox_format(records: list[dict], default_wh=(1920, 1080)) -> tuple[str, dict]:
    """list4 박스가 [x, y, w, h]인지 [x1, y1, x2, y2]인지 표본으로 결정"""
    ev = {"list4": 0, "x2_lt_x1": 0, "overflow_if_xywh": 0}
    for r in records:
        W = r.get("width") or default_wh[0]
        H = r.get("height") or default_wh[1]
        for b in r["boxes"]:
            if b[1] != "list4":
                continue
            a, bb, c, d = b[2:6]
            ev["list4"] += 1
            if c < a or d < bb:
                ev["x2_lt_x1"] += 1
            if a + c > W + 2 or bb + d > H + 2:
                ev["overflow_if_xywh"] += 1
    if ev["list4"] == 0:
        return "none", ev
    if ev["x2_lt_x1"] > 0 and ev["overflow_if_xywh"] == 0:
        return "xywh", ev
    if ev["overflow_if_xywh"] > 0 and ev["x2_lt_x1"] == 0:
        return "xyxy", ev
    if ev["x2_lt_x1"] == 0 and ev["overflow_if_xywh"] == 0:
        return "xywh?", ev  # 판별 불가 -> COCO 관례(xywh)로 가정
    return "conflict", ev


def to_xyxy(box, fmt: str):
    kind, a, b, c, d = box[1:6]
    if kind == "xyxy" or fmt.startswith("xyxy"):
        return a, b, c, d
    return a, b, a + c, b + d  # xywh


# --------------------------------------------------------------------------
# 파일 탐색·입출력
# --------------------------------------------------------------------------
def walk_files(roots, exts) -> list[Path]:
    exts = tuple(e.lower() for e in exts)
    out = []
    for root in roots:
        for dp, _dn, fns in os.walk(root, followlinks=True):
            for fn in fns:
                if fn.lower().endswith(exts):
                    out.append(Path(dp) / fn)
    return out


def aihub_split_of(path: Path) -> str:
    """AI Hub 원래 구분(Training/Validation) - 경로 폴더 이름으로 판단"""
    for part in Path(path).parts:
        p = part.lower()
        if "validation" in p or p.startswith(("vl_", "vs_", "[vl", "[vs")):
            return "Validation"
        if "training" in p or p.startswith(("tl_", "ts_", "[tl", "[ts")):
            return "Training"
    return ""


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def iter_csv(path: Path, cols):
    """CSV를 한 줄씩 읽어 필요한 열만 튜플로 돌려줌 (DictReader보다 빠르고 메모리를 적게 씀)"""
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        header = next(rd, [])
        miss = [c for c in cols if c not in header]
        if miss:
            sys.exit(f"[오류] {path} 에 열이 없습니다: {miss}")
        idx = [header.index(c) for c in cols]
        for row in rd:
            if row:
                yield tuple(row[i] for i in idx)


def read_list(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def write_list(path: Path, items) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    items = list(items)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(f"{it}\n")
    return hashlib.sha1("\n".join(items).encode()).hexdigest()[:12]


def sha1_of_list(items) -> str:
    return hashlib.sha1("\n".join(items).encode()).hexdigest()[:12]


def default_work() -> Path:
    """기본 작업 폴더: 프로젝트 폴더(data/의 상위) 안의 work/. 환경변수 DEBRIS_WORK로 바꿀 수 있음"""
    return Path(os.environ.get("DEBRIS_WORK", Path(__file__).resolve().parent.parent / "work"))
