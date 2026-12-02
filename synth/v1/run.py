"""RDD v1 review batch. Source archives and production files are read-only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import shutil
import tempfile
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np

from engine import (
    add_contact_shadow_36d, alpha_composite_36d, local_ring_pixels_36d,
    match_appearance_36d, place_object_v02,
)

SEED = 42
QUOTAS = {"XS": 3, "S": 11, "M": 5, "L": 1}
POLICY_HASH = "f26ea8383fad90e906cd910c2e94b355b900ede837fd848e16fe09610ba17fd1"
MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
PLACEMENT = dict(alpha_threshold=128, minimum_bbox_gap=3, minimum_road_coverage=.85,
                 minimum_ground_contact_coverage=.90, maximum_attempts_per_slot=400)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def key(name):
    return Path(name.replace(chr(92), "/")).stem.casefold()


def member(zip_file, name):
    matches = [entry for entry in zip_file.namelist() if Path(entry).name == name]
    if len(matches) != 1:
        raise ValueError(f"{name}: expected one ZIP member, found {len(matches)}")
    return zip_file.read(matches[0]).decode("utf-8-sig")


def index(zip_file, suffixes):
    result = defaultdict(list)
    for entry in zip_file.namelist():
        if Path(entry).suffix.lower() in suffixes:
            result[key(entry)].append(entry)
    return {name: paths[0] for name, paths in result.items() if len(paths) == 1}


def labels(text, width, height):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        box = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
        if not (cls == 0 and all(map(math.isfinite, box))
                and -.01 <= box[0] < box[2] <= width+.01
                and -.01 <= box[1] < box[3] <= height+.01):
            raise ValueError(f"invalid RDD YOLO label: {line}")
        boxes.append(tuple(round(v, 5) for v in box))
    return boxes


def size_group(area):
    if area < 256:
        return "XS"
    if area < 1024:
        return "S"
    return "M" if area < 9216 else "L"


def decode(data, flag=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
    if image is None:
        raise ValueError("image decode failed")
    return image


def appearance(rgb, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if min(x2-x1, y2-y1) < 2:
        return None
    patch = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    ring = local_ring_pixels_36d(rgb, (x1, y1, x2, y2), scale=1.5)
    if not len(ring):
        return None
    ring_gray = cv2.cvtColor(ring.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY)
    return dict(sharpness=float(cv2.Laplacian(patch, cv2.CV_64F).var()),
                brightness_gap=float(abs(patch.mean() - ring_gray.mean())))


def calibrate(source, train, horizons, images, annotation_zip, annotations, rng):
    geometry = defaultdict(list)
    measured = defaultdict(list)
    selected = set(rng.permutation(sorted(train & horizons.keys() & images.keys()
                                          & annotations.keys()))[:384])
    for name in sorted(train & horizons.keys() & annotations.keys()):
        boxes = labels(annotation_zip.read(annotations[name]).decode("utf-8-sig"), 1280, 720)
        image = None
        for box in boxes:
            x1, y1, x2, y2 = box
            area = (x2-x1)*(y2-y1)
            depth = (y2-horizons[name])/(720-horizons[name])
            if not 0 < depth <= 1:
                continue
            group = size_group(area)
            geometry[group].append((area, depth))
            if name in selected and group in ("XS", "S"):
                if image is None:
                    image = cv2.cvtColor(decode(source.read(images[name])), cv2.COLOR_BGR2RGB)
                    if image.shape[:2] != (720, 1280):
                        raise ValueError(f"unexpected calibration image dimensions: {name}")
                result = appearance(image, box)
                if result:
                    measured[group].append(result)
    if any(not geometry[group] for group in QUOTAS) or any(not measured[g] for g in ("XS", "S")):
        raise ValueError("insufficient b1_train geometry or appearance data")
    reference = {
        group: {metric: float(np.median([row[metric] for row in rows])) for metric in rows[0]}
        for group, rows in measured.items()
    }
    return geometry, measured, reference


def road_predictor():
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    road_id, = [int(i) for i, name in model.config.id2label.items() if name.lower() == "road"]

    def predict(rgb):
        with torch.inference_mode():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            output = model(**inputs)
            return processor.post_process_semantic_segmentation(
                output, target_sizes=[rgb.shape[:2]])[0].cpu().numpy() == road_id

    return predict, getattr(model.config, "_commit_hash", None), device


def patch_for(path, expected_hash, area):
    if digest(path) != expected_hash.lower():
        raise ValueError(f"object hash mismatch: {path.name}")
    rgba = cv2.cvtColor(decode(path.read_bytes(), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    points = cv2.findNonZero((rgba[:, :, 3] >= 128).astype(np.uint8))
    if points is None:
        raise ValueError(f"empty RGBA object: {path.name}")
    x, y, w, h = cv2.boundingRect(points)
    rgba = rgba[y:y+h, x:x+w]
    scale = math.sqrt(area/(w*h))
    if scale > 1.2:
        return None
    dims = (max(6, round(w*scale)), max(6, round(h*scale)))
    # Premultiplication avoids the dark/colored fringe of transparent RGB.
    normalized = rgba.astype(np.float32) / 255
    normalized[:, :, :3] *= normalized[:, :, 3:4]
    resized = cv2.resize(normalized, dims, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    resized[:, :, :3] /= np.maximum(resized[:, :, 3:4], 1e-6)
    return np.uint8(np.clip(resized*255, 0, 255).round())


def save_image(path, rgb):
    ok, data = cv2.imencode(path.suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix == ".jpg" else [])
    if not ok:
        raise OSError(f"could not encode {path}")
    path.write_bytes(data.tobytes())


def table(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def load_pool(synth, train):
    manifests = sorted((synth/"object_bank_v1"/"training_pools").glob("*/training_object_pool_manifest.csv"))
    if len(manifests) != 1:
        raise ValueError("expected one approved training object pool manifest")
    manifest = manifests[0]
    pool = list(csv.DictReader(io.StringIO(manifest.read_text(encoding="utf-8-sig"))))
    if len(pool) != 502 or len({row["object_id"] for row in pool}) != 502:
        raise ValueError("approved pool does not contain 502 distinct objects")
    for row in pool:
        if key(row["source_image"]) not in train:
            raise ValueError(f"non-b1_train object: {row['object_id']}")
        row["path"] = synth/"object_bank_v1"/"objects"/Path(row["object_path"]).name
        row["hash"] = row.get("file_sha256_y") or row.get("file_sha256") or ""
        if not row["path"].is_file() or len(row["hash"]) != 64:
            raise ValueError(f"missing object file or SHA-256: {row['object_id']}")
    return pool, manifest


def run(args, out):
    full = args.production
    quotas = {"XS": 291, "S": 1151, "M": 465, "L": 93} if full else QUOTAS
    suffix = ".jpg" if full else ".png"
    synth = args.project_root/"synth"
    rng = np.random.default_rng(SEED)
    split_path = synth/"b1_splits_for_sumin.zip"
    policy_path = synth/"corner_cases_for_sumin.zip"
    source_path = args.source_zip or synth/"for_sumin.zip"
    if digest(policy_path) != POLICY_HASH:
        raise ValueError("official policy SHA-256 mismatch")
    with ZipFile(split_path) as split, ZipFile(policy_path) as policy:
        train = {key(line) for line in member(split, "b1_train.txt").splitlines() if line.strip()}
        forbidden = {key(line) for name in ("val.txt", "test.txt", "val_monitor.txt")
                     for line in member(split, name).splitlines() if line.strip()}
        assert len(train) == 21053 and not train & forbidden
        horizon_rows = list(csv.DictReader(io.StringIO(member(policy, "horizon_b1train.csv"))))
        assert len(horizon_rows) == len({key(row["image"]) for row in horizon_rows})
        assert {key(row["image"]) for row in horizon_rows} == train
        horizons = {
            key(row["image"]): float(row["y_hor_px"]) for row in horizon_rows
            if row["low_confidence"] == "0" and 0 <= float(row["y_hor_px"]) < 720
            and abs(float(row["y_hor_px"])/720-float(row["y_hor_rel"])) <= .002
        }
        plan = json.loads(member(policy, "synth_ratios.json"))["plan_b"]["size4"]
    pool, pool_manifest = load_pool(synth, train)
    plans = sorted((synth/"runtime_checkpoints").glob("stepv02_pilot_*/V0_BACKGROUND_PLAN.csv"))
    if len(plans) != 1:
        raise ValueError("expected one v0 checkpoint V0_BACKGROUND_PLAN.csv")
    bg_plan = list(csv.DictReader(io.StringIO(plans[0].read_text(encoding="utf-8-sig"))))
    assert len({key(row["background_image"]) for row in bg_plan}) == 2000
    assert all(key(row["background_image"]) in train for row in bg_plan)
    with ZipFile(source_path) as source, ZipFile(args.train_labels_zip or source_path) as annotation_zip:
        images = index(source, {".png", ".jpg", ".jpeg"})
        source_labels = index(source, {".txt"})
        annotations = index(annotation_zip, {".txt"})
        geometry, measured, reference = calibrate(
            source, train, horizons, images, annotation_zip, annotations, rng)
        bg_names = sorted({key(row["background_image"]) for row in bg_plan}
                          & horizons.keys() & images.keys() & source_labels.keys())
        if full:
            bg_names = sorted(train & horizons.keys() & images.keys() & source_labels.keys())
        logging.info("Eligible b1_train backgrounds: %d", len(bg_names))
        if len(bg_names) < 22:
            raise ValueError("too few verified production backgrounds with valid horizons")
        predict, model_revision, device = road_predictor()
        config = dict(experiment="object-centric synthesis v1", seed=SEED, plan_b=plan, quotas=quotas, placement=PLACEMENT,
                      road_model=MODEL, road_model_revision=model_revision, device=device,
                      calibration_approval=False, split_sha256=digest(split_path),
                      policy_sha256=POLICY_HASH, v0_background_plan_sha256=digest(plans[0]),
                      pool_sha256=digest(pool_manifest), source_zip=str(source_path),
                      train_labels_zip=str(args.train_labels_zip or source_path),
                      train_label_images_available=len(train & annotations.keys()),
                      eligible_horizons=len(horizons), opencv=cv2.__version__,
                      numpy=np.__version__, python=sys.version, image_format=suffix, jpeg_quality=92 if full else None,
                      appearance_definition="Laplacian variance of grayscale bbox; absolute mean grayscale gap to 1.5x surrounding ring",
                      appearance_calibration_medians=reference,
                      shadow_strength=.12, artificial_glare=False)
        (out/"synthesis_config.json").write_text(json.dumps(config, indent=2))
        iterator = iter(rng.permutation(bg_names))
        failures = []
        used_objects = set()
        used_pairs = set()
        background_counts = Counter()
        masks = {}
        if full:
            logging.info("Production uses up to three distinct object placements per eligible background")

        def synthesize(group, sample):
            for retry in range(40):
                name = next(iterator, None)
                if name is None and full:
                    name = str(rng.choice(bg_names))
                if name is None:
                    raise RuntimeError(f"{sample}: exhausted verified background pool")
                name = str(name)
                if full and background_counts[name] >= 3:
                    continue
                rgb = cv2.cvtColor(decode(source.read(images[name])), cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != (720, 1280):
                    raise ValueError(f"unexpected production image dimensions: {name}")
                original = source.read(source_labels[name])
                occupied = labels(original.decode("utf-8-sig"), 1280, 720)
                if name not in masks:
                    road = predict(rgb)
                    if full:
                        masks[name] = np.packbits(road)
                else:
                    road = np.unpackbits(masks[name]).reshape(rgb.shape[:2]).astype(bool)
                area, depth = geometry[group][rng.integers(len(geometry[group]))]
                for _ in range(12):
                    row = pool[rng.integers(len(pool))]
                    if (not full and row["object_id"] in used_objects) or (name, row["object_id"]) in used_pairs:
                        continue
                    patch = patch_for(row["path"], row["hash"], area)
                    if patch is None:
                        continue
                    slot = dict(object_id=row["object_id"], target_depth=depth,
                                depth_tolerance=.025, y_hor_px=horizons[name],
                                background_key=name, synthetic_slot_id=sample, synthesis_class=row["cls"])
                    result, error = place_object_v02(rgb, road, slot, occupied, rng, patch, PLACEMENT)
                    if error:
                        failures.append(dict(sample=sample, background=name, reason=error))
                        logging.info("%s %s: %s", sample, name, error)
                        continue
                    meta = result["metadata"]
                    label = meta["yolo_label"]
                    (x1, y1, x2, y2), = labels(label, 1280, 720)
                    rendered_area = round(x2-x1)*round(y2-y1)
                    if size_group(rendered_area) != group:
                        failures.append(dict(sample=sample, background=name, reason="ACTUAL_SIZE_MISMATCH"))
                        logging.info("%s %s: actual size %s, expected %s", sample, name,
                                     size_group(rendered_area), group)
                        continue
                    bbox = meta["actual_bbox"]
                    assert max(abs(a-b) for a, b in zip((x1, y1, x2, y2), bbox)) < .01
                    baseline = alpha_composite_36d(rgb, patch, result["origin"])
                    shadow = add_contact_shadow_36d(rgb, bbox, road, occupied)
                    before = appearance(baseline, bbox)
                    target = reference.get(group)
                    strength = .25 if target is None or before["brightness_gap"] > target["brightness_gap"] else .12
                    sigma = .35 if target is None or before["sharpness"] <= target["sharpness"] else .55
                    noise_seed = int(rng.integers(2**63)) if full else None
                    noise_rng = np.random.default_rng(noise_seed) if full else rng
                    transformed = match_appearance_36d(patch, shadow, bbox, slot, noise_rng, strength, sigma)
                    final = alpha_composite_36d(shadow, transformed, result["origin"])
                    assert not np.array_equal(final, rgb)
                    used_objects.add(row["object_id"])
                    used_pairs.add((name, row["object_id"]))
                    if not sample.startswith("smoke_"):
                        background_counts[name] += 1
                    logging.info("%s group=%s background=%s object=%s background_retries=%s",
                                 sample, group, name, row["object_id"], retry)
                    return rgb, original, baseline, final, meta, dict(
                        group=group, area_px2=rendered_area, target_area=area, target_depth=depth,
                        source_object=row["source_image"], object_sha256=row["hash"],
                        color_strength=strength, blur_sigma=sigma, sensor_noise=True,
                        sensor_noise_seed=noise_seed, patch_origin=result["origin"],
                        source_image_member=images[name], source_label_member=source_labels[name],
                        shadow_pixel_changed=bool(np.any(shadow != rgb)), glare=False,
                        original_label_count=len(occupied), background_retries=retry)
                failures.append(dict(sample=sample, background=name, reason="BACKGROUND_RETRY"))
            raise RuntimeError(f"{sample}: exhausted background retries")

        for group in ("XS", "S"):
            synthesize(group, f"smoke_{group}")
        image_rows, object_rows, appearance_rows, geometry_rows, previews = [], [], [], [], []
        for group, pairs in geometry.items():
            geometry_rows.extend(dict(dataset="b1_train", group=group, area_px2=a, depth=d) for a, d in pairs)
        for group, metrics in measured.items():
            appearance_rows.extend(dict(dataset="b1_train", group=group, **m) for m in metrics)
        groups = [group for group, count in quotas.items() for _ in range(count)]
        if full:
            rng.shuffle(groups)
        for number, group in enumerate(groups, 1):
            sample = f"v1_{number:02d}"
            rgb, original, baseline, final, meta, extra = synthesize(group, sample)
            image_path = out/"images"/f"{sample}{suffix}"
            label_path = out/"labels"/f"{sample}.txt"
            save_image(image_path, final)
            separator = b"" if not original or original.endswith(b"\n") else b"\n"
            label_path.write_bytes(original + separator + meta["yolo_label"].encode() + b"\n")
            stored = label_path.read_bytes()
            assert stored.startswith(original)
            assert len(labels(stored.decode("utf-8-sig"), 1280, 720)) == extra["original_label_count"]+1
            if not full:
                x1, y1, x2, y2 = meta["actual_bbox"]
                preview = final.copy()
                cv2.rectangle(preview, (x1, y1), (x2-1, y2-1), (255, 220, 30), 2)
                cv2.putText(preview, f"{sample} {group}", (15, 36), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 220, 30), 2)
                save_image(out/"previews"/f"{sample}.jpg", preview)
                save_image(out/"comparisons"/f"{sample}.jpg", np.hstack([rgb, baseline, final]))
                previews.append(cv2.resize(preview, (320, 180), interpolation=cv2.INTER_AREA))
            image_rows.append(dict(sample=sample, image=image_path.name, label=label_path.name,
                                   background=meta["background_key"], original_labels_preserved=True,
                                   image_sha256=digest(image_path), label_sha256=digest(label_path)))
            object_rows.append(dict(sample=sample, **meta, **extra))
            for kind, image in (("before", baseline), ("after", final)):
                appearance_rows.append(dict(dataset=kind, sample=sample, group=group,
                                            **appearance(image, meta["actual_bbox"])))
            geometry_rows.append(dict(dataset="v1", sample=sample, group=group,
                                      area_px2=extra["area_px2"], depth=meta["actual_y_norm"]))
        assert Counter(row["group"] for row in object_rows) == quotas
        assert len(image_rows) == len(groups)
        assert full or len(background_counts) == len(groups)
        for dirname, extension in (("images", suffix), ("labels", ".txt")):
            assert {p.stem for p in (out/dirname).glob(f"*{extension}")} == {row["sample"] for row in image_rows}
        if not full:
            save_image(out/"contact_sheet.jpg", np.vstack([np.hstack(previews[i:i+4]) for i in range(0, 20, 4)]))
        for name, rows in (("image_manifest", image_rows), ("object_manifest", object_rows),
                           ("appearance_metrics", appearance_rows), ("geometry_metrics", geometry_rows),
                           ("retries", failures)):
            table(out/f"{name}.csv", rows)
        summary = dict(images=len(groups), actual_sizes=quotas, unique_backgrounds=len(background_counts), leakage_check="PASS", original_labels="PASS",
                       exposure_of_validation_or_test_to_calibration=False,
                       perspective_placement="TRAIN_DEPTH_AND_ROAD_MASK", calibration_approval=False,
                       real_appearance=reference, failed_attempts=len(failures),
                       background_retries=sum(row["background_retries"] for row in object_rows),
                       original_labels_preserved_count=sum(row["original_label_count"] for row in object_rows),
                       appearance_switches=dict(color_matching=True, contact_shadow=True,
                                                gaussian_blur=True, sensor_noise=True, artificial_glare=False),
                       shadows_with_pixel_changes=sum(row["shadow_pixel_changed"] for row in object_rows))
        for group in ("XS", "S"):
            summary[f"{group}_geometry"] = {
                dataset: dict(count=len(rows), median_area_px2=float(np.median([r["area_px2"] for r in rows])),
                              median_depth=float(np.median([r["depth"] for r in rows])))
                for dataset in ("b1_train", "v1")
                for rows in [[r for r in geometry_rows if r["dataset"] == dataset and r["group"] == group]]
            }
            summary[f"{group}_appearance"] = {
                dataset: {m: float(np.median([r[m] for r in appearance_rows
                                              if r["dataset"] == dataset and r["group"] == group]))
                          for m in ("sharpness", "brightness_gap")}
                for dataset in ("before", "after")
            }
        (out/"qc_summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, help="Local copy of the existing for_sumin.zip")
    parser.add_argument("--train-labels-zip", type=Path, help="Optional authoritative B1 label archive")
    parser.add_argument("--production", action="store_true", help="Generate only the 2,000-image main v1 archive")
    args = parser.parse_args()
    production = args.project_root/"synth"/"production"
    production.mkdir(parents=True, exist_ok=True)
    if args.production:
        staging = Path(tempfile.mkdtemp(prefix="rdd-v1-production-"))
        out = staging/"synthesis_v1_train_2000"
        archive = production/f"synthesis_v1_train_2000_{time.time_ns()}.zip"
    else:
        out = production/"v1_sample20_20261201"
    if out.exists():
        out = production/f"v1_sample20_20261201_{time.time_ns()}"
    out.mkdir()
    for name in (("images", "labels", "code") if args.production else ("images", "labels", "comparisons", "previews", "code")):
        (out/name).mkdir()
    for name in ("engine.py", "run.py", "README.md"):
        shutil.copyfile(Path(__file__).with_name(name), out/("README.md" if name == "README.md" else f"code/{name}"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out/"execution.log", encoding="utf-8"), logging.StreamHandler()])
    try:
        run(args, out)
    except Exception:
        logging.exception("Review batch failed; partial output retained at %s", out)
        raise
    logging.info("Verified all image and label pairs at %s", out)
    logging.shutdown()
    local_zip = Path(shutil.make_archive(str(out), "zip", root_dir=out))
    with ZipFile(local_zip) as zipped:
        assert zipped.testzip() is None
    if args.production:
        free = shutil.disk_usage(production).free
        if free < local_zip.stat().st_size:
            raise OSError(f"Drive space insufficient; verified ZIP retained at {local_zip}")
        temporary = archive.with_suffix(".uploading")
        with local_zip.open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 8*1024*1024)
        if digest(local_zip) != digest(temporary):
            raise OSError(f"Drive upload verification failed; local archive retained: {local_zip}")
        temporary.rename(archive)
        shutil.rmtree(staging)
        print(f"RDD_PRODUCTION_COMPLETE {archive}", flush=True)
    else:
        print(out)


if __name__ == "__main__":
    main()
