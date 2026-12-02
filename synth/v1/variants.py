"""Validate the completed v1 archive and replay the three one-effect variants."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np

from engine import add_contact_shadow_36d, alpha_composite_36d, match_appearance_36d
from run import decode, digest, labels, member, patch_for, road_predictor

VARIANTS = ("no_color_matching", "no_sensor_noise", "no_gaussian_blur")
QUOTAS = {"XS": 291, "S": 1151, "M": 465, "L": 93}


def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(member(archive, name))))


def validate_base(archive):
    images = read_csv(archive, "image_manifest.csv")
    objects = read_csv(archive, "object_manifest.csv")
    summary = json.loads(member(archive, "qc_summary.json"))
    if (len(images) != 2000 or len(objects) != 2000 or
            Counter(row["group"] for row in objects) != QUOTAS or
            summary["leakage_check"] != "PASS" or summary["original_labels"] != "PASS"):
        raise ValueError("v1 production QC failed")
    objects_by_sample = {row["sample"]: row for row in objects}
    if len({row["sample"] for row in images}) != 2000 or set(objects_by_sample) != {row["sample"] for row in images}:
        raise ValueError("v1 manifest correspondence failed")
    for row in images:
        for directory, name in (("images", "image"), ("labels", "label")):
            content = archive.read(f"{directory}/{row[name]}")
            if hashlib.sha256(content).hexdigest() != row[name+"_sha256"]:
                raise ValueError(f"v1 {name} SHA-256 mismatch: {row['sample']}")
    return [(row, objects_by_sample[row["sample"]]) for row in images]


def generate(base, root):
    synth = root / "synth"
    production = base.parent
    with ZipFile(base) as archive, ZipFile(synth/"for_sumin.zip") as source, TemporaryDirectory(prefix="rdd-v1-variants-") as work:
        rows = validate_base(archive)
        config = json.loads(member(archive, "synthesis_config.json"))
        print("V1_QC_GATE_PASS 2000", flush=True)
        predict, revision, device = road_predictor()
        if revision != config["road_model_revision"] or device != config["device"]:
            raise ValueError("base road model revision or device changed")
        masks = {}
        for variant in VARIANTS:
            destination = production / f"{base.stem}_{variant}.zip"
            if destination.exists():
                with ZipFile(destination) as existing:
                    prior = json.loads(member(existing, "variant_config.json"))
                    if (prior["base_zip"] != base.name or prior["disabled_effect"] != variant
                            or prior["images"] != 2000 or existing.testzip() is not None):
                        raise ValueError(f"existing variant verification failed: {destination}")
                print(f"VARIANT_ALREADY_VERIFIED {destination}", flush=True)
                continue
            local = Path(work) / destination.name
            with ZipFile(local, "x", ZIP_DEFLATED, compresslevel=1) as output:
                for count, (image, obj) in enumerate(rows, 1):
                    name = image["background"]
                    rgb = cv2.cvtColor(decode(source.read(obj["source_image_member"])), cv2.COLOR_BGR2RGB)
                    if name not in masks:
                        masks[name] = np.packbits(predict(rgb))
                    road = np.unpackbits(masks[name]).reshape(rgb.shape[:2]).astype(bool)
                    bbox = tuple(json.loads(obj["actual_bbox"].replace("(", "[").replace(")", "]")))
                    origin = tuple(json.loads(obj["patch_origin"].replace("(", "[").replace(")", "]")))
                    patch = patch_for(synth/"object_bank_v1"/"objects"/f'{obj["object_id"]}.png',
                                      obj["object_sha256"], float(obj["target_area"]))
                    if patch is None or patch.shape[:2] != (int(obj["target_height"]), int(obj["target_width"])):
                        raise ValueError(f"patch replay mismatch: {obj['sample']}")
                    occupied = labels(source.read(obj["source_label_member"]).decode("utf-8-sig"), 1280, 720)
                    shadow = add_contact_shadow_36d(rgb, bbox, road, occupied)
                    strength = float(obj["color_strength"])
                    blur = float(obj["blur_sigma"])
                    seed = int(obj["sensor_noise_seed"])

                    def render(color, gaussian, noise=True):
                        adjusted = match_appearance_36d(patch, shadow, bbox, obj,
                            np.random.default_rng(seed), color, gaussian, enable_noise=noise)
                        final = alpha_composite_36d(shadow, adjusted, origin)
                        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(final, cv2.COLOR_RGB2BGR),
                                              [cv2.IMWRITE_JPEG_QUALITY, config["jpeg_quality"]])
                        if not ok:
                            raise OSError("JPEG encoding failed")
                        return jpg.tobytes()

                    if variant == VARIANTS[0] and hashlib.sha256(render(strength, blur)).hexdigest() != image["image_sha256"]:
                        raise ValueError(f"base pixel replay mismatch: {obj['sample']}")
                    data = render(0 if variant == VARIANTS[0] else strength,
                                  0 if variant == VARIANTS[2] else blur, variant != VARIANTS[1])
                    output.writestr(f'images/{image["image"]}', data)
                    output.writestr(f'labels/{image["label"]}', archive.read(f'labels/{image["label"]}'))
                    if count % 100 == 0:
                        print(f"VARIANT_PROGRESS {variant} {count}/2000", flush=True)
                output.writestr("variant_config.json", json.dumps(dict(
                    experiment="object-centric synthesis v1", base_zip=base.name, disabled_effect=variant, images=2000, labels_identical_to_base=True,
                    placement_and_seed_source="object_manifest.csv in base ZIP"), indent=2))
            with ZipFile(local) as verified:
                if len(verified.namelist()) != 4001 or verified.testzip() is not None:
                    raise ValueError(f"variant ZIP failed verification: {variant}")
            if shutil.disk_usage(production).free < local.stat().st_size:
                raise OSError(f"Drive space insufficient for {variant}")
            pending = destination.with_suffix(".uploading")
            with local.open("rb") as reader, pending.open("xb") as writer:
                shutil.copyfileobj(reader, writer, 8*1024*1024)
            if digest(local) != digest(pending):
                raise OSError(f"Drive copy hash mismatch for {variant}")
            pending.rename(destination)
            local.unlink()
            print(f"VARIANT_COMPLETE {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("project_root", type=Path)
    args = parser.parse_args()
    generate(args.base, args.project_root)
