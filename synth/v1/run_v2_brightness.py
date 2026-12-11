"""Replay no_sensor_noise and change only synthetic foreground luminance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np

from engine import (add_contact_shadow_36d, alpha_composite_36d,
                    local_ring_pixels_36d, match_appearance_36d)
from run import decode, digest, labels, member, patch_for, road_predictor
from variants import validate_base

TARGET = 7.7
MAX_OFFSET = 48


def box_tuple(text):
    return tuple(json.loads(text.replace("(", "[").replace(")", "]")))


def signed_gap(rgb, box):
    x0, y0, x1, y1 = box
    ring = local_ring_pixels_36d(rgb, box, scale=1.5)
    inside = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    around = cv2.cvtColor(ring.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY)
    return float(inside.mean() - around.mean())


def replay(root, base, control, out, limit):
    synth = root / "synth"
    with ZipFile(base) as original, ZipFile(control) as baseline, ZipFile(synth/"for_sumin.zip") as source:
        entries = validate_base(original)
        config = json.loads(member(original, "synthesis_config.json"))
        comparison = json.loads(member(baseline, "variant_config.json"))
        if comparison["base_zip"] != base.name or comparison["disabled_effect"] != "no_sensor_noise":
            raise ValueError("Incorrect brightness experiment control")
        predict, revision, device = road_predictor()
        if (revision, device) != (config["road_model_revision"], config["device"]):
            raise ValueError("Road predictor runtime differs from v1")
        masks = {}
        metrics = []
        selected = entries if limit is None else entries[:limit]
        with ZipFile(out, "x", ZIP_DEFLATED, compresslevel=1) as archive:
            for count, (image, obj) in enumerate(selected, 1):
                rgb = cv2.cvtColor(decode(source.read(obj["source_image_member"])), cv2.COLOR_BGR2RGB)
                name = image["background"]
                if name not in masks:
                    masks[name] = np.packbits(predict(rgb))
                road = np.unpackbits(masks[name]).reshape(rgb.shape[:2]).astype(bool)
                box = box_tuple(obj["actual_bbox"])
                origin = box_tuple(obj["patch_origin"])
                patch = patch_for(synth/"object_bank_v1"/"objects"/f'{obj["object_id"]}.png',
                                  obj["object_sha256"], float(obj["target_area"]))
                if patch is None or patch.shape[:2] != (int(obj["target_height"]), int(obj["target_width"])):
                    raise ValueError(f"Object manifest mismatch: {obj['sample']}")
                occupied = labels(source.read(obj["source_label_member"]).decode("utf-8-sig"), 1280, 720)
                shadow = add_contact_shadow_36d(rgb, box, road, occupied)
                adjusted = match_appearance_36d(patch, shadow, box, obj,
                    np.random.default_rng(int(obj["sensor_noise_seed"])), float(obj["color_strength"]),
                    float(obj["blur_sigma"]), enable_noise=False)

                def render(offset):
                    foreground = adjusted.copy()
                    if offset:
                        foreground[:, :, :3] = np.clip(adjusted[:, :, :3].astype(np.int16) + offset, 0, 255)
                    merged = alpha_composite_36d(shadow, foreground, origin)
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(merged, cv2.COLOR_RGB2BGR),
                                          [cv2.IMWRITE_JPEG_QUALITY, config["jpeg_quality"]])
                    if not ok:
                        raise OSError("JPEG encode failed")
                    return jpg.tobytes()

                image_path = f'images/{image["image"]}'
                label_path = f'labels/{image["label"]}'
                old = baseline.read(image_path)
                if render(0) != old or baseline.read(label_path) != original.read(label_path):
                    raise ValueError(f"Control replay failed: {obj['sample']}")
                before = signed_gap(cv2.cvtColor(decode(old), cv2.COLOR_BGR2RGB), box)
                best = (abs(TARGET-before), old, before, 0)
                if obj["group"] in ("XS", "S"):
                    low, high = -MAX_OFFSET, MAX_OFFSET
                    for _ in range(7):
                        if low > high or best[0] < 0.25:
                            break
                        offset = (low+high)//2
                        data = render(offset)
                        after = signed_gap(cv2.cvtColor(decode(data), cv2.COLOR_BGR2RGB), box)
                        if abs(TARGET-after) < best[0]:
                            best = (abs(TARGET-after), data, after, offset)
                        if after < TARGET:
                            low = offset+1
                        else:
                            high = offset-1
                archive.writestr(image_path, best[1])
                archive.writestr(label_path, baseline.read(label_path))
                metrics.append(dict(image=image["image"], group=obj["group"], old=before,
                                    new=best[2], offset=best[3], changed=best[1]!=old,
                                    sha256=hashlib.sha256(best[1]).hexdigest()))
                if count % 50 == 0 or count == len(selected):
                    print(f"BRIGHTNESS_PROGRESS {count}/{len(selected)}", flush=True)
            small = [row for row in metrics if row["group"] in ("XS", "S")]
            summary = dict(images=len(selected), control=control.name, base_zip=base.name,
                           jpeg_quality=config["jpeg_quality"], target_signed_gap=TARGET,
                           control_replay_byte_exact=len(selected), labels_byte_exact=len(selected),
                           small_count=len(small), changed=sum(r["changed"] for r in metrics),
                           before_mean=float(np.mean([r["old"] for r in small])) if small else None,
                           after_mean=float(np.mean([r["new"] for r in small])) if small else None)
            archive.writestr("variant_config.json", json.dumps(dict(summary, per_image=metrics), indent=2))
        with ZipFile(out) as verified:
            if verified.testzip() is not None or len(verified.namelist()) != 2*len(selected)+1:
                raise ValueError("Invalid output ZIP")
        print("BRIGHTNESS_COMPLETE", json.dumps(summary), out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "control", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    replay(args.root, args.base, args.control, args.out, args.limit)
