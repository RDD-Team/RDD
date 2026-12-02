# Functions from RDD notebooks 05 (cell 28) and 03 (cell 140).

import math
import cv2
import numpy as np

def bbox_conflict_v02(
    bbox,
    other,
    gap=2,
):

    x1, y1, x2, y2 = bbox
    a1, b1, a2, b2 = other

    separated = (
        x2 + gap <= a1
        or a2 + gap <= x1
        or y2 + gap <= b1
        or b2 + gap <= y1
    )

    return not separated

def bbox_to_label_v02(
    bbox,
    width=1280,
    height=720,
):

    x1, y1, x2, y2 = bbox

    assert 0 <= x1 < x2 <= width
    assert 0 <= y1 < y2 <= height

    bw = x2 - x1
    bh = y2 - y1

    assert min(bw, bh) >= 4

    xc = (x1 + x2) / 2 / width
    yc = (y1 + y2) / 2 / height

    return (
        f"0 {xc:.8f} {yc:.8f} "
        f"{bw / width:.8f} "
        f"{bh / height:.8f}"
    )

def normalize_road_mask_v02(value):

    # Accept an ndarray or a dictionary containing
    # an explicitly named road mask.

    if isinstance(value, dict):

        candidates = [
            name for name in [
                "road_mask",
                "refined_mask",
                "raw_mask",
                "mask",
            ]
            if name in value
        ]

        if not candidates:

            raise RuntimeError(
                "Road mask dictionary schema unknown: "
                f"{list(value.keys())}"
            )

        value = value[candidates[0]]

    mask = np.asarray(value)

    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]

    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[:, :, 0]

    assert mask.ndim == 2, (
        f"Unexpected mask shape: {mask.shape}"
    )

    assert np.isfinite(mask).all()

    unique = np.unique(mask)

    # Do not interpret semantic class IDs as binary masks.

    if not np.isin(
        unique,
        [0, 1, 255],
    ).all():

        raise RuntimeError(
            f"Unexpected mask values: {unique[:20]}"
        )

    mask = (mask > 0).astype(np.uint8)

    if mask.shape != (720, 1280):

        mask = cv2.resize(
            mask,
            (1280, 720),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask.astype(bool)

def place_object_v02(
    rgb,
    road_mask,
    slot,
    occupied_boxes,
    rng,
    patch,
    cfg,
):

    H, W = rgb.shape[:2]

    oid = str(slot["object_id"])
    target_h, target_w = patch.shape[:2]

    assert patch.dtype == np.uint8
    assert patch.ndim == 3
    assert patch.shape[2] == 4

    ph, pw = patch.shape[:2]

    alpha = (
        patch[:, :, 3]
        >= cfg["alpha_threshold"]
    )

    ys, xs = np.where(alpha)

    if len(xs) == 0:

        return None, "EMPTY_RESIZED_ALPHA"

    ax1 = int(xs.min())
    ay1 = int(ys.min())
    ax2 = int(xs.max()) + 1
    ay2 = int(ys.max()) + 1

    actual_w = ax2 - ax1
    actual_h = ay2 - ay1

    if min(actual_w, actual_h) < 4:

        return None, "DEGENERATE_RESIZED_BBOX"

    # Ground-contact pixels are the lowest foreground
    # pixels in each occupied alpha column.

    ground_x = np.unique(xs)

    ground_y = np.array([
        np.max(ys[xs == x])
        for x in ground_x
    ])

    horizon = float(slot["y_hor_px"])

    if not np.isfinite(horizon):

        return None, "INVALID_HORIZON"

    horizon = float(
        np.clip(horizon, 0, H - 1)
    )

    low_confidence = False
    road_y, road_x = np.where(road_mask)
    depth = (road_y + 1 - horizon) / (H - horizon)
    indices = np.flatnonzero(
        (depth > 0) & (np.abs(depth - slot["target_depth"]) <= slot["depth_tolerance"])
    )
    if not len(indices):
        return None, "NO_ROAD_AT_CALIBRATED_DEPTH"

    for attempt, idx in enumerate(
        rng.choice(indices, min(len(indices), cfg["maximum_attempts_per_slot"]), replace=False), 1
    ):
        center_x = int(road_x[idx])
        bottom_y = int(road_y[idx]) + 1

        origin_x = (
            center_x
            - (ax1 + ax2) // 2
        )

        origin_y = bottom_y - ay2

        # Full patch must remain inside the image.

        if (
            origin_x < 0
            or origin_y < 0
            or origin_x + pw > W
            or origin_y + ph > H
        ):
            continue

        bbox = (
            origin_x + ax1,
            origin_y + ay1,
            origin_x + ax2,
            origin_y + ay2,
        )

        if any(

            bbox_conflict_v02(
                bbox,
                other,
                cfg["minimum_bbox_gap"],
            )

            for other in occupied_boxes
        ):
            continue

        local_road = road_mask[
            origin_y:origin_y + ph,
            origin_x:origin_x + pw,
        ]

        road_coverage = float(
            local_road[alpha].mean()
        )

        if road_coverage < cfg[
            "minimum_road_coverage"
        ]:
            continue

        contact_coverage = float(

            road_mask[
                origin_y + ground_y,
                origin_x + ground_x,
            ].mean()
        )

        if contact_coverage < cfg[
            "minimum_ground_contact_coverage"
        ]:
            continue

        label = bbox_to_label_v02(
            bbox,
            W,
            H,
        )

        actual_long = max(
            actual_w,
            actual_h,
        )

        actual_y_norm = (
            (bbox[3] - horizon)
            / max(1.0, H - horizon)
        )

        return {

            "origin": (origin_x, origin_y),

            "metadata": {

                "background_key":
                    str(slot["background_key"]),

                "synthetic_slot_id":
                    str(slot["synthetic_slot_id"]),

                "object_id": oid,

                "synthesis_class":
                    str(slot["synthesis_class"]),

                "actual_bbox": bbox,

                "target_width": target_w,
                "target_height": target_h,

                "actual_width": actual_w,
                "actual_height": actual_h,
                "actual_long_side": actual_long,

                "preferred_size_achieved":
                    16 <= actual_long <= 32,

                "road_coverage": road_coverage,

                "ground_contact_coverage":
                    contact_coverage,

                "actual_y_norm":
                    float(actual_y_norm),

                "low_confidence_horizon":
                    low_confidence,

                "placement_mode": "TRAIN_DEPTH_AND_ROAD_MASK",

                "attempts": attempt,

                "yolo_label": label,

                "placement_status": "PLACED",
            },

        }, None

    return None, "PLACEMENT_ATTEMPTS_EXHAUSTED"

def clip_bbox_36d(box, W, H):

    x1, y1, x2, y2 = map(int, box)

    return (
        max(0, min(W, x1)),
        max(0, min(H, y1)),
        max(0, min(W, x2)),
        max(0, min(H, y2)),
    )

def local_ring_pixels_36d(
    rgb,
    box,
    scale=1.5
):

    H, W = rgb.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    bw = (x2 - x1) * scale
    bh = (y2 - y1) * scale

    outer = clip_bbox_36d(
        (
            math.floor(cx - bw / 2),
            math.floor(cy - bh / 2),
            math.ceil(cx + bw / 2),
            math.ceil(cy + bh / 2),
        ),
        W, H
    )

    ox1, oy1, ox2, oy2 = outer

    patch = rgb[oy1:oy2, ox1:ox2]

    mask = np.ones(
        patch.shape[:2],
        dtype=bool
    )

    mask[
        y1 - oy1:y2 - oy1,
        x1 - ox1:x2 - ox1
    ] = False

    return patch[mask]

def match_appearance_36d(
    rgba,
    background,
    box,
    slot,
    rng,
    color_strength,
    blur_sigma,
    enable_noise=True,
):

    output = rgba.copy()

    rgb = output[:, :, :3].astype(np.float32)

    alpha = output[:, :, 3]

    foreground_mask = alpha >= 128

    assert foreground_mask.any()

    ring = local_ring_pixels_36d(
        background,
        box,
        scale=1.5
    )

    if len(ring) < 4:

        x1, y1, x2, y2 = box

        ring = background[
            y1:y2, x1:x2
        ].reshape(-1, 3)

    bg_mean = ring.mean(axis=0)

    fg_mean = rgb[foreground_mask].mean(axis=0)

    bg_std = ring.std(axis=0)

    fg_std = rgb[foreground_mask].std(axis=0)

    # Moderate local color and brightness adaptation.
    gain = np.clip(
        (bg_std + 5) / (fg_std + 5),
        0.75,
        1.25
    )

    color_matched = (
        (rgb - fg_mean) * gain
        + fg_mean
        + color_strength * (bg_mean - fg_mean)
    )

    if color_strength > 0:

        rgb = color_matched

    # Weak sensor noise, estimated from the background ring.
    sigma = float(np.clip(bg_std.mean() * 0.025, 0.3, 1.5))
    if enable_noise:
        rgb += rng.normal(0, sigma, size=rgb.shape)

    rgb = np.clip(rgb, 0, 255)

    # Mild blur for distant objects.
    # Preserve the original alpha geometry.
    if (
        blur_sigma > 0
        and min(rgb.shape[:2]) >= 5
    ):

        a = alpha.astype(np.float32) / 255

        blurred_rgb = cv2.GaussianBlur(
            rgb * a[:, :, None],
            (3, 3),
            blur_sigma
        )

        blurred_alpha = cv2.GaussianBlur(
            a,
            (3, 3),
            blur_sigma
        )

        rgb = blurred_rgb / np.maximum(
            blurred_alpha[:, :, None],
            1e-6
        )

    output[:, :, :3] = np.clip(
        rgb, 0, 255
    ).astype(np.uint8)

    return output

def add_contact_shadow_36d(
    rgb,
    box,
    road_mask,
    protected_boxes=None,
    strength=0.12
):

    H, W = rgb.shape[:2]

    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    if min(bw, bh) < 6:
        return rgb.copy()

    shadow = np.zeros(
        (H, W),
        dtype=np.float32
    )

    center = (
        int((x1 + x2) / 2),
        min(H - 1, y2 - 1)
    )

    axes = (
        max(1, int(bw * 0.45)),
        max(1, int(bh * 0.07))
    )

    cv2.ellipse(
        shadow,
        center,
        axes,
        0, 0, 360,
        1.0,
        -1
    )

    shadow = cv2.GaussianBlur(
        shadow,
        (0, 0),
        sigmaX=max(0.6, bw * 0.04)
    )

    shadow *= (road_mask > 0)

    for protected in protected_boxes or []:

        px1, py1, px2, py2 = clip_bbox_36d(
            protected, W, H
        )

        shadow[py1:py2, px1:px2] = 0

    result = (
        rgb.astype(np.float32)
        * (1 - strength * shadow[:, :, None])
    )

    return np.clip(result, 0, 255).astype(np.uint8)

def alpha_composite_36d(
    background,
    patch,
    origin
):

    result = background.copy()

    x, y = map(int, origin)

    h, w = patch.shape[:2]

    H, W = result.shape[:2]

    assert 0 <= x < x + w <= W
    assert 0 <= y < y + h <= H

    region = result[
        y:y + h,
        x:x + w
    ].astype(np.float32)

    alpha = (
        patch[:, :, 3:4]
        .astype(np.float32)
        / 255
    )

    foreground = (
        patch[:, :, :3]
        .astype(np.float32)
    )

    blended = (
        foreground * alpha
        + region * (1 - alpha)
    )

    result[
        y:y + h,
        x:x + w
    ] = np.clip(
        blended, 0, 255
    ).round().astype(np.uint8)

    return result
