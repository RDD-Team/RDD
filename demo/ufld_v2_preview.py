"""Draw the two ego-lane boundaries from UFLD v2 CULane ResNet18 on a video.

Model architecture and decoder based on cfzd/Ultra-Fast-Lane-Detection-v2.

MIT License
Copyright (c) 2022 zequn qin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18


INPUT_WIDTH = 1600
INPUT_HEIGHT = 320
ROW_ANCHORS = np.linspace(0.42, 1.0, 72)
ROW_CELLS = 200
COL_CELLS = 100
COL_ANCHORS = 81
LANE_COUNT = 4
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CulaneResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(weights=None)
        del self.model.fc
        self.pool = nn.Conv2d(512, 8, 1)
        features = (INPUT_HEIGHT // 32) * (INPUT_WIDTH // 32) * 8
        self.row_shape = (ROW_CELLS, len(ROW_ANCHORS), LANE_COUNT)
        self.exist_shape = (2, len(ROW_ANCHORS), LANE_COUNT)
        self.row_end = math.prod(self.row_shape)
        self.exist_start = self.row_end + COL_CELLS * COL_ANCHORS * LANE_COUNT
        outputs = self.exist_start + math.prod(self.exist_shape) + 2 * COL_ANCHORS * LANE_COUNT
        self.cls = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, 2048), nn.ReLU(),
            nn.Linear(2048, outputs),
        )

    def forward(self, image):
        backbone = self.model
        features = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(image))))
        features = backbone.layer1(features)
        features = backbone.layer2(features)
        features = backbone.layer3(features)
        features = backbone.layer4(features)
        scores = self.cls(self.pool(features).flatten(1))[0]
        location = scores[: self.row_end].reshape(self.row_shape)
        presence = scores[self.exist_start : self.exist_start + math.prod(self.exist_shape)]
        return location.cpu().numpy(), presence.reshape(self.exist_shape).cpu().numpy()


def preprocess(frame):
    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resized_height = int(INPUT_HEIGHT / 0.6)
    resized = rgb.resize((INPUT_WIDTH, resized_height), Image.Resampling.BILINEAR)
    crop = resized.crop((0, resized_height - INPUT_HEIGHT, INPUT_WIDTH, resized_height))
    normalized = (np.asarray(crop, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]))


def decode_lanes(location, presence, width, height, top_fraction):
    boundaries = []
    for lane_index in (1, 2):
        valid = np.flatnonzero(presence[1, :, lane_index] > presence[0, :, lane_index])
        points = []
        if len(valid) > len(ROW_ANCHORS) / 2:
            for index in valid:
                scores = location[:, index, lane_index]
                peak = scores.argmax()
                cells = np.arange(max(0, peak - 1), min(ROW_CELLS, peak + 2))
                weights = np.exp(scores[cells] - scores[peak])
                fraction = (np.average(cells, weights=weights) + 0.5) / (ROW_CELLS - 1)
                y = top_fraction + (1 - top_fraction) * ROW_ANCHORS[index]
                points.append((min(width - 1, int(fraction * width)),
                               min(height - 1, int(y * height))))
        boundaries.append(np.asarray(points, dtype=np.int32).reshape(-1, 2))
    return boundaries


class VehicleOcclusions:
    """Detect foreground vehicles and return their bounds in lane coordinates."""

    def __init__(self, weights, device):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        vehicle_names = {"car", "truck", "bus", "motorcycle"}
        self.classes = [index for index, name in self.model.names.items() if name in vehicle_names]
        if self.model.task != "detect" or not self.classes:
            raise ValueError("--vehicle-weights에는 차·트럭을 검출하는 COCO 모델을 지정해 주세요.")
        self.device = 0 if device == "cuda" else "cpu"

    def predict(self, frame, width, height):
        result = self.model.predict(frame, device=self.device, classes=self.classes, imgsz=640,
                                    conf=0.25, verbose=False)[0]
        return result.boxes.xyxyn.cpu().numpy() * (width, height, width, height)


def visible_lane(points, boxes, width, height):
    """Keep the near portion up to the first foreground obstruction."""
    if not len(points) or not len(boxes):
        return points
    x, y = points[:, 0, None], points[:, 1, None]
    pad_x, pad_y = 0.006 * width, 0.004 * height
    left, top, right, bottom = np.asarray(boxes).T
    covered = np.flatnonzero(np.any((left - pad_x <= x) & (x <= right + pad_x)
                                    & (top - pad_y <= y) & (y <= bottom + pad_y), axis=1))
    return points[covered[-1] + 1:] if len(covered) else points


class LaneStabilizer:
    """Reject discontinuities and reuse a recent boundary through brief occlusion."""

    max_hold = 1.0
    new_weight = 0.30
    confirm_frames = 3
    max_confirmation_gap = 0.35

    def __init__(self):
        self.previous = np.empty((0, 2), dtype=np.int32)
        self.observed_at = np.empty(0)
        self.last_accepted = None
        self.pending = None
        self.pending_frames = 0
        self.pending_at = None

    def update(self, points, width, height, seconds, occluders=()):
        points = self.trim_far_tip(visible_lane(points, occluders, width, height), width, height)
        if self.has_valid_shape(points, width, height):
            points = visible_lane(self.fit_curve(points, width), occluders, width, height)
        else:
            points = points[:0]
        valid = self.has_valid_shape(points, width, height)
        recent = seconds <= self.observed_at + self.max_hold + 1e-9
        self.previous = self.previous[recent]
        self.observed_at = self.observed_at[recent]

        matched = None
        if valid and len(self.previous):
            age = seconds - self.last_accepted
            # Allow slightly more movement between less frequent detections.
            max_shift = width * (0.02 + 0.10 * min(age, 0.1))
            matched = self.compare_and_smooth(points, self.previous, height, max_shift, 0.07 * width)

        if matched is None:
            self.update_pending(points if valid else None, width, height, seconds)
            if len(self.previous):
                return self.previous, True
            if not valid or (self.last_accepted is not None and self.pending_frames < self.confirm_frames):
                return points[:0], False
            matched = self.pending

        # Preserve uncovered ends only until their own observation timestamps expire.
        previous_y = self.previous[:, 1]
        above, below = previous_y < matched[0, 1], previous_y > matched[-1, 1]
        joined = np.concatenate((self.previous[above], matched, self.previous[below]))
        current_times = np.full(len(matched), seconds)
        fitted = self.fit_curve(joined, width)
        if len(fitted):
            self.previous = fitted
            self.observed_at = np.concatenate((self.observed_at[above], current_times,
                                               self.observed_at[below]))
        else:
            self.previous = matched
            self.observed_at = current_times
        self.last_accepted = seconds
        self.pending = None
        self.pending_frames = 0
        self.pending_at = None
        return self.previous, len(self.previous) > len(matched)

    def update_pending(self, points, width, height, seconds):
        if points is None:
            self.pending = None
            self.pending_frames = 0
            self.pending_at = None
            return
        matched = None
        if self.pending is not None and seconds - self.pending_at <= self.max_confirmation_gap:
            matched = self.compare_and_smooth(points, self.pending, height, 0.03 * width, 0.07 * width)
        if matched is None:
            self.pending = points
            self.pending_frames = 1
        else:
            self.pending = matched
            self.pending_frames += 1
        self.pending_at = seconds

    @staticmethod
    def fit_curve(points, width):
        """Fit a smooth curve within the sampled rows, downweighting isolated x errors."""
        x, y = points.T
        rows = 2.0 * (y - y[0]) / (y[-1] - y[0]) - 1.0
        weights = np.ones(len(y))
        noise = max(2.0, 0.004 * width)
        for _ in range(3):
            coefficients = np.polynomial.polynomial.polyfit(rows, x, 2, w=weights)
            fitted_x = np.polynomial.polynomial.polyval(rows, coefficients)
            residual = np.abs(x - fitted_x)
            weights = 1.0 / np.sqrt(np.maximum(1.0, residual / noise))
        if np.quantile(residual, 0.75) > max(5.0, 0.012 * width):
            return points[:0]
        fitted_x = np.clip(np.rint(fitted_x), 0, width - 1)
        return np.column_stack((fitted_x, y)).astype(np.int32)

    @staticmethod
    def trim_far_tip(points, width, height):
        """Keep the supported near portion when just the far tip bends away."""
        if len(points) < 9:
            return points
        xs, ys = points.T
        span = ys[-1] - ys[0]
        if span < 0.08 * height:
            return points
        # Scan toward the horizon using only the next few closer anchors.
        # The lower two thirds are left intact for the usual shape checks.
        far_end = min(np.searchsorted(ys, ys[0] + span / 3), len(points) - 5)
        for i in range(far_end - 1, -1, -1):
            near_y = ys[i + 1:i + 6]
            near_x = xs[i + 1:i + 6]
            steps = np.diff(near_y)
            gap = near_y[0] - ys[i]
            if np.any(steps <= 0) or gap <= 0:
                continue
            if gap > 0.045 * height:
                return points[i + 1:]
            slope = np.median(np.diff(near_x) / steps)
            if abs(xs[i] - (near_x[0] - slope * gap)) > width * 0.018:
                return points[i + 1:]
        return points

    @staticmethod
    def has_valid_shape(points, width, height):
        if len(points) < 5 or points[-1, 1] - points[0, 1] < 0.08 * height:
            return False
        dx = np.abs(np.diff(points[:, 0])) / width
        dy = np.diff(points[:, 1]) / height
        return bool(np.all(dx <= 0.035 + 1.6 * dy))

    @classmethod
    def compare_and_smooth(cls, points, previous, height, max_shift, max_line_shift):
        rows = points[:, 1]
        overlap = (rows >= previous[0, 1]) & (rows <= previous[-1, 1])
        if np.count_nonzero(overlap) < 5 or np.ptp(rows[overlap]) < 0.06 * height:
            return None
        previous_x = np.interp(rows[overlap], previous[:, 1], previous[:, 0])
        offsets = points[overlap, 0] - previous_x
        jumped = np.abs(offsets) > max_shift
        if np.quantile(np.abs(offsets), 0.8) > max_line_shift:
            return None
        if np.count_nonzero(jumped) <= len(offsets) // 3:
            offsets[jumped] = 0  # Keep only the rows with isolated jumps in place.
        else:
            offsets = np.clip(offsets, -max_shift, max_shift)
        smoothed = points.copy()
        smoothed[overlap, 0] = np.rint(previous_x + cls.new_weight * offsets).astype(np.int32)
        return smoothed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("weights", type=Path, help="Official culane_res18.pth checkpoint")
    parser.add_argument("--start", type=float, default=20.0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, default=5.0, help="Clip duration in seconds")
    parser.add_argument("--step", type=int, default=3, help="Test every Nth source frame")
    parser.add_argument("--crop-top", type=float, default=0.0,
                        help="Fraction of the frame height above the region to analyze")
    parser.add_argument("--lane-bottom", type=float, default=1.0,
                        help="Lowest row to draw, as a fraction of image height")
    parser.add_argument("--stabilize", action="store_true",
                        help="Smooth lane movement and hold missing boundary points for up to 1 second")
    parser.add_argument("--vehicle-weights", help="Optional COCO detector, e.g. yolo11s.pt, for vehicle occlusion")
    parser.add_argument("--output", type=Path, default=Path("results/ufld_v2_preview.mp4"))
    args = parser.parse_args()
    if not args.video.is_file() or not args.weights.is_file():
        parser.error("입력 영상과 공식 culane_res18.pth 파일 경로를 확인해 주세요.")
    if (not math.isfinite(args.start) or not math.isfinite(args.duration)
            or args.start < 0 or args.duration <= 0 or args.step < 1):
        parser.error("시작 초는 0 이상, 길이와 프레임 간격은 0보다 커야 해요.")
    if not 0 <= args.crop_top < 1:
        parser.error("--crop-top은 0 이상 1 미만으로 지정해 주세요.")
    if not args.crop_top < args.lane_bottom <= 1:
        parser.error("--lane-bottom은 --crop-top보다 크고 1 이하여야 해요.")
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() == args.video.resolve():
        parser.error("결과는 원본과 다른 .mp4 경로로 지정해 주세요.")

    capture = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            parser.error(f"영상을 열 수 없어요. {args.video}")
        first_frame = round(args.start * fps)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and first_frame >= frame_count:
            parser.error(f"시작 시간 {args.start:g}초가 영상 길이를 벗어나요.")
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

        torch.set_num_threads(min(4, torch.get_num_threads()))
        cv2.setNumThreads(2)
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        with torch.device("meta"):
            model = CulaneResNet18()
        weights = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
        model.load_state_dict(weights, assign=True)
        model.eval()

        args.output.parent.mkdir(parents=True, exist_ok=True)
        times_ms = []
        both_count = 0
        left_count, right_count = 0, 0
        use_stabilizer = args.stabilize or args.vehicle_weights is not None
        trackers = [LaneStabilizer(), LaneStabilizer()] if use_stabilizer else None
        vehicle_device = "cuda" if torch.cuda.is_available() else "cpu"
        vehicles = VehicleOcclusions(args.vehicle_weights, vehicle_device) if args.vehicle_weights else None
        held_count = 0
        drawn_both_count = 0
        total = max(1, round(args.duration * fps))
        with torch.inference_mode():
            for offset in range(total):
                if offset % args.step:
                    if not capture.grab():
                        break
                    continue
                ok, frame = capture.read()
                if not ok:
                    break
                src_height, src_width = frame.shape[:2]
                width = min(1280, src_width) // 2 * 2
                height = max(2, round(src_height * width / src_width / 2) * 2)
                crop_y = int(args.crop_top * src_height)
                seconds = (first_frame + offset) / fps
                started = perf_counter()
                location, presence = model(preprocess(frame[crop_y:]))
                lanes = decode_lanes(location, presence, width, height, crop_y / src_height)
                left, right = (len(lane) > 0 for lane in lanes)
                left_count += int(left)
                right_count += int(right)
                both_count += int(left and right)
                lanes = [points[points[:, 1] < args.lane_bottom * height] for points in lanes]
                occluders = vehicles.predict(frame, width, height) if vehicles else ()
                held = []
                if trackers:
                    for index, tracker in enumerate(trackers):
                        lanes[index], reused = tracker.update(lanes[index], width, height, seconds, occluders)
                        if reused:
                            held.append(("left", "right")[index])
                drawn = [visible_lane(points, occluders, width, height) for points in lanes]
                held_count += bool(held)
                both = all(len(points) >= 2 for points in drawn)
                drawn_both_count += int(both)
                times_ms.append((perf_counter() - started) * 1000)

                preview = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                for points, color in zip(drawn, ((50, 230, 120), (50, 185, 255))):
                    if len(points) >= 2:
                        cv2.polylines(preview, [points], False, color, 3, cv2.LINE_AA)
                status = "Both lines detected" if both else "Lane line missing"
                if held:
                    status = f"{status} | Held: {' / '.join(held)}"
                    if both:
                        status = f"Both lines shown | Held: {' / '.join(held)}"
                if any(len(shown) < len(points) for shown, points in zip(drawn, lanes)):
                    status += " | Vehicle occlusion"
                cv2.putText(preview, f"UFLD v2 | {seconds:.2f}s | {status}", (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
                if writer is None:
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / args.step, (width, height))
                    if not writer.isOpened():
                        parser.error(f"결과 영상을 만들 수 없어요. {args.output}")
                writer.write(preview)
        if not times_ms:
            parser.error("지정한 구간에서 읽을 수 있는 프레임이 없어요.")
        measured = times_ms[1:] or times_ms
        print(f"양쪽 차선 검출: {both_count}/{len(times_ms)} 프레임")
        print(f"차선별 검출: 왼쪽 {left_count}, 오른쪽 {right_count} 프레임")
        if trackers:
            print(f"안정화 후 양쪽 차선 표시: {drawn_both_count}/{len(times_ms)} 프레임")
            print(f"직전 경계 유지: {held_count} 프레임")
        print(f"차선 처리 중앙값: {median(measured):.1f} ms (영상 읽기·저장 제외)")
        print(f"결과 영상: {args.output.resolve()}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()



