"""Run the RDD replay with UFLD lanes and optional road-surface fallback."""

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import socket
from threading import Event, Thread
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np

from udp_warning_test import WARNING_TYPE
from rdd_latency import append_trial, make_trial


SECOND_NS = 1_000_000_000
MISSING_LANE_GRACE_SECONDS = 0.40
ROAD_CHECKPOINT = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
LANE_COLORS = ((50, 230, 120), (50, 185, 255))
BOX_COLORS = {True: (70, 90, 255), False: (110, 223, 135), None: (175, 181, 189)}


def fixed_boundaries(coords, width, height):
    top_left, top_right, top_y, bottom_left, bottom_right, bottom_y = coords
    return [np.array(((top_x * width, top_y * height), (bottom_x * width, bottom_y * height)))
            for top_x, bottom_x in ((top_left, bottom_left), (top_right, bottom_right))]


def inside_lane(x, y, lanes):
    if len(lanes) != 2 or any(len(line) < 2 or not line[0, 1] <= y <= line[-1, 1] for line in lanes):
        return None
    left, right = (float(np.interp(y, line[:, 1], line[:, 0])) for line in lanes)
    return left <= x <= right if left < right else None


def usable_lane_pair(lanes, width, height):
    if len(lanes) != 2 or any(len(line) < 2 for line in lanes):
        return False
    top = max(line[0, 1] for line in lanes)
    bottom = min(line[-1, 1] for line in lanes)
    if bottom - top < 0.06 * height:
        return False
    rows = np.linspace(top, bottom, 5)
    left, right = (np.interp(rows, line[:, 1], line[:, 0]) for line in lanes)
    return bool(np.all(left < right) and right[-1] - left[-1] >= 0.035 * width)


def connected_road(mask):
    """Keep the road component that reaches the center of the near windshield."""
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), dtype=np.uint8))
    height, width = mask.shape
    count, components, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    near_center = components[round(0.70 * height):, round(0.35 * width):round(0.65 * width)]
    votes = np.bincount(near_center.ravel(), minlength=count)
    votes[0] = 0
    votes[stats[:, cv2.CC_STAT_AREA] < 0.04 * mask.size] = 0
    winner = int(votes.argmax())
    return components == winner if votes[winner] else np.zeros_like(mask, dtype=bool)


class RoadZone:
    def __init__(self, roi, road, sidewalk):
        self.roi = roi
        self.road = road
        self.sidewalk = sidewalk & ~road

    def contains(self, x, y):
        left, top, right, bottom = self.roi
        if not (left <= x < right and top <= y < bottom):
            return None
        x, y = int(x) - left, int(y) - top
        # Check the ground directly under the bottom center of the box.
        sample = np.s_[y:min(y + 4, bottom - top), max(0, x - 3):min(x + 4, right - left)]
        road = self.road[sample]
        sidewalk = self.sidewalk[sample]
        if road.mean() > 0.5:
            return True
        if sidewalk.mean() > 0.5:
            return False
        return None

    def draw(self, frame):
        left, top, right, bottom = self.roi
        window = frame[top:bottom, left:right]
        overlay = window.copy()
        overlay[self.road] = (80, 210, 90)
        overlay[self.sidewalk] = (200, 125, 230)
        cv2.addWeighted(overlay, 0.34, window, 0.66, 0, dst=window)


class RoadSegmenter:
    def __init__(self, torch, device, roi):
        from transformers import SegformerForSemanticSegmentation

        self.torch = torch
        self.device = device
        self.roi = roi
        print("차도·인도 분할 모델 불러오는 중", flush=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(ROAD_CHECKPOINT).to(device).eval()
        label_ids = {label.lower(): key for key, label in self.model.config.id2label.items()}
        self.road_id = label_ids["road"]
        self.sidewalk_id = label_ids["sidewalk"]
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def segment(self, frame):
        height, width = frame.shape[:2]
        left, top, right, bottom = (round(fraction * dimension)
                                    for fraction, dimension in zip(self.roi, (width, height, width, height)))
        crop = frame[top:bottom, left:right]
        crop_height, crop_width = crop.shape[:2]
        if min(crop_height, crop_width) < 2:
            raise ValueError("전방 화면 범위가 너무 작아요. --road-roi를 확인해 주세요.")
        scale = min(1.0, 768 / max(crop_width, crop_height))
        input_width = max(32, round(crop_width * scale / 32) * 32)
        input_height = max(32, round(crop_height * scale / 32) * 32)
        resized = cv2.resize(crop, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = np.ascontiguousarray(((rgb - self.mean) / self.std).transpose(2, 0, 1)[None])
        with self.torch.inference_mode():
            logits = self.model(pixel_values=self.torch.from_numpy(normalized).to(self.device)).logits
            logits = self.torch.nn.functional.interpolate(
                logits, size=(crop_height, crop_width), mode="bilinear", align_corners=False,
            )
            labels = logits.argmax(dim=1)[0].cpu().numpy()
        return RoadZone((left, top, right, bottom),
                        connected_road(labels == self.road_id), labels == self.sidewalk_id)


def draw_detections(frame, lanes, boxes, road_zone=None, *, displayed_lanes=None):
    height, width = frame.shape[:2]
    if road_zone is not None:
        road_zone.draw(frame)
    for line, color in zip(lanes if displayed_lanes is None else displayed_lanes, LANE_COLORS):
        if len(line) >= 2:
            cv2.polylines(frame, [np.rint(line).astype(np.int32)], False, color, 3, cv2.LINE_AA)

    decisions = []
    for (left, top, right, bottom), confidence in zip(
        boxes.xyxyn.cpu().tolist(), boxes.conf.cpu().tolist(),
    ):
        x, y = (left + right) * width / 2, bottom * height
        inside = road_zone.contains(x, y) if road_zone is not None else inside_lane(x, y, lanes)
        decisions.append(inside)
        color = BOX_COLORS[inside]
        cv2.rectangle(frame, (round(left * width), round(top * height)),
                      (round(right * width), round(bottom * height)), color, 2)
        cv2.circle(frame, (round(x), round(y)), 5, color, -1, cv2.LINE_AA)
        cv2.putText(frame, f"debris {confidence:.2f}", (round(left * width), max(18, round(top * height) - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    if True in decisions:
        return "IN LANE"
    if None in decisions:
        return "LANE UNKNOWN"
    if decisions:
        return "OUTSIDE LANE"
    return "NO DEBRIS"


def video_frames(capture, first, end, fps, started_ns, stopped, process_all):
    """Replay against the video clock, or read every frame for diagnosis."""
    index = first
    while not stopped.is_set() and (end is None or index < end):
        if process_all:
            arrival_ns = perf_counter_ns()
        else:
            elapsed = max(0, perf_counter_ns() - started_ns)
            target = max(index, first + int(elapsed * fps / SECOND_NS))
            if end is not None:
                target = min(target, end - 1)
            arrival_ns = started_ns + round((target - first) * SECOND_NS / fps)
            delay_s = max(0, (arrival_ns - perf_counter_ns()) / SECOND_NS)
            if stopped.wait(delay_s):
                return
            while index < target:
                if stopped.is_set() or not capture.grab():
                    return
                index += 1
        ready, frame = capture.read()
        if not ready:
            return
        yield index, arrival_ns, frame
        index += 1


def run_sender(args, sender, address, stopped, previews, events, warnings):
    try:
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA용 PyTorch가 필요합니다.")
        from ultralytics import YOLO

        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
        print(f"실행 장치: {torch.cuda.get_device_name(device) if args.device == 'cuda' else 'CPU'}", flush=True)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cv2.setNumThreads(2)
        debris_model = YOLO(str(args.weights))
        if debris_model.task != "detect" or 0 not in debris_model.names:
            raise ValueError("낙하물 클래스 0이 있는 팀 B1 가중치를 지정해 주세요.")

        road_model = RoadSegmenter(torch, device, args.road_roi) if args.road_roi is not None else None
        lane_model = None
        vehicle_model = None
        if args.lane_weights:
            from ufld_v2_preview import (
                CulaneResNet18, LaneStabilizer, VehicleOcclusions, decode_lanes, preprocess, visible_lane,
            )

            checkpoint = torch.load(args.lane_weights, map_location="cpu", weights_only=True)
            with torch.device("meta"):
                lane_model = CulaneResNet18()
            state = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
            lane_model.load_state_dict(state, assign=True)
            lane_model.to(device).eval()
            del checkpoint, state
            trackers = [LaneStabilizer(), LaneStabilizer()]
            if args.vehicle_weights:
                vehicle_model = VehicleOcclusions(args.vehicle_weights, args.device)

        def predict_debris(frame):
            yolo_device = 0 if args.device == "cuda" else "cpu"
            return debris_model.predict(frame, device=yolo_device, classes=[0], imgsz=1280, conf=0.21,
                                        iou=0.7, max_det=300, verbose=False)[0].boxes

        capture = cv2.VideoCapture(str(args.video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"영상을 열 수 없어요. {args.video}")
            first = round(args.start * fps)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 0 and first >= frame_count:
                raise ValueError("시작 시간이 영상 길이를 벗어나요.")
            end = frame_count if frame_count > 0 else None
            if args.duration is not None:
                segment_end = first + max(1, round(args.duration * fps))
                end = min(end, segment_end) if end is not None else segment_end
            visible = args.first_visible_frame
            if visible is not None and (visible < first or (end is not None and visible >= end)):
                raise ValueError("첫 등장 프레임이 재생 구간 안에 있어야 합니다.")

            if first:
                capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            ok, first_image = capture.read()
            if not ok:
                raise ValueError("선택한 구간의 첫 프레임을 읽을 수 없어요.")
            src_height, src_width = first_image.shape[:2]
            crop_y = int(args.crop_top * src_height)
            width = min(1024, src_width)
            height = max(1, round(src_height * width / src_width))
            predict_debris(first_image)
            if vehicle_model is not None:
                vehicle_model.predict(first_image, width, height)
            if road_model is not None:
                road_model.segment(cv2.resize(first_image, (width, height), interpolation=cv2.INTER_AREA))
            if lane_model is not None:
                with torch.inference_mode():
                    lane_model(preprocess(first_image[crop_y:]).to(device))
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError("영상 시작 위치로 되돌아갈 수 없어요.")

            processed = skipped = sent = 0
            decisions = Counter()
            decisions_by_area = Counter()
            first_seen = {}
            warning_areas = {}
            previous_index = first - 1
            warning_active = False
            visible_processed = False
            processed_since_appearance = 0
            lanes_missing_since = None
            started_ns = perf_counter_ns()
            visible_ns = None if visible is None else started_ns + round((visible - first) * SECOND_NS / fps)
            for index, arrival_ns, frame in video_frames(
                    capture, first, end, fps, started_ns, stopped, args.process_all,
            ):
                video_time = index / fps
                boxes = predict_debris(frame)
                preview = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                lanes = ()
                occluders = ()
                if lane_model is not None:
                    with torch.inference_mode():
                        location, presence = lane_model(preprocess(frame[crop_y:]).to(device))
                    raw_lanes = decode_lanes(location, presence, width, height, crop_y / src_height)
                    if vehicle_model is not None:
                        occluders = vehicle_model.predict(frame, width, height)
                    lanes = [tracker.update(points[points[:, 1] < args.lane_bottom * height],
                                            width, height, video_time, occluders)[0]
                             for tracker, points in zip(trackers, raw_lanes)]
                elif args.fixed_lane:
                    lanes = fixed_boundaries(args.fixed_lane, width, height)

                road_zone = None
                area = "lane"
                if road_model is not None:
                    if lane_model is None:
                        area = "road_surface"
                    elif usable_lane_pair(lanes, width, height):
                        lanes_missing_since = None
                    else:
                        if lanes_missing_since is None:
                            lanes_missing_since = video_time
                        if video_time - lanes_missing_since >= MISSING_LANE_GRACE_SECONDS:
                            area = "road_surface"
                        lanes = ()
                    if area == "road_surface":
                        lanes = ()
                        road_zone = road_model.segment(preview)

                displayed_lanes = None
                if len(occluders):
                    displayed_lanes = [visible_lane(line, occluders, width, height) for line in lanes]
                status = draw_detections(preview, lanes, boxes, road_zone, displayed_lanes=displayed_lanes)
                decisions[status] += 1
                decisions_by_area[area, status] += 1
                first_seen.setdefault((area, status), video_time)
                processed += 1
                visible_processed |= index == visible
                if visible is not None and index >= visible:
                    processed_since_appearance += 1
                skipped += index - previous_index - 1
                previous_index = index
                elapsed_s = (perf_counter_ns() - started_ns) / SECOND_NS
                previews.append((preview, status, video_time, processed / max(elapsed_s, 0.001), area))

                if status == "IN LANE" and not warning_active:
                    warning_id = uuid4().hex
                    warning = {
                        "type": WARNING_TYPE,
                        "warning_id": warning_id,
                        "sent_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        "source": "demo",
                        "frame_arrival_ns": arrival_ns,
                        "video_time_s": round(video_time, 3),
                    }
                    if area == "road_surface":
                        warning.update(area_mode="road_surface", on_road=True)
                    else:
                        warning["in_ego_lane"] = True
                    packet = json.dumps(warning).encode("utf-8")
                    warnings[warning_id] = (index, arrival_ns, perf_counter_ns(), processed_since_appearance)
                    warning_areas[index] = area
                    sender.sendto(packet, address)
                    sent += 1
                    area_label = "차도" if area == "road_surface" else "차로"
                    print(f"[송신] 영상 {video_time:.2f}초 | {area_label} 안 낙하물", flush=True)
                if status != "LANE UNKNOWN":
                    warning_active = status == "IN LANE"

            elapsed_s = (perf_counter_ns() - started_ns) / SECOND_NS
            results = (processed, skipped, sent, processed / max(elapsed_s, 0.001),
                       decisions, first_seen, visible_ns, visible_processed, fps)
            events.put(("finished", (results, decisions_by_area, warning_areas)))
        finally:
            capture.release()
    except Exception as error:
        events.put(("error", f"{type(error).__name__}: {error}"))


def valid_warning(message):
    try:
        warning = json.loads(message)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(warning, dict) or warning.get("type") != WARNING_TYPE:
        return None
    warning_id = warning.get("warning_id")
    present = (warning.get("on_road") is True if warning.get("area_mode") == "road_surface"
               else warning.get("in_ego_lane") is True)
    if not present or not isinstance(warning_id, str) or len(warning_id) != 32:
        return None
    return warning


def front_panel(frame, status, finished=False):
    width, video_height = 800, 450
    panel = np.full((video_height + 70, width, 3), (34, 25, 17), dtype=np.uint8)
    if frame is not None:
        frame_height, frame_width = frame.shape[:2]
        scale = min(width / frame_width, video_height / frame_height)
        image = cv2.resize(frame, (round(frame_width * scale), round(frame_height * scale)),
                           interpolation=cv2.INTER_AREA)
        height, image_width = image.shape[:2]
        x = (width - image_width) // 2
        y = 46 + (video_height - height) // 2
        panel[y:y + height, x:x + image_width] = image
    cv2.putText(panel, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, (245, 245, 245), 2, cv2.LINE_AA)
    footer = "Playback finished   |   Esc to close" if finished else "Esc to close"
    cv2.putText(panel, footer, (16, video_height + 63), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (210, 210, 210), 1, cv2.LINE_AA)
    return panel


def rear_panel(status, detail, alert=False):
    panel = np.full((206, 390, 3), (34, 25, 17), dtype=np.uint8)
    background = (56, 44, 169) if alert else (59, 45, 30)
    cv2.rectangle(panel, (12, 12), (378, 136), background, -1)
    cv2.putText(panel, status, (25, 82), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, detail, (25, 173), cv2.FONT_HERSHEY_SIMPLEX,
                0.61, (235, 225, 215), 1, cv2.LINE_AA)
    return panel


def poll_rear(receiver, title, count):
    try:
        packet, source = receiver.recvfrom(4096)
        received = perf_counter_ns()
    except BlockingIOError:
        return count, False
    warning = valid_warning(packet)
    if warning is None:
        return count, False
    count += 1
    detail = f"Warning {count}   |   Video {warning.get('video_time_s')}s"
    cv2.imshow(title, rear_panel("ROAD DEBRIS AHEAD", detail, alert=True))
    close = (cv2.waitKey(1) & 0xFF) == 27
    displayed = perf_counter_ns()
    reply = json.dumps({"type": "display_ack", "warning_id": warning["warning_id"],
                        "received_ns": received, "displayed_ns": displayed}).encode("utf-8")
    receiver.sendto(reply, source)
    return count, close


def collect_acks(sender, address, warnings, acknowledgements, local):
    while True:
        try:
            packet, source = sender.recvfrom(4096)
            now = perf_counter_ns()
        except BlockingIOError:
            return
        if source != address:
            continue
        try:
            reply = json.loads(packet)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(reply, dict) or reply.get("type") != "display_ack":
            continue
        key = reply.get("warning_id")
        received, displayed = reply.get("received_ns"), reply.get("displayed_ns")
        if (not isinstance(key, str) or key not in warnings or key in acknowledgements
                or type(received) is not int or type(displayed) is not int or not 0 < received <= displayed):
            continue
        _, arrival, sent, _ = warnings[key]
        if displayed - received > now - sent:
            continue
        acknowledgements[key] = (now, received, displayed)
        if local:
            print(f"[수신 화면] 프레임 입력 → 화면 갱신 {(displayed - arrival) / 1e6:.1f} ms", flush=True)


def show_receiver(args):
    title = "RDD - Rear vehicle"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind((args.listen_host, args.udp_port))
        receiver.setblocking(False)
        cv2.imshow(title, rear_panel("WAITING FOR UDP", f"UDP port {args.udp_port}"))
        count = 0
        try:
            while (cv2.waitKey(10) & 0xFF) != 27 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
                count, close = poll_rear(receiver, title, count)
                if close:
                    break
        finally:
            cv2.destroyAllWindows()
    return 0


def show_demo(args):
    stopped = Event()
    previews = deque(maxlen=1)
    events = SimpleQueue()
    warnings = {}
    acknowledgements = {}
    rear_count = 0
    finished = None
    report_at = None
    has_error = False
    front_title = "RDD - Front vehicle"
    rear_title = "RDD - Rear vehicle"
    road_enabled = args.road_roi is not None
    auto_area = road_enabled and args.lane_weights is not None
    area_labels = {"lane": "차로", "road_surface": "차도"}
    road_status = {"IN LANE": "ON ROAD", "OUTSIDE LANE": "ON SIDEWALK",
                   "LANE UNKNOWN": "ROAD UNKNOWN", "NO DEBRIS": "NO DEBRIS"}

    with (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver):
        local = args.rear_host is None
        host = "127.0.0.1" if local else args.rear_host
        # Windows requires a local address before polling for ACKs.
        sender.bind(("127.0.0.1" if local else "0.0.0.0", 0))
        sender.setblocking(False)
        if local:
            receiver.bind((host, args.udp_port))
            receiver.setblocking(False)
        address = (host, args.udp_port)
        front_frame = None
        front_status = "Loading B1 and area models..."
        worker = Thread(target=run_sender, args=(args, sender, address, stopped, previews, events, warnings),
                        daemon=True)
        cv2.namedWindow(front_title, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.imshow(front_title, front_panel(front_frame, front_status))
            cv2.moveWindow(front_title, 15, 60)
            if local:
                cv2.imshow(rear_title, rear_panel("WAITING FOR UDP", f"{host}:{args.udp_port}"))
                cv2.moveWindow(rear_title, 835, 60)
            titles = (front_title, rear_title) if local else (front_title,)
            worker.start()
            while (cv2.waitKey(10) & 0xFF) != 27:
                # A closed window can report a negative property or raise a backend error.
                try:
                    if any(cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                           for title in titles):
                        break
                except cv2.error:
                    break

                try:
                    event, details = events.get_nowait()
                except Empty:
                    event, details = None, None

                if previews:
                    front_frame, status, seconds, fps, area = previews.popleft()
                    if area == "road_surface":
                        status = road_status[status]
                    area_name = "ROAD SURFACE" if area == "road_surface" else "LANE"
                    mode = "   |   DIAGNOSTIC" if args.process_all else ""
                    front_status = f"{area_name}  |  {status}  |  {seconds:.2f}s  |  {fps:.2f} FPS{mode}"
                    cv2.imshow(front_title, front_panel(front_frame, front_status))

                if local:
                    rear_count, close = poll_rear(receiver, rear_title, rear_count)
                    if close:
                        break
                collect_acks(sender, address, warnings, acknowledgements, local)

                if stopped.is_set():
                    break
                if event == "error":
                    has_error = True
                    cv2.imshow(front_title, front_panel(front_frame, "Demo stopped. See terminal."))
                    print(f"[오류] {details}", flush=True)
                if event == "finished":
                    finished, decisions_by_area, warning_areas = details
                    report_at = perf_counter_ns() + SECOND_NS
                if finished is not None and (len(acknowledgements) >= finished[2] or perf_counter_ns() >= report_at):
                    processed, skipped, sent, fps, decisions, first_seen, *_ = finished
                    cv2.imshow(front_title, front_panel(front_frame, front_status, finished=True))
                    if local and not rear_count:
                        cv2.imshow(rear_title, rear_panel("NO WARNING RECEIVED", "Playback finished"))
                    print(f"처리 {processed}프레임 | 건너뜀 {skipped}프레임 | 처리 FPS {fps:.2f}", flush=True)
                    print(f"B1 검출 {processed - decisions['NO DEBRIS']}프레임", flush=True)
                    for area, label in area_labels.items():
                        if not any(key[0] == area for key in decisions_by_area):
                            continue
                        print(f"{label} 안 {decisions_by_area[area, 'IN LANE']} | "
                              f"{label} 밖 {decisions_by_area[area, 'OUTSIDE LANE']} | "
                              f"{label} 판정 불가 {decisions_by_area[area, 'LANE UNKNOWN']}", flush=True)
                        for status, suffix in (("IN LANE", "안 판정"), ("OUTSIDE LANE", "밖 판정"),
                                               ("LANE UNKNOWN", "판정 불가")):
                            if (area, status) in first_seen:
                                print(f"첫 {label} {suffix} — 영상 {first_seen[area, status]:.2f}초", flush=True)
                    print(f"UDP 송신 {sent}건 | 수신 화면 확인 {len(acknowledgements)}건", flush=True)
                    if args.process_all:
                        print("모든 프레임을 순서대로 검사한 결과입니다. 실시간 재생 성능은 기본 모드에서 측정합니다.",
                              flush=True)
                    if args.csv is not None:
                        row = make_trial(args, finished, warnings, acknowledgements)
                        if auto_area:
                            row["area_mode"] = "auto"
                            row["in_lane_frames"] = decisions_by_area["lane", "IN LANE"]
                            row["on_road_frames"] = decisions_by_area["road_surface", "IN LANE"]
                            row["warning_area"] = warning_areas.get(row["warning_frame"], "")
                        elif road_enabled:
                            row["area_mode"] = "road_surface"
                            row["on_road_frames"] = row.pop("in_lane_frames")
                        append_trial(args.csv, row)
                        if row["result"] == "displayed":
                            for label, key in (("경고 프레임", "trigger"), ("첫 등장 프레임", "visible")):
                                lower, upper = row[f"{key}_ms_lower"], row[f"{key}_ms_upper"]
                                estimate = f"{upper:.1f}" if local else f"{lower:.1f}~{upper:.1f}"
                                print(f"{label} → 화면 갱신 {estimate} ms", flush=True)
                        print(f"CSV 기록 완료 — {args.csv}", flush=True)
                    finished = None
        finally:
            stopped.set()
            if worker.ident is not None:
                worker.join(timeout=2)
            cv2.destroyAllWindows()
    return int(has_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("weights", type=Path, nargs="?", help="B1 YOLO .pt file")
    parser.add_argument("--lane-weights", type=Path, help="UFLD v2 culane_res18.pth file")
    parser.add_argument("--vehicle-weights", help="Optional COCO detector, e.g. yolo11s.pt, for vehicle occlusion")
    parser.add_argument("--fixed-lane", nargs=6, type=float,
                        metavar=("TOP_L", "TOP_R", "TOP_Y", "BOTTOM_L", "BOTTOM_R", "BOTTOM_Y"))
    parser.add_argument("--road-roi", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Normalized windshield crop for road segmentation or UFLD fallback")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--crop-top", type=float, default=0.0)
    parser.add_argument("--lane-bottom", type=float, default=1.0)
    parser.add_argument("--udp-port", type=int, default=5005)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--receiver", action="store_true")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--rear-host", help="Rear computer IPv4 on your local network")
    parser.add_argument("--scene")
    parser.add_argument("--first-visible-frame", type=int)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--process-all", action="store_true",
                        help="Inspect every frame in order without real-time skipping")
    args = parser.parse_args()

    if not 1 <= args.udp_port <= 65535:
        parser.error("--udp-port는 1~65535 범위여야 해요.")
    if args.receiver:
        try:
            raise SystemExit(show_receiver(args))
        except (OSError, cv2.error) as error:
            parser.exit(1, f"수신 창을 열지 못했어요. {error}\n")
    if args.video is None or args.weights is None or not (args.lane_weights or args.fixed_lane or args.road_roi):
        parser.error("영상과 B1 가중치에 더해 --lane-weights, --fixed-lane, --road-roi 중 하나를 지정해 주세요.")
    if args.fixed_lane and (args.lane_weights or args.road_roi):
        parser.error("--fixed-lane은 --lane-weights 또는 --road-roi와 함께 사용할 수 없어요.")
    if args.vehicle_weights and not args.lane_weights:
        parser.error("--vehicle-weights에는 --lane-weights를 함께 지정해 주세요.")
    if args.csv is not None and (not args.scene or args.first_visible_frame is None or args.process_all):
        parser.error("CSV 측정은 기본 재생 모드에서 --scene과 --first-visible-frame을 함께 지정해 주세요.")
    if args.rear_host:
        try:
            socket.inet_pton(socket.AF_INET, args.rear_host)
        except OSError:
            parser.error("--rear-host는 뒤차 PC의 IPv4 주소를 지정해 주세요.")
    files = [args.video, args.weights] + ([args.lane_weights] if args.lane_weights else [])
    for path in files:
        if not path.is_file():
            parser.error(f"파일이 없어요. {path}")
    if args.weights.suffix.lower() != ".pt":
        parser.error("B1 가중치는 .pt 파일이어야 해요.")
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start는 0 이상의 초 단위 숫자여야 해요.")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration은 0보다 큰 초 단위 숫자여야 해요.")
    if not 0 <= args.crop_top < args.lane_bottom <= 1:
        parser.error("--crop-top과 --lane-bottom은 0 ≤ crop-top < lane-bottom ≤ 1이어야 해요.")
    if args.fixed_lane:
        tl, tr, ty, bl, br, by = args.fixed_lane
        if not (0 <= tl < tr <= 1 and 0 <= bl < br <= 1 and 0 <= ty < by <= 1):
            parser.error("--fixed-lane 좌표는 0~1 범위에서 왼쪽 < 오른쪽, 상단 < 하단이어야 해요.")
    if args.road_roi is not None:
        left, top, right, bottom = args.road_roi
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            parser.error("--road-roi 좌표는 0~1 범위에서 왼쪽 < 오른쪽, 상단 < 하단이어야 해요.")
    try:
        raise SystemExit(show_demo(args))
    except (OSError, cv2.error) as error:
        parser.exit(1, f"데모를 열지 못했어요. {error}\n")


if __name__ == "__main__":
    main()
