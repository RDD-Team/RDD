"""Mark the first visible frame and summarize RDD warning trials."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median


def latency(start, sent, received, displayed, ack, remote):
    if remote:
        # Forward and return transit times are each nonnegative. The receiver's
        # own monotonic interval is comparable as a duration across computers.
        lower = max(0, sent - start) + (displayed - received)
        upper = ack - start
    else:
        lower = upper = displayed - start
    return round(lower / 1e6, 3), round(upper / 1e6, 3)


def make_trial(args, results, warnings, acknowledgements):
    processed, skipped, sent, speed, decisions, _, visible_ns, visible_processed, fps = results
    first = args.first_visible_frame
    eligible = [(key, warning) for key, warning in warnings.items() if warning[0] >= first]
    confirmed = [(key, warning) for key, warning in eligible if key in acknowledgements]
    remote = args.rear_host is not None
    row = {
        "scene": args.scene,
        "file": args.video.name,
        "method": "two_pc_bounds" if remote else "one_pc",
        "device": args.device,
        "input_fps": round(fps, 3),
        "processing_fps": round(speed, 3),
        "processed_frames": processed,
        "skipped_frames": skipped,
        "first_visible_frame": first,
        "first_visible_s": round(first / fps, 4),
        "first_visible_processed": int(visible_processed),
        "in_lane_frames": decisions["IN LANE"],
        "udp_sent": sent,
        "udp_display_ack": len(acknowledgements),
        "warnings_before_visible": sent - len(eligible),
        "result": "displayed" if confirmed else "no_display_ack" if eligible else "no_warning",
        "warning_frame": "",
        "warning_video_s": "",
        "frame_gap": "",
        "skipped_appearance_to_warning": "",
        "trigger_ms_lower": "",
        "trigger_ms_upper": "",
        "visible_ms_lower": "",
        "visible_ms_upper": "",
    }
    if confirmed:
        key, (index, arrival, sent_ns, processed_since_appearance) = confirmed[0]
        ack_ns, received_ns, displayed_ns = acknowledgements[key]
        row["warning_frame"] = index
        row["warning_video_s"] = round(index / fps, 4)
        row["frame_gap"] = index - first
        row["skipped_appearance_to_warning"] = index - first + 1 - processed_since_appearance
        row["trigger_ms_lower"], row["trigger_ms_upper"] = latency(
            arrival, sent_ns, received_ns, displayed_ns, ack_ns, remote,
        )
        row["visible_ms_lower"], row["visible_ms_upper"] = latency(
            visible_ns, sent_ns, received_ns, displayed_ns, ack_ns, remote,
        )
    return row


def append_trial(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    has_header = path.exists() and path.stat().st_size > 0
    if has_header:
        with path.open(encoding="utf-8-sig", newline="") as source:
            if next(csv.reader(source)) != list(row):
                raise ValueError("기존 CSV의 열이 다릅니다. 다른 파일 경로를 지정해 주세요.")
    with path.open("a", encoding="utf-8-sig" if not has_header else "utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(row))
        if not has_header:
            writer.writeheader()
        writer.writerow(row)


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    for method, device in sorted({(row["method"], row["device"]) for row in rows}):
        group = [row for row in rows if (row["method"], row["device"]) == (method, device)]
        counts = Counter(row["result"] for row in group)
        displayed = [row for row in group if row["result"] == "displayed"]
        scenes = len({row["scene"] for row in group})
        detected_scenes = len({row["scene"] for row in displayed})
        print(f"[{method}, {device}] 경고 표시 {len(displayed)}/{len(group)}회 | 서로 다른 장면 {scenes}개 "
              f"(경고 표시 {detected_scenes}개)")
        print(f"경고 미발생 {counts['no_warning']}회 | 화면 확인 응답 없음 {counts['no_display_ack']}회")
        earlier = sum(int(row["warnings_before_visible"]) for row in group)
        if earlier:
            print(f"첫 등장 이전 경고 {earlier}건. 대상 장면과 경고를 영상에서 확인하세요.")
        if not displayed:
            continue
        for key, name in (("trigger", "경고 프레임 → 화면"), ("visible", "첫 등장 → 화면")):
            lower = [float(row[f"{key}_ms_lower"]) for row in displayed]
            upper = [float(row[f"{key}_ms_upper"]) for row in displayed]
            if method == "one_pc":
                print(f"{name} | 중앙값 {median(upper):.1f}ms | 최댓값 {max(upper):.1f}ms")
            else:
                print(f"{name} | 중앙값 {median(lower):.1f}~{median(upper):.1f}ms "
                      f"| 최댓값 {max(lower):.1f}~{max(upper):.1f}ms")


def mark_frame(video, start):
    import cv2

    title = "First visible frame - A/D: previous/next, J/L: -/+10, Enter: choose"
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"영상을 열 수 없어요. {video}")
        last = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        if last < 0:
            raise ValueError("영상의 전체 프레임 수를 읽을 수 없어요.")
        index = min(max(0, round(start * fps)), last)
        drawn_index = None
        while True:
            if index != drawn_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"{index}번 프레임을 읽을 수 없어요.")
                height, width = image.shape[:2]
                scale = min(1.0, 1000 / width, 680 / height)
                image = cv2.resize(image, None, fx=scale, fy=scale)
                cv2.rectangle(image, (0, 0), (305, 36), (20, 20, 20), -1)
                cv2.putText(image, f"Frame {index} | {index / fps:.3f}s", (9, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow(title, image)
                drawn_index = index
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return
            if key in (10, 13):
                print(f"--first-visible-frame {index}  (영상 {index / fps:.3f}초)")
                return
            index = min(max(0, index + {ord('a'): -1, ord('d'): 1, ord('j'): -10, ord('l'): 10}.get(key, 0)), last)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    marker = commands.add_parser("mark")
    marker.add_argument("video", type=Path)
    marker.add_argument("--near", type=float, default=0)
    summary = commands.add_parser("summary")
    summary.add_argument("csv", type=Path)
    args = parser.parse_args()
    if args.command == "mark":
        if not math.isfinite(args.near) or args.near < 0:
            parser.error("--near는 0 이상의 초 단위 숫자여야 해요.")
        mark_frame(args.video, args.near)
    else:
        summarize(args.csv)
