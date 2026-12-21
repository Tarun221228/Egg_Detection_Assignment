import argparse
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.classical_seg import contour_shape

# BGR colours, one per track id
PALETTE = [(0, 220, 0), (255, 140, 0), (0, 180, 255), (220, 50, 220), (255, 255, 0)]


def segment_video_eggs(frame_bgr):
    """Classical egg mask for video frames: bright (high L) and white (low S) blobs."""
    img_h, img_w = frame_bgr.shape[:2]
    blurred = cv2.GaussianBlur(frame_bgr, (7, 7), 0)

    l_chan = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)[:, :, 0]
    s_chan = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]
    raw_mask = np.where((l_chan >= 195) & (s_chan <= 75), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros((img_h, img_w), dtype=np.uint8)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # skip blobs touching the frame border (shirt, title cards)
        if x <= 2 or y <= 2 or (x + w) >= (img_w - 2) or (y + h) >= (img_h - 2):
            continue

        s = contour_shape(cnt, img_h * img_w)
        if (
            0.005 <= s["area_ratio"] <= 0.15
            and s["solidity"] >= 0.85
            and s["circularity"] >= 0.70
            and s["aspect"] >= 0.55
        ):
            cv2.drawContours(out, [cnt], -1, 255, thickness=cv2.FILLED)
    return out


def extract_egg_detections(frame_bgr):
    """One dict per egg: bbox (x, y, w, h), centroid (cx, cy) and contour."""
    mask = segment_video_eggs(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        m = cv2.moments(cnt)
        if m["m00"] == 0:
            continue
        centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        detections.append({"bbox": cv2.boundingRect(cnt), "centroid": centroid, "contour": cnt})
    return detections


def bbox_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def center_dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def update_track(track, det):
    track["bbox"] = det["bbox"]
    track["centroid"] = det["centroid"]
    track["contour"] = det["contour"]
    track["hits"] += 1
    track["missed"] = 0


class EggTracker:
    """Tracks are dicts: id, bbox, centroid, contour, hits, missed."""

    def __init__(self, max_dist=300.0, max_missed=240, min_hits=3):
        self.max_dist = max_dist  # max centroid jump (px) for a normal frame-to-frame match
        self.max_missed = max_missed  # frames a lost egg is kept (~10 s at 24 fps)
        self.min_hits = min_hits  # frames before a track is shown / allowed to re-identify
        self.next_id = 1
        self.tracks = []

    def new_track(self, det):
        self.tracks.append({"id": self.next_id, "hits": 1, "missed": 0, **det})
        self.next_id += 1

    def update(self, detections):
        matched_tracks, matched_dets = set(), set()

        # Step 1: Hungarian matching on (1 - box IoU) + normalised centroid distance
        if self.tracks and detections:
            cost = np.zeros((len(self.tracks), len(detections)), dtype=np.float32)
            dist = np.zeros_like(cost)
            for i, t in enumerate(self.tracks):
                for j, d in enumerate(detections):
                    dist[i, j] = center_dist(t["centroid"], d["centroid"])
                    cost[i, j] = (1.0 - bbox_iou(t["bbox"], d["bbox"])) + dist[i, j] / self.max_dist
            for i, j in zip(*linear_sum_assignment(cost)):
                if dist[i, j] <= self.max_dist:
                    update_track(self.tracks[i], detections[j])
                    matched_tracks.add(i)
                    matched_dets.add(j)

        # Step 2: re-identify eggs that were hidden (by the hand) and reappear far away.
        # Only established tracks, and no distance limit: nearest leftover detection wins.
        lost = [
            i
            for i, t in enumerate(self.tracks)
            if i not in matched_tracks and t["hits"] >= self.min_hits and t["missed"] > 0
        ]
        left = [j for j in range(len(detections)) if j not in matched_dets]
        if lost and left:
            cost = np.array(
                [[center_dist(self.tracks[i]["centroid"], detections[j]["centroid"]) for j in left]
                 for i in lost]
            )
            for r, c in zip(*linear_sum_assignment(cost)):
                update_track(self.tracks[lost[r]], detections[left[c]])
                matched_tracks.add(lost[r])
                matched_dets.add(left[c])

        # Step 3: age unmatched tracks, drop old ones, start tracks for new detections
        for i, t in enumerate(self.tracks):
            if i not in matched_tracks:
                t["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        for j, d in enumerate(detections):
            if j not in matched_dets:
                self.new_track(d)

        return self.tracks


def draw_tracks(frame_bgr, tracks, min_hits=3):
    vis = frame_bgr.copy()
    for t in tracks:
        if t["missed"] > 0 or t["hits"] < min_hits:
            continue
        color = PALETTE[(t["id"] - 1) % len(PALETTE)]
        x, y, w, h = t["bbox"]
        cv2.drawContours(vis, [t["contour"]], -1, color, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(vis, f"Egg #{t['id']}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-video", type=Path, default=Path("data/video/input.mp4"))
    parser.add_argument("--output-video", type=Path, default=Path("outputs/tracking/tracked.mp4"))
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    if not args.input_video.exists():
        print(f"Missing {args.input_video}")
        return

    cap = cv2.VideoCapture(str(args.input_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracker = EggTracker()
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tracks = tracker.update(extract_egg_detections(frame))
        writer.write(draw_tracks(frame, tracks, min_hits=tracker.min_hits))
        frame_idx += 1
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

    cap.release()
    writer.release()

    # OpenCV's mp4v plays badly in browsers; re-encode to H.264 if ffmpeg is installed
    if shutil.which("ffmpeg"):
        tmp = args.output_video.with_suffix(".h264.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.output_video),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(tmp)],
                       check=True)
        tmp.replace(args.output_video)

    print(f"Processed {frame_idx} frames | Unique egg IDs: {tracker.next_id - 1}")


if __name__ == "__main__":
    main()
