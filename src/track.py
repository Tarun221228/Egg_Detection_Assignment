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


def white_mask(frame_bgr):
    """Bright (high L) and white (low S) pixels."""
    blurred = cv2.GaussianBlur(frame_bgr, (7, 7), 0)
    l_chan = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)[:, :, 0]
    s_chan = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]
    return np.where((l_chan >= 195) & (s_chan <= 75), 255, 0).astype(np.uint8)


def segment_video_eggs(raw_mask):
    """Keep only the egg-shaped blobs of the white mask."""
    img_h, img_w = raw_mask.shape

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


def find_blobs(mask, min_area=1):
    """One dict per blob: bbox (x, y, w, h), centroid (cx, cy) and contour."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for cnt in contours:
        m = cv2.moments(cnt)
        if m["m00"] < min_area:
            continue
        centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        blobs.append({"bbox": cv2.boundingRect(cnt), "centroid": centroid, "contour": cnt})
    return blobs


def detect_eggs(frame_bgr):
    """Returns full eggs, and loose white pieces (an egg partly covered by fingers)."""
    mask = white_mask(frame_bgr)
    eggs = find_blobs(segment_video_eggs(mask))
    pieces = find_blobs(mask, min_area=2500)
    return eggs, pieces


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
    track["seen_now"] = True


class EggTracker:
    """Tracks are dicts: id, bbox, centroid, contour, hits, missed, seen_now."""

    def __init__(self, max_dist=300.0, max_missed=240, min_hits=3, reach=150.0):
        self.max_dist = max_dist  # max centroid jump (px) for a normal frame-to-frame match
        self.max_missed = max_missed  # frames a lost egg is kept (~10 s at 24 fps)
        self.min_hits = min_hits  # frames before a track is shown / allowed to re-identify
        self.reach = reach  # how far (px) a hidden egg's white piece can move in one frame
        self.next_id = 1
        self.tracks = []

    def update(self, detections, pieces=()):
        """Match this frame's detections to the known eggs. Call once per frame."""
        for t in self.tracks:
            t["seen_now"] = False
        left = self.match_nearby(detections)
        left = self.match_hidden(left)
        self.remove_old_tracks()
        for det in left:
            self.add_track(det)
        self.follow_hidden(pieces)
        return self.tracks

    def match_nearby(self, detections):
        """Step 1: Hungarian matching on (1 - box IoU) + centroid distance."""
        if not self.tracks or not detections:
            return detections
        cost = np.zeros((len(self.tracks), len(detections)))
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                dist = center_dist(t["centroid"], d["centroid"])
                cost[i, j] = (1.0 - bbox_iou(t["bbox"], d["bbox"])) + dist / self.max_dist

        used = []
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            t, d = self.tracks[i], detections[j]
            if center_dist(t["centroid"], d["centroid"]) <= self.max_dist:
                update_track(t, d)
                used.append(j)
        return [d for j, d in enumerate(detections) if j not in used]

    def match_hidden(self, detections):
        """Step 2: eggs hidden by the hand can reappear far away, so no distance limit."""
        hidden = []
        for t in self.tracks:
            if not t["seen_now"] and t["missed"] > 0 and t["hits"] >= self.min_hits:
                hidden.append(t)
        if not hidden or not detections:
            return detections
        cost = np.zeros((len(hidden), len(detections)))
        for i, t in enumerate(hidden):
            for j, d in enumerate(detections):
                cost[i, j] = center_dist(t["centroid"], d["centroid"])

        used = []
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            update_track(hidden[i], detections[j])
            used.append(j)
        return [d for j, d in enumerate(detections) if j not in used]

    def remove_old_tracks(self):
        """Step 3: count missed frames and forget eggs that are gone for too long."""
        for t in self.tracks:
            if not t["seen_now"]:
                t["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]

    def follow_hidden(self, pieces):
        """Step 4: keep the position of a hidden egg fresh using its visible white pieces.

        Without this, the two eggs swap IDs when the hand moves one and then covers both.
        """
        visible = [t for t in self.tracks if t["seen_now"]]
        free = []
        for p in pieces:
            on_visible_egg = False
            for t in visible:
                if center_dist(p["centroid"], t["centroid"]) <= 60:
                    on_visible_egg = True
            if not on_visible_egg:
                free.append(p)

        for t in self.tracks:
            if t["seen_now"] or not free:
                continue
            distances = [center_dist(p["centroid"], t["centroid"]) for p in free]
            nearest = int(np.argmin(distances))
            if distances[nearest] <= self.reach:
                piece = free.pop(nearest)
                t["bbox"] = piece["bbox"]  # position only: the egg still counts as missed
                t["centroid"] = piece["centroid"]

    def add_track(self, det):
        track = {"id": self.next_id, "hits": 0}
        update_track(track, det)
        self.tracks.append(track)
        self.next_id += 1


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
        eggs, pieces = detect_eggs(frame)
        tracks = tracker.update(eggs, pieces)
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
