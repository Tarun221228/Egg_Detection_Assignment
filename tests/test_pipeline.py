"""Fast deterministic tests for pipeline contracts and invariants."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _synthetic_egg_image(width: int = 240, height: int = 180) -> tuple[np.ndarray, np.ndarray]:
    """Create a dark background with a bright oval egg and its ground-truth mask."""
    img = np.full((height, width, 3), 30, dtype=np.uint8)
    gt = np.zeros((height, width), dtype=np.uint8)
    center = (width // 2, height // 2)
    axes = (42, 30)
    cv2.ellipse(img, center, axes, 0, 0, 360, (235, 235, 235), -1)
    cv2.ellipse(gt, center, axes, 0, 0, 360, 255, -1)
    return img, gt


def test_src_modules_importable():
    import src.classical_seg  # noqa: F401
    import src.evaluate  # noqa: F401
    import src.sam_seg  # noqa: F401
    import src.split_data  # noqa: F401
    import src.track  # noqa: F401


def test_dev_eval_splits_disjoint_if_present():
    dev_file = ROOT / "data" / "splits" / "dev.txt"
    eval_file = ROOT / "data" / "splits" / "eval.txt"
    if not (dev_file.exists() and eval_file.exists()):
        return

    dev_items = {line.strip() for line in dev_file.read_text().splitlines() if line.strip()}
    eval_items = {line.strip() for line in eval_file.read_text().splitlines() if line.strip()}
    assert dev_items.isdisjoint(eval_items), "Data leakage: overlapping entries in dev and eval"


def test_sam_filter_keeps_egg_and_rejects_wall():
    from src.sam_seg import filter_egg_masks

    img, egg_gt = _synthetic_egg_image()
    egg_bool = egg_gt > 0
    wall_bool = np.ones_like(egg_bool)  # covers 100% of frame -> should be rejected
    ring_bool = np.zeros_like(egg_bool)  # bowl rim around the egg -> has a hole, rejected
    cv2.ellipse(ring_bool.view(np.uint8), (120, 90), (80, 70), 0, 0, 360, 1, -1)
    ring_bool &= ~egg_bool
    square_bool = np.zeros_like(egg_bool)  # keyboard key -> not ellipse-like, rejected
    square_bool[10:40, 10:40] = True

    masks = [egg_bool, wall_bool, ring_bool, square_bool]
    merged = filter_egg_masks(masks, img)

    assert merged.dtype == np.uint8
    assert set(np.unique(merged)).issubset({0, 255})
    assert np.array_equal(merged, egg_gt)


def test_split_groups_keeps_roboflow_variants_together(tmp_path: Path):
    from src.split_data import group_images, split_groups

    img, _ = _synthetic_egg_image()
    paths = []
    for idx in range(5):
        # Two augmented variants per base image with identical content
        for tag in ("aaa", "bbb"):
            p = tmp_path / f"egg_{idx}_jpg.rf.{tag}{idx}.jpg"
            cv2.imwrite(str(p), img if idx % 2 == 0 else 255 - img)
            paths.append(p)

    groups = group_images(paths, min_corr=1.1)  # >1 disables colour grouping: stems only
    dev, eval_split = split_groups(groups, dev_ratio=0.8, seed=42)

    assert set(dev).isdisjoint(set(eval_split))
    assert len(dev) + len(eval_split) == len(paths)
    # Every base stem must stay entirely in one split
    dev_bases = {p.name.split("_jpg.rf.")[0] for p in dev}
    eval_bases = {p.name.split("_jpg.rf.")[0] for p in eval_split}
    assert dev_bases.isdisjoint(eval_bases)


def test_classical_seg_and_metrics_on_synthetic_egg():
    from src.classical_seg import segment_egg_classical
    from src.evaluate import compute_metrics, error_overlay

    img, gt = _synthetic_egg_image()
    pred = segment_egg_classical(img)

    assert pred.shape == gt.shape
    assert pred.dtype == np.uint8
    assert set(np.unique(pred)).issubset({0, 255})

    metrics = compute_metrics(gt, pred)
    assert metrics["iou"] > 0.90
    assert metrics["dice"] > 0.95

    overlay = error_overlay(img, gt, pred)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8


def _det(x, y, w=30, h=20):
    cnt = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]])
    return {"bbox": (x, y, w, h), "centroid": (x + w / 2, y + h / 2), "contour": cnt}


def test_egg_tracker_preserves_ids_across_occlusion():
    from src.track import EggTracker

    tracker = EggTracker(max_dist=50.0, max_missed=3, min_hits=1)

    # Frame 1: two eggs appear -> IDs 1 and 2
    t1 = tracker.update([_det(10, 10), _det(100, 50)])
    assert [t["id"] for t in t1] == [1, 2]

    # Frame 2: egg #1 briefly occluded (only egg #2 detected, shifted slightly)
    t2 = tracker.update([_det(105, 52)])
    assert {t["id"]: t["missed"] for t in t2} == {1: 1, 2: 0}

    # Frame 3: egg #1 returns nearby -> keeps ID 1
    t3 = tracker.update([_det(14, 12), _det(108, 53)])
    assert sorted(t["id"] for t in t3) == [1, 2]
    assert tracker.next_id - 1 == 2


def test_egg_tracker_reassociates_after_long_hand_move():
    from src.track import EggTracker

    tracker = EggTracker(max_dist=50.0, max_missed=10, min_hits=2)
    tracker.update([_det(10, 10), _det(100, 10)])
    tracker.update([_det(10, 10), _det(100, 10)])
    # Hide egg #2 for 5 frames, then show it moved far away
    for _ in range(5):
        tracker.update([_det(10, 10)])
    tracks = tracker.update([_det(10, 10), _det(400, 10)])

    assert sorted(t["id"] for t in tracks) == [1, 2]
    assert tracker.next_id - 1 == 2


def test_egg_tracker_does_not_swap_when_both_eggs_are_hidden():
    from src.track import EggTracker

    tracker = EggTracker(max_dist=50.0, max_missed=50, min_hits=1)
    tracker.update([_det(200, 10), _det(600, 10)])  # egg 1 in the middle, egg 2 on the right

    # the hand carries egg 2 past egg 1 to the left: only small pieces of it are visible
    for x in range(500, 0, -100):
        tracker.update([_det(200, 10)], pieces=[_det(x, 100)])
    tracker.update([_det(200, 10)], pieces=[_det(80, 20)])
    # now egg 1 is covered too, then egg 2 appears on the left
    tracker.update([], pieces=[])
    tracks = tracker.update([_det(90, 10)])

    visible = [t["id"] for t in tracks if t["missed"] == 0]
    assert visible == [2]
