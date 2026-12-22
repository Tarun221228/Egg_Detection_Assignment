import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def contour_shape(cnt, img_area):
    """Simple shape numbers used to decide if a blob looks like an egg."""
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    _, _, w, h = cv2.boundingRect(cnt)
    return {
        "area_ratio": area / float(img_area),
        "circularity": (4.0 * np.pi * area / perim**2) if perim > 0 else 0.0,
        "solidity": (area / hull_area) if hull_area > 0 else 0.0,
        "aspect": (min(w, h) / max(w, h)) if max(w, h) > 0 else 0.0,
    }


def ellipse_fit_iou(cnt, shape):
    """IoU between a contour and the ellipse fitted to it (1.0 = perfect ellipse)."""
    if len(cnt) < 5:
        return 0.0
    blob = np.zeros(shape, np.uint8)
    ell = np.zeros(shape, np.uint8)
    cv2.drawContours(blob, [cnt], -1, 1, thickness=cv2.FILLED)
    cv2.ellipse(ell, cv2.fitEllipse(cnt), 1, thickness=-1)
    return (blob & ell).sum() / max(1, (blob | ell).sum())


def is_egg_shape(cnt, shape, min_ellipse, min_solidity):
    s = contour_shape(cnt, shape[0] * shape[1])
    if s["area_ratio"] < 0.005 or s["area_ratio"] > 0.60:
        return False
    if s["solidity"] < min_solidity:
        return False
    return ellipse_fit_iou(cnt, shape) >= min_ellipse


def find_egg_candidates(l_chan, edges, min_ellipse=0.88, min_solidity=0.92):
    """Threshold sweep: try many brightness levels and keep every egg-shaped blob.

    One global threshold fails because the egg merges with bright backgrounds.
    Removing edge pixels before finding blobs cuts the egg away from a background
    of the same brightness (the egg outline is still a visible edge).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates = []
    for t in range(90, 250, 10):
        mask = np.where(l_chan >= t, 255, 0).astype(np.uint8)
        mask[edges > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if is_egg_shape(cnt, l_chan.shape, min_ellipse, min_solidity):
                blob = np.zeros(l_chan.shape, np.uint8)
                cv2.drawContours(blob, [cnt], -1, 255, thickness=cv2.FILLED)
                blob = cv2.dilate(blob, kernel)  # give back the removed edge pixels
                candidates.append(blob)
    return candidates


def pick_eggs(candidates, shape):
    """Largest candidates first; skip any that mostly overlaps an egg already picked.

    The same egg shows up at many thresholds: the biggest version is the full egg
    just before it merges with the background, smaller ones are its bright core.
    """
    out = np.zeros(shape, np.uint8)
    for blob in sorted(candidates, key=cv2.countNonZero, reverse=True):
        overlap = cv2.countNonZero(cv2.bitwise_and(blob, out))
        if overlap <= 0.5 * cv2.countNonZero(blob):
            out[blob > 0] = 255
    return out


def grabcut_labels(mask, grow):
    """Starting guess for GrabCut: which pixels are surely / probably egg or background."""
    labels = np.full(mask.shape, cv2.GC_BGD, np.uint8)
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    labels[cv2.dilate(mask, ring) > 0] = cv2.GC_PR_BGD
    labels[mask > 0] = cv2.GC_PR_FGD
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    labels[dist > 0.5 * dist.max()] = cv2.GC_FGD  # centre of each blob is surely egg
    return labels


def fill_holes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def grabcut_refine(image_bgr, mask, grow=51, iters=5):
    """Refine the rough mask with GrabCut (colour models + graph cut) near its edge."""
    if mask.max() == 0:
        return mask
    labels = grabcut_labels(mask, grow)
    bg_model = np.zeros((1, 65))
    fg_model = np.zeros((1, 65))
    cv2.grabCut(image_bgr, labels, None, bg_model, fg_model, iters, cv2.GC_INIT_WITH_MASK)

    is_egg = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    out = np.where(is_egg, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    return fill_holes(out)


def segment_egg_classical(image_bgr):
    """Final Task 2 pipeline. Returns a uint8 mask, 0 = background, 255 = egg."""
    blurred = cv2.GaussianBlur(image_bgr, (7, 7), 0)
    l_chan = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)[:, :, 0]
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(cv2.Canny(l_chan, 20, 60), edge_kernel)

    candidates = find_egg_candidates(l_chan, edges)
    if not candidates:
        # nothing passed the strict shape test: try again with looser shape limits
        candidates = find_egg_candidates(l_chan, edges, min_ellipse=0.80, min_solidity=0.85)

    mask = pick_eggs(candidates, l_chan.shape)
    return grabcut_refine(image_bgr, mask)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval", "all"], default="dev")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/classical"))
    args = parser.parse_args()

    split_names = ["dev", "eval"] if args.split == "all" else [args.split]
    for split_name in split_names:
        split_file = args.splits_dir / f"{split_name}.txt"
        if not split_file.exists():
            print(f"Missing {split_file}")
            continue

        paths = [Path(line.strip()) for line in split_file.read_text().splitlines() if line.strip()]
        out_dir = args.output_dir / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(paths, desc=split_name):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            mask = segment_egg_classical(bgr)
            cv2.imwrite(str(out_dir / f"{img_path.stem}.png"), mask)


if __name__ == "__main__":
    main()
