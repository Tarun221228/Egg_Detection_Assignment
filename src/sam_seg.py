import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from tqdm import tqdm

from src.classical_seg import contour_shape

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def build_mask_generator(checkpoint, model_type="vit_b", points_per_side=24):
    # MPS is skipped: SamAutomaticMaskGenerator builds float64 point tensors, which MPS rejects
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=points_per_side,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
        min_mask_region_area=400,
    )


def mask_metrics(mask, image_bgr):
    """Shape and colour numbers for one SAM mask (bool array)."""
    u8 = np.ascontiguousarray(mask, dtype=np.uint8) * 255  # SAM masks can be non-contiguous
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    stats = contour_shape(cnt, mask.shape[0] * mask.shape[1])

    filled = np.zeros_like(u8)
    cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
    # a ring (e.g. bowl rim around the egg) has a big hole inside its outline
    stats["fill"] = mask.sum() / max(1, (filled > 0).sum())

    # how close the outline is to a fitted ellipse (keyboard keys / squares score ~0.8)
    stats["ellipse_iou"] = 0.0
    if len(cnt) >= 5:
        ell = np.zeros_like(u8)
        cv2.ellipse(ell, cv2.fitEllipse(cnt), 255, thickness=-1)
        inter = ((ell > 0) & (filled > 0)).sum()
        union = ((ell > 0) | (filled > 0)).sum()
        stats["ellipse_iou"] = inter / max(1, union)

    # eggs are white/cream: low saturation
    sat = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    stats["mean_sat"] = float(sat[mask].mean())
    return stats


def is_egg(stats):
    return (
        stats is not None
        and 0.02 <= stats["area_ratio"] <= 0.50
        and stats["solidity"] >= 0.90
        and stats["circularity"] >= 0.65
        and stats["aspect"] >= 0.50
        and stats["fill"] >= 0.90
        and stats["ellipse_iou"] >= 0.88
        and stats["mean_sat"] <= 80
    )


def filter_egg_masks(masks, image_bgr):
    """Merge every SAM mask that looks like an egg into one 0/255 mask."""
    out = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for m in masks:
        if is_egg(mask_metrics(m, image_bgr)):
            out[m] = 255
    return out


def load_or_run_sam(generator, image_bgr, cache_path):
    """Raw SAM masks are slow (~16 s/image on CPU), so save them once and reuse."""
    if cache_path.exists():
        data = np.load(cache_path)
        h, w = data["shape"]
        bits = np.unpackbits(data["bits"], axis=1)[:, : h * w]
        return [b.reshape(h, w).astype(bool) for b in bits]

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    masks = [m["segmentation"] for m in generator.generate(rgb)]
    flat = np.array([m.flatten() for m in masks]) if masks else np.zeros((0, 1), bool)
    np.savez_compressed(
        cache_path, bits=np.packbits(flat, axis=1), shape=np.array(image_bgr.shape[:2])
    )
    return masks


def make_overlay(image_bgr, mask, alpha=0.55):
    overlay = image_bgr.copy()
    red = np.zeros_like(image_bgr)
    red[:, :, 2] = 255
    fg = mask > 0
    if np.any(fg):
        overlay[fg] = cv2.addWeighted(image_bgr[fg], 1 - alpha, red[fg], alpha, 0)
    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sam"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/sam_vit_b_01ec64.pth"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    images = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found in {args.input_dir}")
        return

    if args.limit > 0:
        images = images[: args.limit]

    mask_dir = args.output_dir / "masks"
    overlay_dir = args.output_dir / "overlays"
    raw_dir = args.output_dir / "raw"
    for d in (mask_dir, overlay_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    generator = build_mask_generator(args.checkpoint)
    for img_path in tqdm(images, desc="SAM"):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        raw_masks = load_or_run_sam(generator, bgr, raw_dir / f"{img_path.stem}.npz")
        egg_mask = filter_egg_masks(raw_masks, bgr)

        cv2.imwrite(str(mask_dir / f"{img_path.stem}.png"), egg_mask)
        cv2.imwrite(str(overlay_dir / f"{img_path.stem}.jpg"), make_overlay(bgr, egg_mask))


if __name__ == "__main__":
    main()
