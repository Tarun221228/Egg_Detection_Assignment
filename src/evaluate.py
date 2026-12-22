import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def compute_metrics(gt_mask, pred_mask):
    gt = gt_mask > 0
    pred = pred_mask > 0

    tp = int((gt & pred).sum())
    fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum())

    if tp + fp + fn == 0:
        return {"iou": 1.0, "dice": 1.0, "precision": 1.0, "recall": 1.0}

    iou = tp / (tp + fp + fn)
    dice = (2 * tp) / (2 * tp + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall}


def error_overlay(image_bgr, gt_mask, pred_mask):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gt = gt_mask > 0
    pred = pred_mask > 0

    tint = rgb.copy()
    tint[gt & pred] = [0, 220, 0]
    tint[~gt & pred] = [240, 40, 40]
    tint[gt & ~pred] = [40, 120, 255]

    blended = 0.55 * rgb + 0.45 * tint
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_failure_grid(records, out_path, top_k=6):
    worst = sorted(records, key=lambda r: r["iou"])[:top_k]
    if not worst:
        return

    fig, axes = plt.subplots(len(worst), 4, figsize=(14, 3.2 * len(worst)))
    if len(worst) == 1:
        axes = [axes]

    titles = ["Input", "SAM GT", "Classical", "TP=Green FP=Red FN=Blue"]
    for row_idx, rec in enumerate(worst):
        bgr = cv2.imread(str(rec["img_path"]))
        gt = cv2.imread(str(rec["gt_path"]), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(rec["pred_path"]), cv2.IMREAD_GRAYSCALE)
        err = error_overlay(bgr, gt, pred)

        panels = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gt, pred, err]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx][col_idx]
            ax.imshow(panel, cmap="gray" if col_idx in (1, 2) else None)
            if row_idx == 0:
                ax.set_title(titles[col_idx])
            if col_idx == 0:
                short = rec["stem"].split("_jpg")[0]  # drop the long Roboflow hash
                ax.set_ylabel(f"{short}\nIoU={rec['iou']:.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def count_blobs(mask):
    """Number of separate egg blobs in a mask (ignores specks under 200 px)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    return int((stats[1:, cv2.CC_STAT_AREA] >= 200).sum())


def save_precision_recall_scatter(records, out_path):
    """Low precision = over-segmentation (background taken), low recall = egg missed."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter([r["recall"] for r in records], [r["precision"] for r in records], alpha=0.7)
    ax.set_xlabel("Recall (how much of the SAM egg we found)")
    ax.set_ylabel("Precision (how much of our mask is egg)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Per-image precision vs recall")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_iou_by_egg_count(records, out_path):
    """Box plot of IoU grouped by how many eggs SAM found in the image."""
    counts = sorted({r["gt_eggs"] for r in records})
    data = [[r["iou"] for r in records if r["gt_eggs"] == c] for c in counts]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(counts) + 1))
    ax.set_xticklabels([f"{c} egg(s)\nn={len(d)}" for c, d in zip(counts, data)])
    ax.set_ylabel("IoU")
    ax.set_title("IoU vs number of eggs in image")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_iou_histogram(records, out_path):
    if not records:
        return

    ious = [r["iou"] for r in records]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(ious, bins=20, range=(0, 1), edgecolor="black")
    ax.axvline(np.mean(ious), color="red", linestyle="--", label=f"Mean={np.mean(ious):.3f}")
    ax.axvline(np.median(ious), color="green", linestyle=":", label=f"Median={np.median(ious):.3f}")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Count")
    ax.set_title("IoU Distribution")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_records(split_paths, gt_dir, pred_dir):
    """Score every photo. Returns the scores and the names of photos SAM found no egg in."""
    records = []
    no_gt = []
    for img_path in split_paths:
        stem = img_path.stem
        gt_path = gt_dir / f"{stem}.png"
        pred_path = pred_dir / f"{stem}.png"
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            continue
        if gt.max() == 0:
            # SAM found no egg here (egg hidden in herbs/water), so there is no usable GT
            no_gt.append(stem)
            continue
        rec = compute_metrics(gt, pred)
        rec["stem"] = stem
        rec["img_path"] = img_path
        rec["gt_path"] = gt_path
        rec["pred_path"] = pred_path
        rec["gt_eggs"] = count_blobs(gt)
        rec["pred_eggs"] = count_blobs(pred)
        records.append(rec)
    return records, no_gt


def print_summary(split, records):
    for k in ("iou", "dice", "precision", "recall"):
        vals = [r[k] for r in records]
        print(f"[{split}] {k:9s} mean={np.mean(vals):.4f} median={np.median(vals):.4f}")
    n_bad = len([r for r in records if r["iou"] < 0.5])
    print(f"[{split}] images with IoU < 0.5: {n_bad} ({n_bad / len(records):.1%})")
    n_same = len([r for r in records if r["gt_eggs"] == r["pred_eggs"]])
    print(f"[{split}] egg count matches SAM: {n_same / len(records):.1%}")


def save_csv(records, out_path):
    """Per-image table, worst first, for the report."""
    with open(out_path, "w") as f:
        f.write("stem,iou,dice,precision,recall,gt_eggs,pred_eggs\n")
        for r in sorted(records, key=lambda r: r["iou"]):
            f.write(f"{r['stem']},{r['iou']:.4f},{r['dice']:.4f},{r['precision']:.4f},"
                    f"{r['recall']:.4f},{r['gt_eggs']},{r['pred_eggs']}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--gt-dir", type=Path, default=Path("outputs/sam/masks"))
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs/classical"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()

    split_file = args.splits_dir / f"{args.split}.txt"
    if not split_file.exists():
        print(f"Missing {split_file}")
        return

    split_paths = [
        Path(line.strip()) for line in split_file.read_text().splitlines() if line.strip()
    ]
    records, no_gt = load_records(split_paths, args.gt_dir, args.pred_dir / args.split)
    if not records:
        print("No matching mask pairs found")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.split}] evaluated {len(records)} / {len(split_paths)} images "
          f"(skipped {len(no_gt)} with empty SAM mask: {', '.join(no_gt)})")
    print_summary(args.split, records)
    save_csv(records, args.out_dir / f"{args.split}_per_image.csv")
    save_failure_grid(records, args.out_dir / f"{args.split}_failures.png")
    save_iou_histogram(records, args.out_dir / f"{args.split}_iou_hist.png")
    save_precision_recall_scatter(records, args.out_dir / f"{args.split}_prec_recall.png")
    save_iou_by_egg_count(records, args.out_dir / f"{args.split}_iou_by_count.png")


if __name__ == "__main__":
    main()
