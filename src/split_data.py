import argparse
import random
import re
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def base_stem(path):
    # Roboflow adds ".rf.<hash>" to every exported copy of the same photo
    return re.sub(r"\.rf\.[a-zA-Z0-9]+$", "", path.stem)


def color_hist(image_bgr):
    # Hue-saturation histogram: photos taken on the same background look alike here
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def same_scene(path, hist, group, min_corr):
    """True if this photo matches any photo already in the group."""
    for other in group["paths"]:
        if base_stem(other) == base_stem(path):
            return True
    for other_hist in group["hists"]:
        if cv2.compareHist(hist, other_hist, cv2.HISTCMP_CORREL) > min_corr:
            return True
    return False


def group_images(paths, min_corr=0.87):
    """Put photos of the same scene (similar background colours) into one group."""
    groups = []  # each group: {"hists": [...], "paths": [...]}
    for p in sorted(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        hist = color_hist(img)

        # the photo may match many groups: join them all, so a scene is never split
        merged = {"hists": [hist], "paths": [p]}
        other_groups = []
        for g in groups:
            if same_scene(p, hist, g, min_corr):
                merged["hists"] += g["hists"]
                merged["paths"] += g["paths"]
            else:
                other_groups.append(g)
        groups = other_groups + [merged]

    return [sorted(g["paths"]) for g in groups]


def split_groups(groups, dev_ratio=0.8, seed=42):
    """Shuffle whole groups, fill dev up to dev_ratio, rest goes to eval."""
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)

    total = sum(len(g) for g in shuffled)
    target_dev = round(total * dev_ratio)

    dev, eval_split = [], []
    for g in shuffled:
        if len(dev) + len(g) <= target_dev:
            dev.extend(g)
        else:
            eval_split.extend(g)
    return sorted(dev), sorted(eval_split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--dev-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    imgs = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        print(f"No images found in {args.input_dir}")
        return

    groups = group_images(imgs)
    dev, eval_split = split_groups(groups, dev_ratio=args.dev_ratio, seed=args.seed)

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    (args.splits_dir / "dev.txt").write_text("\n".join(str(p) for p in dev) + "\n")
    (args.splits_dir / "eval.txt").write_text("\n".join(str(p) for p in eval_split) + "\n")
    print(f"Groups: {len(groups)} | dev: {len(dev)} | eval: {len(eval_split)}")


if __name__ == "__main__":
    main()
