# Experiment Log (Task 2)

All trials below were scored on the **dev split only** (88 images, 4:1 split from `src/split_data.py`).
Ground truth = SAM masks from Task 1. 8 dev images where SAM found no egg are skipped, so every
number is over **80 dev images**. The eval split was not touched until the pipeline was frozen.

Metrics: mean IoU (mIoU), median IoU, mean Dice, mean precision (P), mean recall (R), and the share
of images with IoU < 0.5 ("fail"). 80 images is small, so I treated gains under about 0.01 mIoU as
noise and did not keep a change for that alone.

## Summary

| # | Change | mIoU | median IoU | Dice | P | R | fail | Kept? |
|---|--------|------|-----------|------|---|---|------|-------|
| 1 | Baseline: blur 7, Otsu on LAB L, close+open 7, shape filter | 0.126 | 0.000 | 0.146 | 0.173 | 0.137 | 0.86 | baseline |
| 2 | + CLAHE on L before Otsu | 0.100 | 0.000 | 0.116 | 0.135 | 0.113 | 0.88 | no |
| 3 | Otsu on L **and** saturation S <= 60 | 0.203 | 0.000 | 0.230 | 0.258 | 0.226 | 0.78 | no (beaten) |
| 4 | Otsu on "whiteness" L - S | 0.171 | 0.000 | 0.197 | 0.226 | 0.204 | 0.80 | no |
| 5 | Adaptive threshold (Gaussian, block 101, C=-5) | 0.125 | 0.000 | 0.139 | 0.175 | 0.125 | 0.89 | no |
| 6 | Canny(30,90) + close 7 + fill closed contours | 0.214 | 0.000 | 0.229 | 0.258 | 0.218 | 0.81 | no (idea reused in 11) |
| 7 | **Threshold sweep** on L (90..240 step 10) + ellipse test | 0.422 | 0.417 | 0.500 | 0.645 | 0.474 | 0.51 | **yes** |
| 8 | Sweep on whiteness L - S instead of L | 0.443 | 0.478 | 0.510 | 0.622 | 0.481 | 0.51 | replaced by 11e |
| 9 | Two-sided sweep (also dark blobs) | 0.421 | 0.376 | 0.489 | 0.594 | 0.491 | 0.55 | no |
| 9b | Two-sided + mean S <= 60 per blob | 0.429 | 0.419 | 0.498 | 0.603 | 0.489 | 0.54 | no |
| 10 | 9b + GrabCut refinement (grow 51) | 0.473 | 0.478 | 0.530 | 0.611 | 0.532 | 0.51 | GrabCut yes |
| 10b | One-sided sweep + GrabCut (grow 51) | 0.491 | 0.528 | 0.544 | 0.630 | 0.527 | 0.49 | yes |
| 11 | Sweep (whiteness) with **Canny edges cut out**, Canny 30/90 | 0.495 | 0.616 | 0.552 | 0.658 | 0.522 | 0.44 | yes |
| 11b | Canny 20/60 | 0.523 | 0.715 | 0.574 | 0.679 | 0.529 | 0.41 | yes |
| 11c | Canny 40/120 | 0.489 | 0.642 | 0.548 | 0.648 | 0.519 | 0.46 | no |
| 11d | Edge dilation 5 instead of 3 | 0.496 | 0.588 | 0.552 | 0.658 | 0.522 | 0.45 | no |
| 11e | Edge cut on L instead of whiteness (Canny 30/90) | 0.545 | 0.676 | 0.607 | 0.720 | 0.571 | 0.39 | yes |
| 12 | L + edge cut, Canny 20/60 | 0.561 | 0.722 | 0.615 | 0.724 | 0.573 | 0.39 | **yes** |
| 12b | Canny 15/45 | 0.559 | 0.722 | 0.615 | 0.723 | 0.572 | 0.38 | no (same) |
| 12c | Threshold step 5 instead of 10 | 0.561 | 0.715 | 0.617 | 0.717 | 0.588 | 0.39 | no (same, 2x slower) |
| 12d | Ellipse-fit IoU >= 0.88 (was 0.90) | 0.568 | 0.699 | 0.626 | 0.711 | 0.592 | 0.36 | yes |
| 12e | Ellipse-fit IoU >= 0.92 | 0.512 | 0.699 | 0.548 | 0.605 | 0.518 | 0.42 | no |
| 12f | Solidity >= 0.90 (was 0.92) | 0.560 | 0.722 | 0.615 | 0.722 | 0.573 | 0.39 | no |
| 12g | Lowest threshold 60 (was 90) | 0.560 | 0.722 | 0.612 | 0.717 | 0.579 | 0.40 | no |
| 12h | Two-sided sweep again | 0.555 | 0.715 | 0.611 | 0.708 | 0.588 | 0.40 | no |
| 12i | Pick most elliptical candidate first (not largest) | 0.508 | 0.571 | 0.578 | 0.726 | 0.518 | 0.44 | no |
| 13 | 12d + GrabCut grow 15 | 0.580 | 0.710 | 0.635 | 0.718 | 0.600 | 0.36 | — |
| 13b | 12d + GrabCut grow 25 | 0.589 | 0.728 | 0.642 | 0.718 | 0.611 | 0.35 | — |
| 13c | 12d + GrabCut grow 51 | 0.605 | 0.814 | 0.653 | 0.714 | 0.630 | 0.33 | **yes** |
| 13d | 12d + blob mean S <= 60 | 0.568 | 0.699 | 0.627 | 0.713 | 0.592 | 0.36 | no (same) |
| 13e | 12d + contrast check (blob >= 10 brighter than ring) | 0.557 | 0.699 | 0.611 | 0.686 | 0.581 | 0.38 | no |
| 13f | 12d + overlap rule 0.2 (was 0.5) | 0.568 | 0.699 | 0.626 | 0.711 | 0.592 | 0.36 | no (same) |
| 13g | 12d with blur 5 | 0.567 | 0.704 | 0.622 | 0.704 | 0.610 | 0.39 | no |
| 13h | 12d with blur 11 | 0.497 | 0.573 | 0.564 | 0.627 | 0.587 | 0.45 | no |
| 14 | 13c + **fallback**: if nothing found, retry with ellipse >= 0.80, solidity >= 0.85 | **0.656** | **0.847** | **0.722** | **0.787** | **0.721** | **0.29** | **yes (final)** |
| 14b | Fallback limits 0.75 / 0.80 | 0.647 | 0.806 | 0.715 | 0.766 | 0.758 | 0.30 | no |
| 14c | Final but Canny 10/30 | 0.652 | 0.867 | 0.709 | 0.778 | 0.704 | 0.30 | no |
| 14d | Final without GrabCut | 0.614 | 0.715 | 0.690 | 0.782 | 0.677 | 0.33 | no (GrabCut +0.04) |
| 14e | Final with GrabCut grow 75 | 0.666 | 0.854 | 0.728 | 0.783 | 0.734 | 0.26 | no (+0.01 = noise) |

## Notes per trial

**Trial 1 - Baseline.** Gaussian blur 7x7, LAB L channel, Otsu threshold, close then open with a
7x7 ellipse, keep contours with area 1-65 % of the image, solidity >= 0.88, circularity >= 0.60,
aspect >= 0.50. *Why:* the eggs are white, so "bright + egg-shaped" is the simplest idea.
*Result:* almost always fails (median IoU 0). The backgrounds in this dataset are often as bright as
the egg (white bags, egg trays, walls, rice, ash). Otsu puts the egg and the background in the same
class, so the egg is one part of a huge blob and the shape filter throws the whole blob away.

**Trial 2 - CLAHE.** clipLimit 2.0, 8x8 tiles on L before Otsu. *Why:* uneven light and shadows.
*Result:* worse (0.100). CLAHE also boosts background texture (ash, rice, carpet), so blobs get
noisier. Discarded.

**Trial 3 - Low saturation.** Otsu on L AND HSV S <= 60. *Why:* eggs are white/cream, while skin,
the orange plate and the pink basin are saturated. *Result:* 0.203, better than the baseline: hands
and coloured objects drop out. But white backgrounds are also unsaturated, so the main failure stays.

**Trial 4 - Whiteness channel.** Otsu on clip(L - S). *Why:* one channel that is high only for
bright *and* unsaturated pixels. *Result:* 0.171, worse than trial 3. Discarded.

**Trial 5 - Adaptive threshold.** Gaussian adaptive threshold, block 101, C = -5. *Why:* a local
threshold should handle lighting changes across the image. *Result:* 0.125. It marks local texture
everywhere and the egg interior breaks into pieces. Discarded.

**Trial 6 - Edges.** Canny(30, 90) on L, close 7x7, fill closed contours, keep egg-shaped ones.
*Why:* even on a white background the egg outline is visible as an edge. *Result:* 0.214. Edge
contours are rarely closed, so filling fails on most images. Discarded as a method, but it showed
the outline is there. Used again in trial 11.

**Trial 7 - Threshold sweep (main idea).** Instead of one threshold, try every threshold from 90 to
240 in steps of 10. At each level, open 5x5 and find blobs, then keep blobs with area 0.5-60 %,
solidity >= 0.92 and ellipse-fit IoU >= 0.90. Ellipse-fit IoU is the IoU between the blob and the
ellipse `cv2.fitEllipse` fits to it; eggs score > 0.95, rectangles about 0.8. Candidates are sorted
by area, largest first, and a candidate is skipped if more than 50 % of it is already covered.
*Why:* at *some* threshold the egg separates from the background, but that level differs per image.
The same egg appears at many levels, and the largest egg-shaped version is the full egg just before
it merges into the background. *Result:* 0.422 mIoU, a big jump from 0.20. Kept.

**Trials 8-9b.** The whiteness channel helps the sweep a little (0.443). Adding dark blobs (eggs
darker than a white bag) adds more false blobs than it finds eggs. Discarded.

**Trial 10 / 10b - GrabCut.** Use the sweep mask as the seed for `cv2.grabCut`:
- centre of each blob (distance transform > 50 % of its max) = sure egg
- rest of the blob = probably egg
- ring of 51 px around it = probably background
- everything else = background

5 iterations, then open 5x5 and fill holes. *Why:* the sweep often keeps only the bright top of the
egg and misses the shaded lower part. GrabCut grows the mask using egg vs background colour models.
*Result:* +0.03 to +0.05. Kept.

**Trial 11 - Cut along edges.** Before finding blobs at each threshold, set the pixels on (dilated
3x3) Canny edges to 0, then dilate each accepted blob by 5 to give the edge pixels back. *Why:* when
the egg touches a background of the same brightness, the thin edge line between them is enough to
split the two blobs. *Result:* 0.495 (vs 0.443). Canny 20/60 was better than 30/90 and 40/120, and
L was better than whiteness (11e: 0.545).

**Trial 12.** Combining L + edge cut + Canny 20/60 gives 0.561. Loosening the ellipse test to 0.88
helped (0.568): eggs at the image border or partly covered by a finger are slightly less elliptical.
0.92 hurt. Solidity, lowest threshold, threshold step and overlap made no real difference. Picking by
"most elliptical" instead of "largest" picks the bright core instead of the full egg (0.508).

**Trial 13 - GrabCut on top of 12d.** A larger grow ring helps: 15 gives 0.580, 25 gives 0.589,
51 gives 0.605. Saturation and contrast checks did not help. Blur 5 is the same, blur 11 smears the
egg outline (0.497).

**Trial 14 - Fallback (final).** In 17 of 80 dev images (21 %) no blob passed the shape test, for
example eggs held in a hand or lying in ash. Then the search runs once more with looser limits
(ellipse >= 0.80, solidity >= 0.85). *Result:* 0.656 mIoU, 0.847 median IoU, fail rate 0.29.
Kept: this is the final pipeline. Looser limits (0.75 / 0.80) let in more wrong objects. GrabCut
grow 75 gave +0.01, which is within noise on 80 images, so I kept 51.

## Final pipeline (`src/classical_seg.py`)

1. Gaussian blur 7x7, take LAB L.
2. Canny(L, 20, 60), dilated 3x3 (elliptical kernel).
3. For t = 90, 100, ..., 240: `L >= t`, remove edge pixels, open 5x5, find blobs. Keep blobs with
   area 0.5-60 %, solidity >= 0.92 and ellipse-fit IoU >= 0.88, each dilated 5x5.
4. If none were found, repeat step 3 with solidity >= 0.85 and ellipse-fit IoU >= 0.80.
5. Merge candidates, largest first, skipping any that is more than 50 % covered already.
6. GrabCut refinement (grow 51, 5 iterations), open 5x5, fill holes.

Dev: mIoU 0.656, Dice 0.722. Eval (run once, after freezing): mIoU 0.710, Dice 0.798.
Runtime is about 0.6 s per 640x640 image on CPU.

## Exploratory runs not in the table

Before the table above I made quick runs while SAM was still processing and on the first version of
the SAM masks. That version also kept keyboard keys and a whole steel bowl as "eggs", so I fixed the
SAM filter first (Task 1). Those numbers used a different ground truth, so they are not comparable
and are not listed. The ranking of ideas was the same: Otsu variants < sweep < sweep + GrabCut.
