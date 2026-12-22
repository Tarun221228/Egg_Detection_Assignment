# Egg Segmentation & Tracking

CV Intern Task: segment eggs with a pretrained model (SAM), segment them again with classical
image processing, compare the two, and track individual eggs in a video.

The full write-up is in [`report/report.pdf`](report/report.pdf). The Task 2 trial log is in
[`report/experiments.md`](report/experiments.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Inputs (not committed, too large):

| What | Where | Source |
|------|-------|--------|
| Egg images (110) | `data/raw/` | Roboflow export `egg.v1i.folder.zip`, unzipped as is (`train/`, `valid/`, `test/`) |
| Video | `data/video/input.mp4` | the YouTube video from the task, downloaded as mp4 |
| SAM weights | `weights/sam_vit_b_01ec64.pth` | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth |

## Run

Run from the repo root, in this order:

```bash
python -m src.sam_seg                      # Task 1: SAM masks  -> outputs/sam/masks, overlays (~30 min on CPU)
python -m src.split_data                   # Task 2: 4:1 dev/eval split -> data/splits/
python -m src.classical_seg --split all    # Task 2: classical masks (use "all": it reproduces the reported numbers)
python -m src.evaluate --split dev         # Task 3: metrics + plots -> outputs/eval/
python -m src.evaluate --split eval
python -m src.track                        # Task 4: tracked video -> outputs/tracking/tracked.mp4
```

Checks: `pytest -q` and `ruff check src tests`.

## Code

- `src/sam_seg.py` — Task 1. SAM automatic masks, then keep only egg-shaped masks (area, solidity, circularity, aspect).
- `src/split_data.py` — Task 2. Groups photos of the same scene (Roboflow name + colour histogram) so photos of one scene stay in the same split (reduces leakage), then splits groups 4:1.
- `src/classical_seg.py` — Task 2. Classical OpenCV segmentation (see report for the trials).
- `src/evaluate.py` — Task 3. IoU / Dice / precision / recall against SAM masks, failure grid and plots.
- `src/track.py` — Task 4. Per-frame egg detection plus a simple tracker (Hungarian matching on box IoU + centroid distance; it also follows an egg while the hand hides it, and re-identifies it afterwards).
- `tests/test_pipeline.py` — small synthetic tests for each module.

## AI tools

- **Antigravity** (AI coding assistant): repo scaffolding, first module templates and tests, debugging
  the video download, study notes.
- **Claude Code** (AI coding assistant): project review; designed and wrote the SAM egg filter and
  raw-mask cache, the scene-grouped split, the final classical algorithm (threshold sweep, edge cut,
  ellipse test, fallback and GrabCut), the evaluation additions and the tracker (including the ID swap fix); simplified the code; ran the
  Task 2 trials on the dev split; drafted and edited the report.

I reviewed the outputs and the code and can explain each step.
