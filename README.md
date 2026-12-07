# Can YOLO Still Find You in a Video Game?

CS 117 final project, Group 6 (Joanna, Ali Eldaoushy, Tim Arafeh).

## Summary

We measured how well an off-the-shelf detector, Ultralytics YOLO26n (pretrained on COCO, used unchanged), finds people, horses, cows and sheep in screenshots from six video games, from photorealistic Red Dead Redemption 2 to blocky Minecraft, compared with 75 real COCO photos. We hand-labeled 743 objects in 124 screenshots and scored recall (same class, IoU ≥ 0.5) at the default image size 640 and at 1280. YOLO found 59% of people in real photos, 76% in Red Dead Redemption 2 and 0% in Minecraft; between those extremes, our realism rating did not predict recall, and running at 1280 helped where objects were small (The Sims 4 people: 45% → 69%) but not where the art style was the problem.

## Code map

| Path | What it does |
|---|---|
| `src/make_coco_subset.py` | Downloads COCO val2017 labels, picks 40 people-only and 35 horse/cow/sheep images with seed 117, downloads those images, and writes their labels for our four classes |
| `src/eval_recall.py` | Runs YOLO26n on a folder of images at a chosen size and scores recall against COCO-format labels: same class, IoU ≥ 0.5, each prediction matched at most once, crowd boxes skipped; saves per-group, per-class and per-image recall to JSON |
| `src/make_results.py` | Averages `ratings.csv` per game and builds the results table and both plots from the files in `results/` |
| `src/make_failure_images.py` | Draws YOLO26n's predictions over our labels for the three failure examples (green found, red missed, yellow YOLO's class) and saves the found/missed counts |
| `src/make_video_frames.py` | Makes the 1920×1080 frames for the highlight video: the overlay comparisons and the realism plot built up step by step |
| `data/coco_subset/` | The COCO image IDs and labels for our baseline subset (`image_ids.txt`, `annotations.json`); the images are downloaded by `make_coco_subset.py` |
| `data/games/<game>/` | Our screenshots (`images/`), our hand-drawn CVAT labels exported as COCO JSON (`annotations.json`), and for some games a manifest mapping each renamed file to the original screenshot |
| `ratings.csv` | Realism ratings, 1–5, from each teammate for each game (`rater,game,rating`) |
| `results/` | Saved outputs behind every reported result (see Results) |

## Borrowed code, models, and data

| What | Link | How we used it |
|---|---|---|
| Ultralytics (Python package) | https://github.com/ultralytics/ultralytics | Installed with pip; we call its `YOLO(...).predict(...)`. We did not copy or modify any of its code, so there is no `third_party/` folder. This repository is not a fork. |
| YOLO26n pretrained weights (`yolo26n.pt`) | https://docs.ultralytics.com/models/ | The detector we evaluate, pretrained on COCO, unchanged. Ultralytics downloads it automatically on first use. |
| COCO val2017 images and annotations | https://cocodataset.org | The real-photo baseline: 75 images and their labels, picked by `src/make_coco_subset.py`. |
| CVAT | https://www.cvat.ai | Tool we used to draw the game labels by hand and export them as COCO JSON. No code used. |
| Game screenshots | — | Captured by us from our own play of Red Dead Redemption 2, The Elder Scrolls V: Skyrim, The Legend of Zelda: Tears of the Kingdom, The Sims 4 (with the Horse Ranch and Cottage Living packs), Fortnite (from match replays) and Minecraft (with and without shaders), with the HUD hidden. |
| Claude (Anthropic), AI assistant | https://claude.ai | Drafted all five scripts in `src/` (`make_coco_subset.py`, `eval_recall.py`, `make_results.py`, `make_failure_images.py`, `make_video_frames.py`). We reviewed, ran and checked them, and confirmed their outputs against our labels; see CONTRIBUTIONS.md. |

## Setup and experiments

### Setup (from a fresh clone)

```bash
git clone https://github.com/jgajasin/cs117-group6-game-detection.git
cd cs117-group6-game-detection
pip install -r requirements.txt
```

Run every command from the repository root. We ran them in Google Colab; a laptop CPU also works. The game screenshots and labels are in this repository; the COCO photos are downloaded by the first command below (about 240 MB of COCO labels, one time). Each `eval_recall.py` run takes about a minute or less on a CPU.

### What we measure

Recall: of the people, horses, cows and sheep we labeled, the share YOLO finds with the same class and a box overlapping ours with IoU ≥ 0.5, at YOLO's default confidence threshold (0.25). Reported for people, for animals (horse, cow and sheep together) and per class.

Labeling rules for the game screenshots:

- Box the visible part of each person, horse, cow and sheep. Include worn or attached items; leave out held objects that stick out (weapons, plates).
- Riders and horses get separate boxes. Foals and lambs count as horse and sheep.
- Only human-shaped characters count as person. Statues, pictures and on-screen images are not labeled.
- Objects too hidden or unclear to identify are left unlabeled.
- Labels were drawn by hand in CVAT, never generated by YOLO.

### Experiments

**1. COCO real-photo baseline**

```bash
python src/make_coco_subset.py
python src/eval_recall.py --images data/coco_subset/images --ann data/coco_subset/annotations.json --out results/baseline_coco_val_640.json
python src/eval_recall.py --images data/coco_subset/images --ann data/coco_subset/annotations.json --out results/baseline_coco_val_1280.json --imgsz 1280
```

**2. Each game at 640 and 1280.** Replace `<game>` with each of `rdr2`, `skyrim`, `zelda`, `sims`, `fortnite`, `minecraft_vanilla`, `minecraft_shader`:

```bash
python src/eval_recall.py --images data/games/<game>/images --ann data/games/<game>/annotations.json --out results/<game>_640.json
python src/eval_recall.py --images data/games/<game>/images --ann data/games/<game>/annotations.json --out results/<game>_1280.json --imgsz 1280
```

**3. Results table and plots** (uses the files from 1–2 and `ratings.csv`)

```bash
python src/make_results.py
```

**4. Failure examples**

```bash
python src/make_failure_images.py
python src/make_failure_images.py --imgsz 1280
```

**5. Video frames**

```bash
python src/make_video_frames.py
```

## Results

| Result | Produced by | Saved output |
|---|---|---|
| COCO baseline at 640: people 59% (174/296), animals 67% (76/114) (slides 3 and 6) | Experiment 1, first `eval_recall.py` command | `results/baseline_coco_val_640.json` |
| COCO baseline at 1280: people 70% (207/296), animals 65% (74/114) | Experiment 1, second `eval_recall.py` command | `results/baseline_coco_val_1280.json` |
| Recall for each game at 640 and 1280, people, animals and per class (e.g. RDR2 people 76%, Minecraft people 0/24, Zelda sheep 0/44, Sims people 45% → 69%) | Experiment 2 | `results/<game>_640.json`, `results/<game>_1280.json` |
| Results table: recall per set at both sizes, average realism, and labeled objects per class (slide 3; 124 game images and 743 game objects are the sums of its rows) | Experiment 3 | `results/results_table.md`, `results/results_table.csv` |
| Average realism rating per game (slides 3 and 6) | Experiment 3, from `ratings.csv` | `results/results_table.md` (Avg realism column) |
| Recall vs. realism plot, people and animals at 640 with the COCO baseline (slide 6) | Experiment 3 | `results/recall_vs_realism.png` |
| 640 vs. 1280 bar chart for every set (slide 7) | Experiment 3 | `results/recall_640_vs_1280.png` |
| Failure examples at 640: zelda_09 0/4, rdr2_07 2/14, sims_10 1/8 (slide 8) | Experiment 4, first command | `results/failures/fail_*_640.jpg`, `results/failures/failures_640.json` |
| The same failure examples at 1280: zelda_09 1/4, rdr2_07 1/14, sims_10 5/8 | Experiment 4, second command | `results/failures/fail_*_1280.jpg`, `results/failures/failures_1280.json` |
| Video: RDR2 vs. Minecraft comparison, Sims 640 vs. 1280 (1/8 → 5/8), failure frames, and the realism plot built up step by step | Experiment 5 | `results/video/*.png`, `results/video/video_frames.json` |
