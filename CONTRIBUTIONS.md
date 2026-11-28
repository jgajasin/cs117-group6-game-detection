# Team Contributions — CS117 Final Project

## Files we wrote or changed

We did not modify any external code. YOLO26n is used unchanged through the Ultralytics package; every file below is ours.

| File | Why |
|---|---|
| `make_coco_subset.py` | Builds a fixed, balanced 75-image COCO val2017 subset (seed 117) so the real-photo baseline is reproducible. |
| `eval_recall.py` | Scores YOLO26n with our metric (same-class recall at IoU ≥ 0.5) per class and per image, at a chosen image size. |
| `make_results.py` | Turns the results files and realism ratings into the results table and the recall-vs-realism plot. |
| `data/coco_subset/image_ids.txt`, `annotations.json` | Records which COCO images and labels the baseline uses. |
| `data/games/<game>/images/` | Our game screenshots (RDR2, Skyrim, Zelda, Sims 4, Fortnite, Minecraft with and without shaders), the test inputs. |
| `data/games/<game>/annotations.json` | Our hand-drawn CVAT labels for people, horses, cows and sheep, the ground truth for scoring. |
| `data/games/<game>/*manifest.csv` | Maps each renamed screenshot to its original file so the selection can be traced. |
| `results/<set>_640.json`, `results/<set>_1280.json` | YOLO26n recall for each image set at the default size and at our 1280 method. |
| `results/results_table.md/.csv`, `results/recall_vs_realism.png` | The final numbers and figure used in the presentation. |
| `ratings.csv` | Each teammate's 1–5 realism rating per game, the x-axis of the main plot. |
| `README.md` | Explains the project, the repo layout, the labeling rules and how to reproduce the results. |
| `CONTRIBUTIONS.md` | Who did what, and this list of files. |

## Tim Arafeh
- Ran the COCO baseline in Google Colab using a T4 GPU.
- Built a 75-image COCO val2017 subset and evaluated YOLO26n, obtaining recall of 0.588 for people and 0.667 for animals.
- Uploaded evaluation scripts, subset annotations, and baseline results.

**Evidence:** [Commit 87a5f5d](https://github.com/jgajasin/cs117-group6-game-detection/commit/87a5f5d85fd0846447fd325499574f2f635af055)

## Joanna
- Set up the team's GitHub repository and organized baseline files into `results/` and `data/coco_subset/`.
- Provided Tim with the scripts to build the COCO subset and evaluate recall (drafted with Claude).
- Planned screenshot collection and prepared the check-in's question, scope, and results-table sections.
- Captured screenshots for Zelda: Tears of the Kingdom and Red Dead Redemption 2, with the HUD turned off and scenes chosen to include people, horses, cows, and sheep at close and far distances (22 Zelda and 20 RDR2 images, selected with help from Claude).
- Hand-labeled both games in CVAT (153 objects for Zelda, 180 for RDR2) and exported them in COCO format to `data/games/zelda/` and `data/games/rdr2/`.
- Ran YOLO26n on both games at the default image size (640) and at 1280 in Google Colab, and uploaded the four results files to `results/`.
- Ran the COCO baseline at 1280 for comparison with our method, and renamed the baseline files to `baseline_coco_val_640.json` and `baseline_coco_val_1280.json` so the image size is clear.
- Added `make_results.py` (drafted with Claude), which builds the results table and the recall-vs-realism plot from the results files.
- Captured The Sims 4 screenshots (Horse Ranch and Cottage Living packs for horses, sheep and cows), with the UI hidden; 22 were selected with help from Claude and renamed `sims_01`–`sims_22`, with `manifest.csv` mapping each file to its original screenshot.
- Hand-labeled the 22 Sims images in CVAT (129 objects: 42 people, 28 horses, 27 cows, 32 sheep) and exported COCO labels to `data/games/sims/`.
- Ran YOLO26n on Sims at 640 and 1280 in Google Colab and uploaded `results/sims_640.json` and `results/sims_1280.json`.
- Added Sims to `make_results.py` (with Claude), and restored the Fortnite entries that this update had accidentally overwritten.

**Evidence:** [Commit a2e6875](https://github.com/jgajasin/cs117-group6-game-detection/commit/a2e687551c630f09f8494277f9f956bc6ac08643) (repo setup), [Commit 2f7e1a9](https://github.com/jgajasin/cs117-group6-game-detection/commit/2f7e1a9) (Zelda and RDR2 images + labels), [Commit 6060759](https://github.com/jgajasin/cs117-group6-game-detection/commit/6060759) (Zelda and RDR2 results), [Commit 55c8c53](https://github.com/jgajasin/cs117-group6-game-detection/commit/55c8c53) (COCO at 1280), [Commit d38c267](https://github.com/jgajasin/cs117-group6-game-detection/commit/d38c267) (baseline rename), [Commit e547264](https://github.com/jgajasin/cs117-group6-game-detection/commit/e547264) (make_results.py), [Commit 7edc52a](https://github.com/jgajasin/cs117-group6-game-detection/commit/7edc52a) (Sims images + labels), [Commit 24d2fd6](https://github.com/jgajasin/cs117-group6-game-detection/commit/24d2fd6) (Sims results), [Commit 1559773](https://github.com/jgajasin/cs117-group6-game-detection/commit/1559773) (Sims in make_results.py)

## Ali
- Completed the project blockers and mitigation sections (4a and 4b).
- Completed the AI-use disclosure and AI mistake sections (6a and 6b).
- Compiled the team's contributions in `CONTRIBUTIONS.md`.
- Captured 15 Fortnite (Battle Royale) screenshots from match replays with the HUD hidden, covering close, medium, far and group shots of human-looking characters.
- Hand-labeled them in CVAT (23 people; Battle Royale has no horses, cows or sheep) and exported COCO labels to `data/games/fortnite/`, with `fortnite_manifest.csv` mapping each file to its original screenshot (commit 191ee39).
- Ran YOLO26n on Fortnite at 640 and 1280 in Google Colab (T4 GPU): people recall 0.217 (5/23) at 640 and 0.478 (11/23) at 1280, saved to `results/fortnite_640.json` and `results/fortnite_1280.json`.
- Added Fortnite to `make_results.py` so it appears in the results table and the recall-vs-realism plot.

**Evidence:** The commit adding this file to the repository. The completed check-in presentation contains the corresponding slide answers.
