# Team Contributions — CS117 Final Project

## Files we wrote or changed

We did not modify any external code. YOLO26n is used unchanged through the Ultralytics package; every file below is ours.

| File | Why |
|---|---|
| `src/make_coco_subset.py` | Builds a fixed, balanced 75-image COCO val2017 subset (seed 117) so the real-photo baseline is reproducible. |
| `src/eval_recall.py` | Scores YOLO26n with our metric (same-class recall at IoU ≥ 0.5) per class and per image, at a chosen image size. |
| `src/make_results.py` | Turns the results files and realism ratings into the results table and both plots. |
| `data/coco_subset/image_ids.txt`, `annotations.json` | Records which COCO images and labels the baseline uses. |
| `data/games/<game>/images/` | Our game screenshots (RDR2, Skyrim, Zelda, Sims 4, Fortnite, Minecraft with and without shaders), the test inputs. |
| `data/games/<game>/annotations.json` | Our hand-drawn CVAT labels for people, horses, cows and sheep, the ground truth for scoring. |
| `data/games/<game>/*manifest.csv` | Maps each renamed screenshot to its original file so the selection can be traced. |
| `results/<set>_640.json`, `results/<set>_1280.json` | YOLO26n recall for each image set at the default size and at our 1280 method. |
| `results/results_table.md/.csv`, `results/recall_vs_realism.png` | The final numbers and figure used in the presentation. |
| `results/recall_640_vs_1280.png` | Shows how much our 1280 method changes recall for each image set, people and animals. |
| `ratings.csv` | Each teammate's 1–5 realism rating per game, the x-axis of the main plot. |
| `README.md` | Summary, code map, borrowed code and data, setup and experiment commands, and the table linking every result to its command and saved output. |
| `CONTRIBUTIONS.md` | Who did what, and this list of files. |
| `src/make_failure_images.py` | Makes the failure-example images for the presentation and saves their found/missed counts, so the "Where it fails" examples can be reproduced. |
| `src/make_video_frames.py` | Makes the frames for the highlight video (overlay comparisons and the step-by-step realism plot), so the video's results can be reproduced. |
| `results/failures/`, `results/video/` | Saved outputs of the two scripts above: images plus JSON files with the counts shown on the slides and in the video. |
| `requirements.txt` | Pinned package versions needed to run the code. |

## Tim Arafeh
- Ran the COCO baseline in Google Colab using a T4 GPU.
- Built a 75-image COCO val2017 subset and evaluated YOLO26n, obtaining recall of 0.588 for people and 0.667 for animals.
- Uploaded evaluation scripts, subset annotations, and baseline results.
- Captured 15 Skyrim screenshots and 15 Minecraft shot pairs with the HUD hidden; each Minecraft pair is the same frozen frame with shaders off and on.
- Hand-labeled all of them in CVAT (Skyrim: 32 people, 9 animals; Minecraft: 24 people and 84/85 animals per version) and exported COCO labels to `data/games/skyrim/`, `data/games/minecraft_vanilla/` and `data/games/minecraft_shader/`.
- Ran YOLO26n on Skyrim and both Minecraft sets at 640 and 1280 in Google Colab and uploaded the six result files to `results/`.
- Recorded the CVAT labeling and `eval_recall.py` screen recordings for the highlight video.
- Presented the title, "The question," and "Data and baseline" slides in class.


**Evidence:** [Commit 87a5f5d](https://github.com/jgajasin/cs117-group6-game-detection/commit/87a5f5d85fd0846447fd325499574f2f635af055) (COCO baseline), [Commit f257b99](https://github.com/jgajasin/cs117-group6-game-detection/commit/f257b992f8ca202e4f214ae7c2eac68785fbd9fd) (Skyrim and Minecraft images + labels), [Commit d1bd82f](https://github.com/jgajasin/cs117-group6-game-detection/commit/d1bd82f4e60ab3b2236662552cc06ceb640289f5) (results at 640), [Commit ca06d55](https://github.com/jgajasin/cs117-group6-game-detection/commit/ca06d55d9fc614e82e0e6636704d0084bc8b78d2) (results at 1280)

## Joanna
- Set up the team's GitHub repository and organized baseline files into `results/` and `data/coco_subset/`.
- Drafted scripts to build the COCO subset and evaluate recall (drafted with Claude).
- Planned screenshot collection and prepared the check-in's question, scope, and results-table sections.
- Captured screenshots for Zelda: Tears of the Kingdom and Red Dead Redemption 2, with the HUD turned off and scenes chosen to include people, horses, cows, and sheep at close and far distances (22 Zelda and 20 RDR2 images, selected with help from Claude).
- Hand-labeled both games in CVAT and exported them in COCO format to `data/games`.
- Ran YOLO26n on both games at the default image size (640) and at 1280 in Google Colab, and uploaded the four results files to `results/`.
- Ran the COCO baseline at 1280 for comparison with our method, and renamed the baseline files to `baseline_coco_val_640.json` and `baseline_coco_val_1280.json` so the image size is clear.
- Added `make_results.py` (drafted with Claude), which builds the results table and the recall-vs-realism plot from the results files.
- Captured The Sims 4 screenshots (Horse Ranch and Cottage Living packs for horses, sheep and cows), with the UI hidden; 22 were selected with help from Claude and renamed `sims_01`–`sims_22`, with `sims_manifest.csv` mapping each file to its original screenshot for reference.
- Hand-labeled the 22 Sims images in CVAT and exported COCO labels to `data/games/sims/`.
- Ran YOLO26n on Sims at 640 and 1280 in Google Colab and uploaded `results/sims_640.json` and `results/sims_1280.json`.
- Added Sims to `make_results.py`, and restored the Fortnite entries that this update had accidentally overwritten.
- Added a second figure to `make_results.py`, `recall_640_vs_1280.png`, comparing recall at both image sizes for every image set, and made the Minecraft people point visible on the realism plot.
- Collected the team's realism ratings (1–5 per game from all three members) into `ratings.csv`.
- Ran `make_results.py` in Google Colab and uploaded the final results table (`results_table.md`, `results_table.csv`) and both plots to `results/`.
- Wrote the README (project summary, repository layout, image sets, labeling rules and run steps) and the list of files we wrote or changed in this file, both drafted with Claude.
- Added `make_failure_images.py` (drafted with Claude), which runs YOLO26n on the slide's failure examples (`zelda_09`, `rdr2_07`, `sims_10`) and draws its predictions over our labels (green = found, red = missed, yellow = YOLO's predicted class), scored with the same matching as `eval_recall.py`.
- Prepared the code submission with Claude: moved the scripts into `src/`, added `requirements.txt`, made `make_failure_images.py` save its counts, added `src/make_video_frames.py`, restructured the README into the required five sections with a results-to-command table, and checked that every command reruns from a fresh clone and matches the saved results.
- Presentation: section 4, the result, and section 5, where it fails (slides 6–8).
- Video: wrote the narration script and made the outcome visuals with Claude (`src/make_video_frames.py`: the realism plot built up step by step, the failure frames, the RDR2 vs. Minecraft comparison and the Sims 640 vs. 1280 comparison, saved to `results/video/`).
- Video: uploaded the final video to YouTube as Unlisted (https://youtu.be/AePv_iXd1Co), and submitted the video link and the repository URL on Canvas.

**Evidence:** [Commit a2e6875](https://github.com/jgajasin/cs117-group6-game-detection/commit/a2e687551c630f09f8494277f9f956bc6ac08643) (repo setup), [Commit 2f7e1a9](https://github.com/jgajasin/cs117-group6-game-detection/commit/2f7e1a9) (Zelda and RDR2 images + labels), [Commit 6060759](https://github.com/jgajasin/cs117-group6-game-detection/commit/6060759) (Zelda and RDR2 results), [Commit 55c8c53](https://github.com/jgajasin/cs117-group6-game-detection/commit/55c8c53) (COCO at 1280), [Commit d38c267](https://github.com/jgajasin/cs117-group6-game-detection/commit/d38c267) (baseline rename), [Commit e547264](https://github.com/jgajasin/cs117-group6-game-detection/commit/e547264) (make_results.py), [Commit 7edc52a](https://github.com/jgajasin/cs117-group6-game-detection/commit/7edc52a) (Sims images + labels), [Commit 24d2fd6](https://github.com/jgajasin/cs117-group6-game-detection/commit/24d2fd6) (Sims results), [Commit 1559773](https://github.com/jgajasin/cs117-group6-game-detection/commit/1559773) (Sims in make_results.py), [Commit 509e3c9](https://github.com/jgajasin/cs117-group6-game-detection/commit/509e3c9) (Fortnite restored in make_results.py), [Commit ad136b3](https://github.com/jgajasin/cs117-group6-game-detection/commit/ad136b3) (Sims manifest rename), [Commit cf196fa](https://github.com/jgajasin/cs117-group6-game-detection/commit/cf196fa) (ratings.csv), [Commit 68aafb4](https://github.com/jgajasin/cs117-group6-game-detection/commit/68aafb4) (640 vs 1280 plot), [Commit 1733dc8](https://github.com/jgajasin/cs117-group6-game-detection/commit/1733dc8) (final table and plots), [Commit 13968ee](https://github.com/jgajasin/cs117-group6-game-detection/commit/13968ee) (README), [Commit 10fea29](https://github.com/jgajasin/cs117-group6-game-detection/commit/10fea29) (file list)

## Ali
- Completed the project blockers and mitigation sections (4a and 4b).
- Completed the AI-use disclosure and AI mistake sections (6a and 6b).
- Compiled the team's contributions in `CONTRIBUTIONS.md`.
- Captured 15 Fortnite (Battle Royale) screenshots from match replays with the HUD hidden, covering close, medium, far and group shots of human-looking characters.
- Hand-labeled them in CVAT (23 people; Battle Royale has no horses, cows or sheep) and exported COCO labels to `data/games/fortnite/`, with `fortnite_manifest.csv` mapping each file to its original screenshot (commit 191ee39).
- Ran YOLO26n on Fortnite at 640 and 1280 in Google Colab (T4 GPU): people recall 0.217 (5/23) at 640 and 0.478 (11/23) at 1280, saved to `results/fortnite_640.json` and `results/fortnite_1280.json`.
- Added Fortnite to `make_results.py` so it appears in the results table and the recall-vs-realism plot.
- Presentation: section 3, what we did (slides 4–5).
- Video: narrated the full video, edited it together with the pipeline animation, and exported the MP4.

**Evidence:** The commit adding this file to the repository. The completed check-in presentation contains the corresponding slide answers.
