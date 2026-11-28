"""Build the results table and the recall-vs-realism plot from saved eval outputs.

Expected files (made by eval_recall.py, one per image set and size):
    results/baseline_coco_val_640.json      COCO at 640
    results/baseline_coco_val_1280.json     COCO at 1280
    results/<game>_640.json, results/<game>_1280.json
        <game> = rdr2, skyrim, zelda, sims, fortnite, minecraft_vanilla, minecraft_shader
    ratings.csv   columns: rater,game,rating   (1-5, one row per person per game,
                  game names as above)

Usage:
    python make_results.py
Writes:
    results/results_table.md, results/results_table.csv
    results/recall_vs_realism.png
    results/recall_640_vs_1280.png
"""
import csv, json, os
from collections import defaultdict

GAMES = ["rdr2", "skyrim", "zelda", "sims", "fortnite", "minecraft_vanilla", "minecraft_shader"]
NAMES = {"coco": "COCO real photos (baseline)", "rdr2": "RDR2", "skyrim": "Skyrim",
         "zelda": "Zelda: TOTK", "sims": "The Sims 4", "fortnite": "Fortnite", "minecraft_vanilla": "Minecraft, shaders off",
         "minecraft_shader": "Minecraft, shaders on"}
SHORT = {"minecraft_vanilla": "Minecraft\n(shaders off)", "minecraft_shader": "Minecraft\n(shaders on)",
         "zelda": "Zelda", "sims": "Sims 4", "fortnite": "Fortnite", "rdr2": "RDR2", "skyrim": "Skyrim"}
R = "results"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def results_for(s, size):
    if s == "coco":
        for name in (f"baseline_coco_val_{size}", f"coco_{size}") + (("baseline_coco_val",) if size == 640 else ()):
            r = load(f"{R}/{name}.json")
            if r:
                return r
        return None
    return load(f"{R}/{s}_{size}.json")


def cell(res, group):
    if res is None:
        return "", None
    g = res["groups"][group]
    if not g["labeled"]:
        return "n/a (none labeled)", None
    return f'{g["recall"]:.3f} ({g["found"]}/{g["labeled"]})', g["recall"]


def main():
    ratings = defaultdict(list)
    if os.path.exists("ratings.csv"):
        for row in csv.DictReader(open("ratings.csv")):
            ratings[row["game"].strip().lower()].append(float(row["rating"]))
    avg = {g: sum(v) / len(v) for g, v in ratings.items()}

    sets = ["coco"] + GAMES
    header = ["Image set", "Avg realism (1-5)", "People @640", "Animals @640",
              "People @1280", "Animals @1280"]
    rows, counts = [], []
    for s in sets:
        r640, r1280 = results_for(s, 640), results_for(s, 1280)
        real = "n/a" if s == "coco" else (f"{avg[s]:.1f}" if s in avg else "")
        rows.append([NAMES[s], real, cell(r640, "people")[0], cell(r640, "animals")[0],
                     cell(r1280, "people")[0], cell(r1280, "animals")[0]])
        if r640:
            counts.append([NAMES[s]] + [str(r640["per_class"][c]["labeled"])
                                        for c in ["person", "horse", "cow", "sheep"]])

    with open(f"{R}/results_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Labeled objects per class", "",
           "| Image set | person | horse | cow | sheep |", "|---|---|---|---|---|"]
    md += ["| " + " | ".join(c) + " |" for c in counts]
    open(f"{R}/results_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # plot: recall vs average realism, sized for a 16:9 slide (all text >= 18 pt)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 20})
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    coco = results_for("coco", 640)
    rated = sorted((avg[g], g) for g in GAMES if g in avg and results_for(g, 640))
    # people drawn on top (zorder) so a point is not hidden when both lines sit at the same value
    styles = [("people", "#1f5f8b", "o", 4), ("animals", "#c26a1b", "s", 3)]
    for group, color, marker, z in styles:
        pts = [(x, cell(results_for(g, 640), group)[1]) for x, g in rated]
        pts = [(x, y) for x, y in pts if y is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=12, lw=3,
                    color=color, label=f"{group.capitalize()}, games", zorder=z)
        if coco:
            ax.axhline(coco["groups"][group]["recall"], ls="--", lw=2, color=color,
                       label=f"{group.capitalize()}, COCO real photos")
    # one x tick per game, named under its rating (games sharing a rating are stacked)
    ticks = {}
    for x, g in rated:
        ticks.setdefault(round(x, 2), []).append(SHORT[g])
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"{x:g}\n" + "\n".join(n) for x, n in ticks.items()], fontsize=18)
    ax.set_xlabel("Average realism rating (1 = least realistic, 5 = most)", fontsize=20)
    ax.set_ylabel("Recall (IoU ≥ 0.5, same class)", fontsize=20)
    ax.tick_params(axis="y", labelsize=18)
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0, 1)
    # no title: the slide headline states the finding
    ax.legend(fontsize=18, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{R}/recall_vs_realism.png", dpi=150)
    print(f"saved {R}/recall_vs_realism.png")
    plt.close(fig)

    # plot 2: our method, recall at 640 vs 1280 for every image set (people | animals)
    order = ["coco"] + ([g for _, g in sorted(((avg[g], g) for g in GAMES if g in avg), reverse=True)]
                        if avg else GAMES)
    order = [s for s in order if results_for(s, 640) and results_for(s, 1280)]
    label = {"coco": "COCO (real)"}
    names = [label.get(s, SHORT.get(s, s).replace("\n", " ")) for s in order]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    h = 0.38
    for ax, group in zip(axes, ("people", "animals")):
        for i, s in enumerate(order):
            vals = [cell(results_for(s, z), group)[1] for z in (640, 1280)]
            if vals[0] == 0 and vals[1] == 0:   # a zero-length bar is invisible, so say it
                ax.text(0.02, i, "0 at both sizes", va="center", fontsize=18, color="#666666")
            for size, shade, off in ((640, "#9dbbd3" if group == "people" else "#e8b88a", -h / 2),
                                     (1280, "#1f5f8b" if group == "people" else "#c26a1b", h / 2)):
                y = cell(results_for(s, size), group)[1]
                if y is None:
                    if size == 640:
                        ax.text(0.02, i, "none labeled", va="center", fontsize=18, color="#666666")
                    continue
                ax.barh(i + off, y, height=h, color=shade,
                        label=f"{size}" if i == 0 else None)
        ax.set_title(group.capitalize(), fontsize=20)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall", fontsize=20)
        ax.tick_params(labelsize=18)
        ax.grid(axis="x", alpha=0.3)
        ax.legend(title="Image size", fontsize=18, title_fontsize=18, loc="lower right", frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(names, fontsize=18)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{R}/recall_640_vs_1280.png", dpi=150)
    print(f"saved {R}/recall_640_vs_1280.png")


if __name__ == "__main__":
    main()
