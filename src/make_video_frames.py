"""Frames (1920x1080 PNGs) for the highlight video.

Overlay frames show YOLO26n's predictions over our labels, scored exactly as in
eval_recall.py: green = labeled object found (same class, IoU >= 0.5), red =
labeled object missed, yellow = YOLO's prediction on a labeled object, with its class.
Plot frames build the people-recall-vs-realism plot (imgsz 640) one step at a time,
from results/*_640.json and ratings.csv.

Usage (from the repository root):
    python src/make_video_frames.py
Writes to results/video/:
    hook_rdr2_vs_minecraft.png   RDR2 rider found vs Minecraft villagers missed (640)
    sims_640_vs_1280.png         the same Sims image at 640 and at 1280
    fail_zelda_09.png, fail_rdr2_07.png   failure examples (640)
    plot_frame_0.png ... plot_frame_4.png
    video_frames.json            found/labeled counts shown in each overlay frame
"""
import argparse, csv, collections, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval_recall import CLASSES, iou, match
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
REG = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
GREEN, RED, YELLOW = (40, 200, 60), (230, 30, 30), (255, 210, 0)

def overlay(model, game, fname, imgsz, out_w, crop=None):
    """Return the screenshot with boxes, cropped and scaled to out_w pixels wide."""
    coco = json.load(open(f"data/games/{game}/annotations.json"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    iid = next(i["id"] for i in coco["images"] if i["file_name"] == fname)
    gts = [(cat[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
           for a in coco["annotations"] if a["image_id"] == iid and cat[a["category_id"]] in CLASSES]
    path = f"data/games/{game}/images/{fname}"
    r = model.predict(path, imgsz=imgsz, verbose=False)[0]
    preds = [(r.names[int(c)], float(s), b.tolist()) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
    found = match(gts, [p for p in preds if p[0] in CLASSES], 0.5)
    img = Image.open(path).convert("RGB")
    if crop:
        img = img.crop(crop); dx, dy = crop[0], crop[1]
    else:
        dx = dy = 0
    s = out_w / img.width
    img = img.resize((out_w, round(img.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(img); f = ImageFont.truetype(BOLD, 30)
    T = lambda b: [(b[0] - dx) * s, (b[1] - dy) * s, (b[2] - dx) * s, (b[3] - dy) * s]
    for (c, b), ok in zip(gts, found):
        d.rectangle(T(b), outline=GREEN if ok else RED, width=5)
    placed = []  # label rectangles already drawn, so labels never overlap
    hit = lambda a, b: not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
    for c, conf, b in sorted(preds, key=lambda p: -p[1]):
        if max([iou(b, g) for _, g in gts] + [0]) < 0.3:
            continue  # only predictions sitting on something we labeled
        bb = T(b); d.rectangle(bb, outline=YELLOW, width=3)
        ty = max(0, bb[1] - 36); tb = d.textbbox((bb[0], ty), c, font=f)
        while any(hit(tb, p) for p in placed):
            ty += 38; tb = d.textbbox((bb[0], ty), c, font=f)
        placed.append(tb); d.rectangle(tb, fill=YELLOW); d.text((bb[0], ty), c, fill="black", font=f)
    return img, sum(found), len(gts)

def frame(panels, title=None, key=True):
    """panels: list of (image, caption). Lays 1 or 2 panels on a dark 1920x1080 frame."""
    F = Image.new("RGB", (1920, 1080), (18, 22, 38)); d = ImageDraw.Draw(F)
    top = 40
    if title:
        ft = ImageFont.truetype(BOLD, 52); w = d.textlength(title, font=ft)
        d.text(((1920 - w) / 2, 40), title, fill="white", font=ft); top = 130
    n = len(panels); gap = 40; pw = (1920 - gap * (n + 1)) // n
    fc = ImageFont.truetype(REG, 40); bottom = 0
    ims = []
    for im, cap in panels:
        im = im.copy(); im.thumbnail((pw, 1080 - top - 220)); ims.append(im)
    mh = max(i.height for i in ims)
    for k, ((_, cap), im) in enumerate(zip(panels, ims)):
        x = gap + k * (pw + gap) + (pw - im.width) // 2
        F.paste(im, (x, top + (mh - im.height) // 2)); cw = d.textlength(cap, font=fc)
        d.text((gap + k * (pw + gap) + (pw - cw) / 2, top + mh + 24), cap, fill="white", font=fc)
        bottom = top + mh + 24 + 60
    if key:
        fk = ImageFont.truetype(REG, 34); x = 560; y = min(1010, bottom + 40)
        for col, lab in ((GREEN, "found"), (RED, "missed"), (YELLOW, "YOLO's label")):
            d.rectangle([x, y, x + 34, y + 34], outline=col, width=5); d.text((x + 48, y - 2), lab, fill="white", font=fk)
            x += 48 + d.textlength(lab, font=fk) + 70
    return F


def plot_frames(out):
    def rec(name, R="results/"):
        g = json.load(open(R + name + "_640.json"))["groups"]["people"]
        return g["found"] / g["labeled"], g["found"], g["labeled"]
    ratings = collections.defaultdict(list)
    for row in csv.DictReader(open("ratings.csv")):
        ratings[row["game"]].append(float(row["rating"]))
    avg = {g: sum(v) / len(v) for g, v in ratings.items()}
    coco = rec("baseline_coco_val")[0]
    # (game key, label, label offset in points) in the order they appear in the narration
    G = {"rdr2": ("Red Dead Redemption 2", (-30, 22), "right"),
         "minecraft_vanilla": ("Minecraft (shaders on & off)", (22, 18), "left"),
         "zelda": ("Zelda", (0, 26), "center"),
         "skyrim": ("Skyrim", (0, -50), "center"),
         "sims": ("The Sims 4", (22, 0), "left"),
         "fortnite": ("Fortnite", (-24, 0), "right")}
    STEPS = [[], ["rdr2"], ["rdr2", "minecraft_vanilla"], ["rdr2", "minecraft_vanilla", "zelda", "skyrim"],
             ["rdr2", "minecraft_vanilla", "zelda", "skyrim", "sims", "fortnite"]]
    BG, FG, BLUE, GRAY = "#121626", "#ffffff", "#5fa8e8", "#9aa3b8"
    for k, shown in enumerate(STEPS):
        fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        ax.axhline(coco, color=GRAY, ls="--", lw=3)
        ax.text(5.35, coco + 0.02, f"Real photos (COCO): {coco:.0%}", color=GRAY, fontsize=30, ha="right", va="bottom")
        for g in shown:
            r, f, n = rec(g); x = avg[g]; lab, off, ha = G[g]
            new = g in shown and (k == 0 or g not in STEPS[k - 1])
            ax.scatter([x], [r], s=520 if new else 360, color=BLUE, zorder=3, edgecolor=FG if new else BLUE, linewidth=3)
            ax.annotate(f"{lab}: {r:.0%}", (x, r), xytext=off, textcoords="offset points",
                        color=FG, fontsize=30, ha=ha, va="center", fontweight="bold" if new else "normal")
        ax.set_xlim(0.6, 5.4); ax.set_ylim(-0.06, 1.0)
        ax.set_xticks([1, 2, 3, 4, 5]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Realism (our average rating, 1 = least, 5 = most)", color=FG, fontsize=32, labelpad=16)
        ax.set_ylabel("People found", color=FG, fontsize=32, labelpad=16)
        ax.tick_params(colors=FG, labelsize=28)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRAY)
        ax.set_title("How many people does YOLO find?", color=FG, fontsize=44, fontweight="bold", pad=30)
        fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.13)
        fig.savefig(os.path.join(out, f"plot_frame_{k}.png"), facecolor=BG); plt.close(fig)
    print(f"saved {len(STEPS)} plot frames to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--out", default="results/video")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = YOLO(a.model)
    counts = {}
    O = lambda f: os.path.join(a.out, f)
    r, *c1 = overlay(model, "rdr2", "rdr2_07.jpg", 640, 900, (240, 170, 1800, 1080))
    m, *c2 = overlay(model, "minecraft_vanilla", "minecraft_08_vanilla.png", 640, 900, (650, 330, 2000, 1330))
    frame([(r, "Red Dead Redemption 2: rider found"), (m, "Minecraft: villagers missed")],
          "Same detector, two art styles").save(O("hook_rdr2_vs_minecraft.png"))
    counts["hook_rdr2_vs_minecraft.png"] = {"rdr2_07 @640": c1, "minecraft_08_vanilla @640": c2}
    s6, *c1 = overlay(model, "sims", "sims_10.jpg", 640, 900, (280, 120, 1660, 1000))
    s12, *c2 = overlay(model, "sims", "sims_10.jpg", 1280, 900, (280, 120, 1660, 1000))
    frame([(s6, f"640 px: {c1[0]} of {c1[1]} found"), (s12, f"1280 px: {c2[0]} of {c2[1]} found")],
          "Same image, bigger input").save(O("sims_640_vs_1280.png"))
    counts["sims_640_vs_1280.png"] = {"sims_10 @640": c1, "sims_10 @1280": c2}
    z, *c1 = overlay(model, "zelda", "zelda_09.jpg", 640, 1400, (330, 90, 1080, 590))
    frame([(z, f'Zelda: sheep called "cow" ({c1[0]} of {c1[1]} found)')],
          "Style: missed even up close").save(O("fail_zelda_09.png"))
    counts["fail_zelda_09.png"] = {"zelda_09 @640": c1}
    r2, *c1 = overlay(model, "rdr2", "rdr2_07.jpg", 640, 1500, (240, 170, 1800, 1080))
    frame([(r2, f"Red Dead: rider found, distant animals missed ({c1[0]} of {c1[1]})")],
          "Size: missed when far away").save(O("fail_rdr2_07.png"))
    counts["fail_rdr2_07.png"] = {"rdr2_07 @640": c1}
    with open(O("video_frames.json"), "w") as fh:
        json.dump({k: {i: {"found": v[0], "labeled": v[1]} for i, v in d.items()} for k, d in counts.items()},
                  fh, indent=2)
    plot_frames(a.out)
    print(f"saved overlay frames and video_frames.json to {a.out}")


if __name__ == "__main__":
    main()
