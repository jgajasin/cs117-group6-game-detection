"""Draw YOLO26n's predictions over our labels for the failure examples on slide 5.

For each chosen screenshot, runs YOLO26n (default confidence, imgsz 640 unless
--imgsz is given) and scores it with the same matching as eval_recall.py.
Then it draws:
    green box   = a labeled object YOLO found (same class, IoU >= 0.5)
    red box     = a labeled object YOLO missed
    yellow box  = a YOLO prediction that overlaps a labeled object, tagged with
                  the class YOLO gave it (shows what it called a missed object)
Predictions that touch no labeled object (benches, umbrellas in empty areas)
are left out to keep the image readable. Each image is cropped to the region
shown on the slide and saved to results/failures/. The found/missed list for
each image is printed and saved to results/failures/failures_<imgsz>.json.

Usage:
    python src/make_failure_images.py                 # the three slide examples
    python src/make_failure_images.py --imgsz 1280    # same images at 1280
"""
import argparse, json, os

from eval_recall import CLASSES, iou, match

# (game folder, file, crop box x1, y1, x2, y2 in pixels, label font size in pixels;
#  sized so labels are about 18 pt when each crop is placed ~4.3 in wide on the slide)
EXAMPLES = [
    ("zelda", "zelda_09.jpg", (330, 90, 1080, 590), 46),
    ("rdr2", "rdr2_07.jpg", (240, 170, 1800, 1080), 92),
    ("sims", "sims_10.jpg", (280, 120, 1660, 1000), 82),
]
GREEN, RED, YELLOW = (40, 200, 60), (230, 30, 30), (255, 210, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results/failures")
    a = ap.parse_args()

    from ultralytics import YOLO
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    model = YOLO(a.model)
    os.makedirs(a.out, exist_ok=True)
    summary = {"model": a.model, "imgsz": a.imgsz,
               "metric": "same class, IoU>=0.5, default conf (0.25)", "images": []}

    for game, fname, crop, font_size in EXAMPLES:
        coco = json.load(open(f"data/games/{game}/annotations.json"))
        catname = {c["id"]: c["name"] for c in coco["categories"]}
        image_id = next(i["id"] for i in coco["images"] if i["file_name"] == fname)
        gts = []
        for x in coco["annotations"]:
            if x["image_id"] == image_id and catname[x["category_id"]] in CLASSES and not x.get("iscrowd", 0):
                bx, by, bw, bh = x["bbox"]
                gts.append((catname[x["category_id"]], [bx, by, bx + bw, by + bh]))

        path = f"data/games/{game}/images/{fname}"
        r = model.predict(path, imgsz=a.imgsz, verbose=False)[0]
        all_preds = [(r.names[int(c)], float(s), b.tolist())
                     for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        # score exactly as eval_recall.py does (only our four classes can match)
        found = match(gts, [p for p in all_preds if p[0] in CLASSES], 0.5)

        img = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(font_path, font_size)
        width = max(6, font_size // 9)
        for (cls, box), ok in zip(gts, found):
            draw.rectangle(box, outline=GREEN if ok else RED, width=width)
        for cls, conf, box in all_preds:
            if max([iou(box, g) for _, g in gts] + [0]) < 0.1:
                continue  # prediction on nothing we labeled
            draw.rectangle(box, outline=YELLOW, width=max(2, width // 2))
            ty = max(0, box[1] - font_size - 6)
            tb = draw.textbbox((box[0], ty), cls, font=font)
            draw.rectangle(tb, fill=YELLOW)
            draw.text((box[0], ty), cls, fill="black", font=font)

        out = os.path.join(a.out, f"fail_{os.path.splitext(fname)[0]}_{a.imgsz}.jpg")
        img.crop(crop).save(out, quality=92)
        print(f"{out}: found {sum(found)} of {len(gts)}")
        for (cls, _), ok in zip(gts, found):
            print(f"    {cls:7s} {'found' if ok else 'missed'}")
        print("    YOLO predicted:", ", ".join(f"{c} {s:.2f}" for c, s, _ in all_preds) or "nothing")
        summary["images"].append({
            "file": fname, "image": out, "found": sum(found), "labeled": len(gts),
            "labels": [{"class": c, "found": bool(ok)} for (c, _), ok in zip(gts, found)],
            "predictions": [{"class": c, "conf": round(s, 2)} for c, s, _ in all_preds]})

    with open(os.path.join(a.out, f"failures_{a.imgsz}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"saved {os.path.join(a.out, f'failures_{a.imgsz}.json')}")


if __name__ == "__main__":
    main()
