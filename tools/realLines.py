#!/usr/bin/env python3
"""Cuts lines of text out of real photographs, to train the line reader on beside the drawn ones.

    python3 tools/realLines.py --cord IO/real/cord --textocr IO/real/textocr --wildreceipt IO/real/wildreceipt --bressay IO/real/bressay.zip
    python3 tools/generateLines.py --real IO/lines/real

The collections have to be downloaded first; any of them can be left out. The first two are CC BY 4.0:
- CORD v2 (Park et al., 2019), photographed receipts: the train-*.parquet files from
  https://huggingface.co/datasets/naver-clova-ix/cord-v2. Needs the Python package pyarrow.
- TextOCR (Singh et al., 2021), words in photographs: TextOCR_0.1_train.json, TextOCR_0.1_val.json and
  train_val_images.zip from https://textvqa.org/textocr/dataset
- WildReceipt (Sun et al., 2021), photographed receipts: https://download.openmmlab.com/mmocr/data/wildreceipt.tar
- BRESSAY (Neto et al., 2024), handwritten Brazilian essays, for research and teaching that is not commercial:
  bressay.zip from https://zenodo.org/records/11637681
Only the training parts are used, so that the others can serve as tests.
"""

import argparse
import glob
import io
import json
import math
import multiprocessing
import os
import random
import re
import struct
import zipfile

from PIL import Image, ImageFilter

from generateLines import CHARACTERS

KNOWN = set(CHARACTERS)
SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "…": "...", "·": "•"})
GLUED = re.compile(r"[a-z][A-Z]|[^\W\d]\d|\d[^\W\d]|[^\W\d]{10}|[,.:;'&][^\W\d]")   # may be several words
MAX_HEIGHT = 56        # pixels kept of a line; the reader itself sees 24
VAL_SHARE = 0.03       # of the receipts
ARCHIVES = {}


def level_crop(image, corners, rng):
    """The words with the given corners, turned level, with a little paper around them.

    `corners` has for each word its top left, top right, bottom right and bottom left."""
    left, right = corners[0], corners[-1]
    ax, ay = ((left[0][i] + left[3][i]) / 2 for i in (0, 1))
    bx, by = ((right[1][i] + right[2][i]) / 2 for i in (0, 1))
    angle = math.atan2(by - ay, bx - ax)
    if abs(angle) > 0.35:
        return None
    cos, sin = math.cos(angle), math.sin(angle)
    along = [((x - ax) * cos + (y - ay) * sin, -(x - ax) * sin + (y - ay) * cos) for c in corners for x, y in c]
    x0, x1 = min(p[0] for p in along), max(p[0] for p in along)
    y0, y1 = min(p[1] for p in along), max(p[1] for p in along)
    high = y1 - y0
    if high < 9 or x1 - x0 < 4:
        return None
    x0, x1 = x0 - high * rng.uniform(0, 0.25), x1 + high * rng.uniform(0, 0.25)
    y0, y1 = y0 - high * rng.uniform(0, 0.12), y1 + high * rng.uniform(0, 0.12)
    scale = min(1.0, MAX_HEIGHT / (y1 - y0))
    size = max(3, round((x1 - x0) * scale)), max(6, round((y1 - y0) * scale))
    if size[0] > 2000:
        return None

    def back(u, v):
        return ax + u * cos - v * sin, ay + u * sin + v * cos
    quad = [c for u, v in ((x0, y0), (x0, y1), (x1, y1), (x1, y0)) for c in back(u, v)]
    if scale < 0.6:   # keep thin strokes: draw it larger first, then reduce
        large = image.transform((size[0] * 2, size[1] * 2), Image.QUAD, quad, Image.BICUBIC)
        return large.resize(size, Image.BOX)
    return image.transform(size, Image.QUAD, quad, Image.BICUBIC)


def unlabelled(image, before, after):
    """Whether something is printed between two words: some words of the receipts have no label."""
    high = before[3][1] - before[0][1]
    x0, x1 = before[1][0] + 0.25 * high, after[0][0] - 0.25 * high
    y0, y1 = max(before[1][1], after[0][1]) + 0.1 * high, min(before[2][1], after[3][1]) - 0.1 * high
    if x1 - x0 < 0.4 * high or y1 - y0 < 4:
        return False
    low, paper = image.crop((*map(round, before[0]), *map(round, before[2]))).getextrema() if before[2][0] > before[0][0] else (0, 255)
    middle = (low + paper) / 2
    marks = image.crop(tuple(map(round, (x0, y0, x1, y1)))).filter(ImageFilter.MedianFilter(3)).point([255 if v < middle else 0 for v in range(256)]).getbbox()
    return marks is not None and marks[2] - marks[0] > 0.3 * high


def off_line(corners):
    """Whether a word stands in another row than the first and the last."""
    middle = [(sum(p[0] for p in c) / 4, sum(p[1] for p in c) / 4) for c in corners]
    high = min(c[3][1] - c[0][1] for c in corners)
    (ax, ay), (bx, by) = middle[0], middle[-1]
    return any(abs(y - ay - (by - ay) * (x - ax) / max(1, bx - ax)) > 0.6 * high for x, y in middle) or abs(by - ay) > 0.35 * abs(bx - ax) + high


def record(image, text):
    data = text.encode("cp1252")
    return struct.pack("<HHH", image.width, image.height, len(data)) + data + image.tobytes()


def receipt_lines(job):
    """The lines of one receipt, several times with other margins and breaks."""
    data, truth, copies, seed = job
    rng = random.Random(seed)
    image = Image.open(io.BytesIO(data)).convert("L")
    rows = {}
    for part in json.loads(truth)["valid_line"]:
        for w in part["words"]:
            q = w["quad"]
            corners = [(q[f"x{i}"], q[f"y{i}"]) for i in (1, 2, 3, 4)]
            rows.setdefault(w["row_id"], []).append((corners, w["text"].translate(SAME)))
    out = []
    for _ in range(copies):
        for words in rows.values():
            words.sort(key=lambda w: w[0][0][0])
            widest, line = rng.choice((1.2, 3.0)), []
            for w in words + [None]:
                if line and (w is None or w[0][0][0] - line[-1][0][1][0] > widest * (w[0][3][1] - w[0][0][1])
                             or unlabelled(image, line[-1][0], w[0])):
                    text = " ".join(t for _, t in line)
                    if text and set(text) <= KNOWN:
                        crop = None if off_line([c for c, _ in line]) else level_crop(image, [c for c, _ in line], rng)
                        if crop:
                            out.append(record(crop, text))
                    line = []
                if w:
                    line.append(w)
    return out


def photo_words(job):
    """The words of one photograph."""
    archive, name, words, most, seed = job
    rng = random.Random(seed)
    if archive not in ARCHIVES:   # once for each process: its list of files is long
        ARCHIVES[archive] = zipfile.ZipFile(archive)
    image = Image.open(io.BytesIO(ARCHIVES[archive].read(name))).convert("L")
    rng.shuffle(words)
    out = []
    for points, text in words:
        corners = [(points[i], points[i + 1]) for i in range(0, 8, 2)]
        high = math.dist(corners[0], corners[3])
        if high * 0.22 * len(text) > math.dist(corners[0], corners[1]):   # upright, or not whole
            continue
        crop = level_crop(image, [corners], rng)
        if crop:
            out.append(record(crop, text))
        if len(out) == most:
            break
    return out


def has_gap(crop):
    """Whether there is a space between words: columns without ink, wider than between letters."""
    low, high = crop.filter(ImageFilter.MedianFilter(3)).getextrema()
    ink = crop.point([255 if v < (low + high) / 2 else 0 for v in range(256)])
    ink = ink.crop((0, round(crop.height * 0.15), crop.width, round(crop.height * 0.85)))
    empty = [ink.crop((x, 0, x + 1, ink.height)).getbbox() is None for x in range(ink.width)]
    widest = run = 0
    seen = False
    for e in empty:
        if not e:
            widest, run, seen = max(widest, run if seen else 0), 0, True
        else:
            run += 1
    return widest > 0.3 * crop.height


def shop_lines(job):
    """The words and numbers of one receipt of WildReceipt. Its texts leave out spaces, so only pieces of one word."""
    path, pieces, copies, seed = job
    rng = random.Random(seed)
    image = Image.open(path).convert("L")
    out = []
    for _ in range(copies):
        for box, text in pieces:
            corners = [(box[i], box[i + 1]) for i in range(0, 8, 2)]
            if corners[0][1] > corners[3][1]:   # most start at the lower left
                corners = [corners[3], corners[2], corners[1], corners[0]]
            high, wide = math.dist(corners[0], corners[3]), math.dist(corners[0], corners[1])
            if high * 0.2 * len(text) > wide or wide > high * 1.6 * (len(text) + 1):   # not whole, or more than its text
                continue
            crop = level_crop(image, [corners], rng)
            if crop and not has_gap(crop):
                out.append(record(crop, text))
    return out


def written_line(job):
    """One line of an essay, several times with other widths, slants and shades."""
    archive, name, text, copies, seed = job
    rng = random.Random(seed)
    if archive not in ARCHIVES:
        ARCHIVES[archive] = zipfile.ZipFile(archive)
    image = Image.open(io.BytesIO(ARCHIVES[archive].read(name)))
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("L")
    out = []
    for i in range(copies):
        scale = min(1.0, MAX_HEIGHT / image.height)
        size = max(3, round(image.width * scale * (rng.uniform(0.85, 1.15) if i else 1))), max(6, round(image.height * scale))
        if size[0] > 1500:
            continue
        line, paper = image, image.resize((1, 1), Image.BOX).getpixel((0, 0))
        if i:
            slant = rng.uniform(-0.25, 0.25)
            line = image.transform(image.size, Image.AFFINE, (1, slant, -slant * image.height / 2, 0, 1, 0), Image.BICUBIC, fillcolor=paper)
        line = line.resize(size, Image.LANCZOS)
        if i:
            fade, light = rng.uniform(0.6, 1), rng.uniform(0.75, 1.05)
            line = line.point([min(255, round((paper + (v - paper) * fade) * light)) for v in range(256)])
        out.append(record(line, text))
    return out


def shops(folder, copies):
    with open(os.path.join(folder, "train.txt"), encoding="utf-8") as f:
        for i, row in enumerate(map(json.loads, f)):
            pieces = [(a["box"], a["text"].translate(SAME).strip()) for a in row["annotations"]]
            yield os.path.join(folder, row["file_name"]), [p for p in pieces if 0 < len(p[1]) <= 12 and set(p[1]) <= KNOWN and not GLUED.search(p[1])], copies, f"shop-{i}"


def essays(archive, split, copies):
    """Lines without words crossed out, added above or that nobody could read."""
    with zipfile.ZipFile(archive) as z:
        pages = z.read(f"bressay/sets/{split}.txt").decode().split()
        lines = {}
        for name in z.namelist():
            if name.startswith("bressay/data/lines/") and name.endswith(".png"):
                lines.setdefault(name.split("/")[3], []).append(name)
        for page in pages:
            for name in sorted(lines.get(page, [])):
                text = " ".join(z.read(name[:-4] + ".txt").decode("utf-8").translate(SAME).split())
                if text and not re.search(r"--.*--|@@|##|\$\$", text) and set(text) <= KNOWN:
                    yield archive, name, text, copies, name


def receipts(folder, copies):
    import pyarrow.parquet
    for path in sorted(glob.glob(os.path.join(folder, "train-*.parquet"))):
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=16):
            for i, row in enumerate(batch.to_pylist()):
                yield row["image"]["bytes"], row["ground_truth"], copies, f"{os.path.basename(path)}-{i}-{len(row['ground_truth'])}"


def photographs(folder, split, most):
    archive = os.path.join(folder, "train_val_images.zip")
    with zipfile.ZipFile(archive) as z:
        names = {os.path.basename(n): n for n in z.namelist()}
    with open(os.path.join(folder, f"TextOCR_0.1_{split}.json"), encoding="utf-8") as f:
        data = json.load(f)
    for key, ids in data["imgToAnns"].items():
        words = [(a["points"], a["utf8_string"].translate(SAME)) for a in map(data["anns"].get, map(str, ids)) if len(a["points"]) == 8]
        words = [w for w in words if w[1] != "." and set(w[1]) <= KNOWN and w[1].strip()]
        name = names.get(os.path.basename(data["imgs"][key]["file_name"]))
        if words and name:
            yield archive, name, words, most, key


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cord", help="folder with the receipts")
    parser.add_argument("--textocr", help="folder with the photographs")
    parser.add_argument("--wildreceipt", help="folder with train.txt and image_files")
    parser.add_argument("--bressay", help="bressay.zip")
    parser.add_argument("--output", default="IO/lines/real")
    parser.add_argument("--copies", type=int, default=3, help="times each receipt is cut")
    parser.add_argument("--most", type=int, default=8, help="words taken from one photograph")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if not (args.cord or args.textocr or args.wildreceipt or args.bressay):
        parser.error("give the place of at least one collection")

    if args.cord and not glob.glob(os.path.join(args.cord, "train-*.parquet")):
        parser.error(f"{args.cord} has no train-*.parquet")
    os.makedirs(args.output, exist_ok=True)
    found = {"train": [], "val": []}
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        if args.cord:
            every = round(1 / VAL_SHARE)
            for i, lines in enumerate(pool.imap(receipt_lines, receipts(args.cord, args.copies), 4)):
                found["train" if i % every else "val"] += lines if i % every else lines[:len(lines) // args.copies]
            print(f"Receipts: {len(found['train'])} lines, {len(found['val'])} to watch")
        if args.textocr:
            for split, most in (("train", args.most), ("val", 1)):
                before = len(found[split])
                for lines in pool.imap(photo_words, photographs(args.textocr, split, most), 16):
                    found[split] += lines
                    if split == "val" and len(found[split]) - before >= 500:
                        break
                print(f"Photographs: {len(found[split]) - before} words for {split}")
        if args.wildreceipt:
            before, every = len(found["train"]), round(1 / VAL_SHARE)
            for i, lines in enumerate(pool.imap(shop_lines, shops(args.wildreceipt, args.copies), 4)):
                found["train" if i % every else "val"] += lines if i % every else lines[:len(lines) // args.copies]
            print(f"Shops: {len(found['train']) - before} lines")
        if args.bressay:
            before = len(found["train"])
            for lines in pool.imap(written_line, essays(args.bressay, "training", args.copies), 16):
                found["train"] += lines
            for i, lines in enumerate(pool.imap(written_line, essays(args.bressay, "validation", 1), 16)):
                found["val"] += lines if i % 8 == 0 else []
            print(f"Essays: {len(found['train']) - before} lines")
    for split, lines in found.items():
        with open(os.path.join(args.output, f"{split}.lines"), "wb") as f:
            f.write(b"LINE" + struct.pack("<i", len(lines)))
            f.writelines(lines)


if __name__ == "__main__":
    main()
