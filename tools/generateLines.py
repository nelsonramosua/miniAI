#!/usr/bin/env python3
"""Draw labelled lines of text the way web pages show them, to train the line reader.

Writes IO/lines/train.lines and val.lines (format: headers/dataset/LineDataset.h). Lines are English
words and numbers without punctuation, in many fonts, weights, sizes and colours. Fonts held out for
validation only appear in val.lines; those held out for testing appear in neither.

    python3 tools/downloadFonts.py
    python3 tools/generateLines.py --train 300000
    ./miniAI train --lines IO/lines
"""
import argparse
import glob
import multiprocessing
import os
import random
import struct

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import generateCharsMultiFont as chars

# As in src/dataset/Dataset.c
VAL_SYSTEM = ("comic", "cour", "freemono", "noto")
TEST_SYSTEM = ("georgia", "trebuc", "ubuntu", "roboto")
DICTIONARY = "/usr/share/dict/words"
COMMON = """the of and to a in is you that it he was for on are as with his they I at be this have from or one had by
word but not what all were we when your can said there use an each which she do how their if will up other about out
many then them these so some her would make like him into time has look two more write go see number no way could people
my than first water been call who oil its now find long down day did get come made may part over new sound take only
little work know place year live me back give most very after thing our just name good sentence man think say great where
help through much before line right too mean old any same tell boy follow came want show also around form three small set
put end does another well large must big even such because turn here why ask went men read need land different home us
move try kind hand picture again change off play spell air away animal house point page letter mother answer found study
still learn should world high every near add food between own below country plant last school father keep tree never start
city earth eye light thought head under story saw left few while along might close something seem next hard open example
begin life always those both paper together got group often run important until children side feet car mile night walk
white sea began grow took river four carry state once book hear stop without second later miss idea enough eat face watch
far really almost let above girl sometimes mountain cut young talk soon list song being leave family it search free
online site web email link code data software security support privacy cookies settings account sign log download upload
menu contact service services product products price shop cart order shipping news article blog post comment comments
share video photo image gallery music game games mobile app apps website browser server network internet computer
technology science health business education government community history culture travel sports weather policy terms
conditions rights reserved copyright powered version update release latest documentation guide tutorial reference examples
developer developers design project projects source open tools features overview introduction getting started resources
events team careers jobs press media partners customers company global international national university research
learning teaching student program public private local today tomorrow yesterday Monday Tuesday Wednesday Thursday Friday
Saturday Sunday January February March April June July August September October November December English language
password username profile settings help center feedback report issue request submit cancel continue accept reject close
save edit delete create view details information available popular related recommended categories tags archive previous
subscribe newsletter follow join member membership donate welcome thank please click button window file files folder
""".split()

DICTIONARY_WORDS = []
FONTS = {}


def load_words():
    with open(DICTIONARY) as f:
        return [w for w in f.read().split() if w.isascii() and w.isalpha() and len(w) <= 14]


def draws_lower_case(path):
    """False for fonts that show small letters as capitals, whose labels would be wrong."""
    font = chars.load_font(path, 60, 600)   # thin strokes all look alike when reduced
    same = 0
    for pair in ("aA", "eE", "gG", "rR", "nN"):
        shapes = []
        for c in pair:
            mask = font.getmask(c, "L")
            if not mask.size[0] or not mask.size[1]:
                return False
            shapes.append(Image.frombytes("L", mask.size, bytes(mask)).resize((16, 16), Image.BOX).tobytes())
        same += sum(abs(a - b) for a, b in zip(*shapes)) / 256 < 28
    return same < 3


def find_fonts():
    fonts = {"train": [], "val": []}
    seen = set()
    for path in chars.FONT_CANDIDATES + sorted(glob.glob(os.path.join(chars.FONT_DIR, "*.ttf"))):
        try:
            face = ImageFont.truetype(path, 12).getname()
        except OSError:
            continue
        if face in seen:
            continue
        seen.add(face)
        name = os.path.basename(path).lower()
        split = ("val" if name.startswith("val-") or name.startswith(VAL_SYSTEM) else
                 "test" if name.startswith("test-") or name.startswith(TEST_SYSTEM) else "train")
        if split != "test":
            fonts[split].append((path, draws_lower_case(path)))
    return fonts


def random_word(rng):
    kind = rng.random()
    if kind < 0.50:
        return rng.choice(COMMON)
    if kind < 0.86:
        return rng.choice(DICTIONARY_WORDS)
    if kind < 0.94:
        return str(rng.choice((rng.randint(0, 99), rng.randint(1900, 2030), rng.randint(0, 99999))))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    if kind < 0.97:   # names of things: getElement, HTTP2, x86
        word = rng.choice(COMMON) + rng.choice(COMMON).capitalize()
        return word if rng.random() < 0.6 else "".join(rng.choices(letters[:26] + letters[52:], k=rng.randint(2, 6)))
    return "".join(rng.choices(letters, k=rng.randint(1, 10)))


def random_text(rng):
    words = [random_word(rng) for _ in range(rng.choice((1, 1, 2, 2, 3, 3, 4, 5, 6)))]
    style = rng.random()
    if style < 0.18:
        return " ".join(words).upper()
    if style < 0.45:
        return " ".join(w[0].upper() + w[1:] for w in words)
    text = " ".join(words)
    return text[0].upper() + text[1:] if style < 0.65 else text


def random_colours(rng):
    """Text and background with enough contrast to read."""
    def colour():
        if rng.random() < 0.5:
            v = rng.choice((0, 255, rng.randint(0, 60), rng.randint(200, 255)))
            return tuple(min(255, max(0, v + rng.randint(-8, 8))) for _ in range(3))
        return tuple(rng.randint(0, 255) for _ in range(3))

    def light(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    while True:
        ink, paper = colour(), colour()
        if abs(light(ink) - light(paper)) > rng.choice((50, 90, 130)):
            return ink, paper


def draw_line(text, font_path, rng):
    """One line as a grayscale crop."""
    size = rng.choice((rng.uniform(10, 18), rng.uniform(13, 26), rng.uniform(20, 48)))
    # Browsers place letters at fractions of a pixel: draw large, then reduce
    zoom = 1 if rng.random() < 0.3 else rng.choice((3, 4))
    font = chars.load_font(font_path, max(8, round(size * zoom)), rng.choice((None, 300, 400, 500, 600, 700, 800)))
    spacing = 0.0
    if rng.random() < 0.25:
        spacing = rng.choice((rng.uniform(-0.05, 0), rng.uniform(0, 0.1), rng.uniform(0.1, 0.35))) * size * zoom
    stroke = 0
    if zoom > 1 and rng.random() < 0.12:
        stroke = max(1, round(size * zoom / 40))   # a browser's imitation of bold

    if spacing:
        # Kerning included: each letter starts where the text before it ends
        starts = [font.getlength(text[:i + 1]) - font.getlength(text[i]) + i * spacing for i in range(len(text))]
    else:
        starts = [0]
    pieces = list(text) if spacing else [text]
    ascent, descent = font.getmetrics()
    margin = int(size * zoom)
    width = int(starts[-1] + font.getlength(pieces[-1])) + 2 * margin
    mask = Image.new("L", (width, ascent + descent + 2 * margin), 0)
    draw = ImageDraw.Draw(mask)
    for x, piece in zip(starts, pieces):
        draw.text((margin + x, margin), piece, fill=255, font=font, stroke_width=stroke)
    if rng.random() < 0.08:   # imitation of italic
        slant = rng.uniform(0.1, 0.25)
        mask = mask.transform(mask.size, Image.AFFINE, (1, slant, -slant * (margin + ascent), 0, 1, 0), Image.BILINEAR)
    box = mask.getbbox()
    if not box:
        return None

    underlined = rng.random() < 0.13
    if underlined:
        y = margin + ascent + round(size * zoom * rng.uniform(0.05, 0.2))
        thick = max(1, round(size * zoom * rng.uniform(0.04, 0.09)))
        line = ImageDraw.Draw(mask)
        if rng.random() < 0.5:   # browsers leave gaps around descenders
            hole = mask.crop((0, y - thick, mask.width, y + 2 * thick)).filter(ImageFilter.MaxFilter(2 * thick + 1))
            strip = Image.new("L", (mask.width, thick), 0)
            ImageDraw.Draw(strip).rectangle((box[0], 0, box[2], thick), fill=255)
            strip.paste(0, (0, 0), hole.crop((0, thick, mask.width, 2 * thick)))
            mask.paste(255, (0, y), strip)
        else:
            line.rectangle((box[0], y, box[2], y + thick - 1), fill=255)
        box = mask.getbbox()

    pads = [rng.uniform(0, 5) * zoom for _ in range(4)]
    box = (max(0, int(box[0] - pads[0])), max(0, int(box[1] - pads[1])),
           min(mask.width, int(box[2] + pads[2])), min(mask.height, int(box[3] + pads[3])))
    mask = mask.crop(box)
    if zoom > 1:
        stretch = rng.uniform(0.85, 1.15) if rng.random() < 0.3 else 1.0
        mask = mask.resize((max(4, round(mask.width * stretch / zoom)), max(6, round(mask.height / zoom))), Image.BOX)

    ink, paper = random_colours(rng)
    background = Image.new("RGB", mask.size, paper)
    if rng.random() < 0.15:   # gradients and photographs
        other = tuple(min(255, max(0, c + rng.randint(-60, 60))) for c in paper)
        if rng.random() < 0.5:
            shade = Image.linear_gradient("L").rotate(rng.choice((0, 90, 180, 270))).resize(mask.size)
        else:
            shade = Image.frombytes("L", (12, 3), rng.randbytes(36)).resize(mask.size, Image.BICUBIC)
        background = Image.composite(Image.new("RGB", mask.size, other), background, shade)
    image = Image.composite(Image.new("RGB", mask.size, ink), background, mask)
    if rng.random() < 0.08:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.7)))
    image = image.convert("L")
    if rng.random() < 0.08:
        noise = Image.effect_noise(image.size, rng.uniform(4, 16))
        image = Image.blend(image, noise, 0.12)
    return image


def draw_chunk(job):
    split, chunk, count, seed = job
    rng = random.Random(f"{seed}-{split}-{chunk}")
    out = []
    while len(out) < count:
        path, has_lower = rng.choice(FONTS[split])
        text = random_text(rng)
        if not has_lower:
            text = text.upper()
        image = draw_line(text, path, rng)
        if image is None or image.width > 2000 or image.width < 3:
            continue
        data = text.encode("ascii")
        out.append(struct.pack("<HHH", image.width, image.height, len(data)) + data + image.tobytes())
    return b"".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="IO/lines")
    parser.add_argument("--train", type=int, default=300000, help="number of training lines")
    parser.add_argument("--val", type=int, default=2000, help="number of validation lines")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    DICTIONARY_WORDS.extend(load_words())
    FONTS.update(find_fonts())
    print({split: f"{len(found)} fonts, {sum(not low for _, low in found)} without lower case" for split, found in FONTS.items()})
    os.makedirs(args.output, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for split, total in (("val", args.val), ("train", args.train)):
            jobs = [(split, i, min(500, total - i * 500), args.seed) for i in range((total + 499) // 500)]
            with open(os.path.join(args.output, f"{split}.lines"), "wb") as f:
                f.write(b"LINE" + struct.pack("<i", total))
                for data in pool.imap(draw_chunk, jobs):
                    f.write(data)
            print(f"Wrote {total} lines to {f.name}")


if __name__ == "__main__":
    main()
