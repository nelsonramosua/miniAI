#!/usr/bin/env python3
"""Cut labelled lines of text out of real web pages, to measure miniAI on real screenshots.

Opens each page of tools/screenPages.tsv once in a headless browser, without signing in or clicking
anything. The page itself says which text is where, so the labels are exact. Each page contributes a
few lines in as many styles as it has. Only words made of unaccented letters and digits are kept,
from English pages; with --marks, punctuation and accents too, and Portuguese pages.

The crops go to IO/screens, IO/screens-marks or IO/screens-pages (not in git: the content belongs to the sites, and pages change).

    pip install playwright pillow && playwright install chromium
    python3 tools/captureScreens.py
    ./miniAI eval --phrases IO/screens/labels.tsv --split all --verbose
"""
import argparse
import asyncio
import glob
import io
import json
import os
import random
import sys

from PIL import Image

PAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenPages.tsv")
OUTPUT = "IO/screens"
PLAIN = "[A-Za-z0-9]"
# What the line reader knows (tools/generateLines.py), and the marks it reads as one of those
MARKS = r"[!-~—•©®°ªº«»€£×ÀÁÂÃÇÉÊÍÓÔÕÚÜàáâãçéêíóôõúü“”‘’–…·]"

# Runs of clean words on one line, with their style. Text hidden behind something else is skipped.
FIND_LINES = r"""
allowed => {
  // Without a set of characters: every word on its own, also those that might be covered
  const found = [], word = allowed && new RegExp('^' + allowed + '+$'), nodes = [];
  const collect = root => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    while (walker.nextNode()) {
      if (walker.currentNode.nodeType === Node.TEXT_NODE) nodes.push(walker.currentNode);
      else if (!allowed && walker.currentNode.shadowRoot) collect(walker.currentNode.shadowRoot);
    }
  };
  collect(document.body);
  const rgb = c => { const n = c.match(/[\d.]+/g) || [0, 0, 0]; return n.map(Number); };
  for (const node of nodes) {
    const el = node.parentElement;
    if (!el || !/[A-Za-z0-9]/.test(node.data) && allowed) continue;
    if (!allowed && !el.checkVisibility()) continue;   // such as closed menus
    const style = getComputedStyle(el);
    if (style.visibility !== 'visible' || style.fontVariantCaps !== 'normal' || style.writingMode !== 'horizontal-tb') continue;
    if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'OPTION'].includes(el.tagName)) continue;
    let background = null, opacity = 1, tilted = false;
    for (let e = el; e; e = e.parentElement) {
      const s = getComputedStyle(e), c = rgb(s.backgroundColor);
      opacity *= Number(s.opacity);
      if (s.transform !== 'none' && !/^matrix\(1, 0, 0, 1,/.test(s.transform)) tilted = true;
      if (!background && s.backgroundImage !== 'none') background = 'image';
      if (!background && (c.length < 4 || c[3] > 0.9)) background = c.slice(0, 3).join(',');
    }
    if (opacity < (allowed ? 0.5 : 0.2) || allowed && tilted) continue;

    let run = null;
    const flush = () => { if (run) found.push(run); run = null; };
    for (const match of node.data.matchAll(/\S+/g)) {
      const range = document.createRange();
      range.setStart(node, match.index);
      range.setEnd(node, match.index + match[0].length);
      const rects = range.getClientRects(), r = rects[0];
      const clean = allowed ? word.test(match[0]) && rects.length === 1 && r.width > 2 && r.height >= 8 : r && r.width > 1;
      if (!clean) { flush(); continue; }
      const top = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
      const onTop = top && (top === el || el.contains(top) || top.contains(el));
      if (allowed && !onTop) { flush(); continue; }
      let text = match[0];
      if (style.textTransform === 'uppercase') text = text.toUpperCase();
      if (style.textTransform === 'lowercase') text = text.toLowerCase();
      if (style.textTransform === 'capitalize') text = text[0].toUpperCase() + text.slice(1);
      if (run && (Math.abs(run.y - r.y) > 1 || run.words >= (allowed ? 6 : 1))) flush();
      if (!run) run = { text, onTop, words: 1, x: r.x, y: r.y, right: r.right, bottom: r.bottom,
                        font: style.fontFamily.split(',')[0].replace(/["']/g, ''), size: parseFloat(style.fontSize),
                        weight: style.fontWeight, colour: rgb(style.color).slice(0, 3).join(','), background: background || '255,255,255' };
      else { run.text += ' ' + text; run.words++; run.right = r.right; run.bottom = Math.max(run.bottom, r.bottom); }
    }
    flush();
  }
  return found.filter(f => !allowed || f.x >= 3 && f.y >= 3 && f.right < innerWidth - 3 && f.bottom < innerHeight - 3);
}
"""


# Constructed style sheets also work on pages whose security policy forbids inline styles
ADD_STYLE = """css => { const sheet = new CSSStyleSheet(); sheet.replaceSync(css);
                document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet]; }"""
STILL = "*, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important }"
NO_TEXT = ("*, *::before, *::after { color: transparent !important; -webkit-text-fill-color: transparent !important;"
           " text-shadow: none !important; text-decoration-color: transparent !important }")


def cut_line(shown, hidden, line, scale):
    """Crop of a line, or None if its text cannot be seen. `hidden` is the same page without text."""
    from PIL import ImageChops
    box = [round(v * scale) for v in (line["x"] - 2, line["y"] - 1, line["right"] + 1, line["bottom"] + 1)]
    crop = shown.crop(box)
    ink = ImageChops.difference(crop, hidden.crop(box)).convert("L").point(lambda v: 255 if v > 24 else 0)
    bounds = ink.getbbox()
    if not bounds or bounds[2] - bounds[0] < 0.8 * crop.width:
        return None
    # Pieces of the lines above and below touch the edge and are apart from the text itself
    rows = [ink.crop((0, y, ink.width, y + 1)).getbbox() is not None for y in range(ink.height)]
    bands, start = [], None
    for y, inked in enumerate(rows + [False]):
        if inked and start is None:
            start = y
        elif not inked and start is not None:
            bands.append((start, y))
            start = None
    main = max(bands, key=lambda b: b[1] - b[0])
    top = max([b[1] for b in bands if b[0] == 0 and b != main], default=0)
    bottom = min([b[0] for b in bands if b[1] == ink.height and b != main], default=ink.height)
    return crop.crop((0, top, crop.width, bottom))


def is_shown(shown, hidden, line, scale):
    """Whether hiding the text of the page changes the place of this line."""
    from PIL import ImageChops
    box = [max(0, round(v * scale)) for v in (line["x"], line["y"], line["right"], line["bottom"])]
    box[2:] = min(box[2], shown.width), min(box[3], shown.height)
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return False
    ink = ImageChops.difference(shown.crop(box), hidden.crop(box)).convert("L").point(lambda v: 255 if v > 24 else 0).getbbox()
    return bool(ink) and ink[2] - ink[0] >= 0.8 * (box[2] - box[0]) - 2


def drop_covered(words):
    """Of words in the same place, such as a hidden copy of a menu, keeps those on top, or the last."""
    def same_place(a, b):
        across = min(a["right"], b["right"]) - max(a["x"], b["x"])
        down = min(a["bottom"], b["bottom"]) - max(a["y"], b["y"])
        return across > 0.4 * min(a["right"] - a["x"], b["right"] - b["x"]) and down > 0.5 * min(a["bottom"] - a["y"], b["bottom"] - b["y"])
    kept = []
    for word in sorted(words, key=lambda w: not w["onTop"]):   # stable: last in the page wins below
        rivals = [k for k in kept if same_place(k, word)]
        if any(k["onTop"] for k in rivals):
            continue
        kept = [k for k in kept if k not in rivals] + [word]
    return sorted(kept, key=lambda w: (w["y"], w["x"]))


def pick_lines(lines, count, rng):
    """Longest lines first within a style, taking turns between styles."""
    styles = {}
    for line in lines:
        key = (line["font"], round(line["size"]), line["weight"], line["colour"], line["background"])
        styles.setdefault(key, []).append(line)
    groups = [sorted(group, key=lambda l: -len(l["text"])) for group in styles.values()]
    rng.shuffle(groups)
    picked, seen = [], set()
    while groups and len(picked) < count:
        for group in list(groups):
            while group and group[0]["text"] in seen:
                group.pop(0)
            if not group:
                groups.remove(group)
            elif len(picked) < count:
                seen.add(group[0]["text"])
                picked.append(group.pop(0))
    return picked


async def capture(browser, limit, args, number, split, theme, scale, url, wanted="en"):
    name = f"{number:02d}-" + url.split("//")[1].split("/")[0].removeprefix("www.").replace(".", "_")
    async with limit:
        context = await browser.new_context(viewport={"width": 1280, "height": 1600}, locale={"en": "en-US", "pt": "pt-PT"}[wanted],
                                            color_scheme=theme, device_scale_factor=float(scale))
        try:
            page = await context.new_page()
            response = await page.goto(url, wait_until="load", timeout=30000)
            if response and response.status >= 400:
                raise RuntimeError(f"status {response.status}")
            await page.wait_for_timeout(1500)
            await page.evaluate("document.fonts.ready.then(() => 0)")
            language = await page.evaluate("document.documentElement.lang")
            if language and not language.lower().startswith(wanted):
                raise RuntimeError(f"page is in '{language}'")
            await page.evaluate(ADD_STYLE, STILL)
            found = await page.evaluate(FIND_LINES, None if args.pages else MARKS if args.marks else PLAIN)
            shown = Image.open(io.BytesIO(await page.screenshot())).convert("RGB")
            # Slides may have moved on while the picture was taken
            again = {(line["text"], round(line["x"]), round(line["y"]))
                     for line in await page.evaluate(FIND_LINES, None if args.pages else MARKS if args.marks else PLAIN)}
            found = [line for line in found if (line["text"], round(line["x"]), round(line["y"])) in again]
            await page.evaluate(ADD_STYLE, NO_TEXT)
            hidden = Image.open(io.BytesIO(await page.screenshot())).convert("RGB")
            if args.pages:   # the whole window, and the words in it
                shown.save(os.path.join(args.output, f"{name}.png"))
                found = drop_covered([line for line in found if is_shown(shown, hidden, line, float(scale))])
                with open(os.path.join(args.output, f"{name}.txt"), "w", encoding="utf-8") as f:
                    f.writelines(line["text"] + "\n" for line in found)
                print(f"  {name}: {sum(line['text'].count(' ') + 1 for line in found)} words", flush=True)
                return [split]
            visible = []
            for line in found:
                if len(line["text"]) < 4:
                    continue
                line["crop"] = cut_line(shown, hidden, line, float(scale))
                if line["crop"]:
                    visible.append(line)
            rows = []
            for i, line in enumerate(pick_lines(visible, args.lines, random.Random(f"{args.seed}-{url}"))):
                file = f"{name}-{i}.png"
                line.pop("crop").save(os.path.join(args.output, file))
                rows.append((file, split, line, url, theme, scale))
            print(f"  {name}: {len(rows)} lines", flush=True)
            return rows
        except Exception as error:   # one unreachable page must not lose the others
            print(f"  {name}: skipped ({str(error).splitlines()[0][:90]})", file=sys.stderr, flush=True)
            return []
        finally:
            await context.close()


async def run(args):
    from playwright.async_api import async_playwright
    with open(PAGES) as f:
        pages = [line.rstrip("\n").split("\t") for line in f if line.strip() and not line.startswith("#")]
    numbered = [(n, page) for n, page in enumerate(pages, 1) if args.marks or args.pages or page[4:] in ([], ["en"])]
    args.output = args.output or OUTPUT + ("-pages" if args.pages else "-marks" if args.marks else "")
    args.marks |= args.pages
    os.makedirs(args.output, exist_ok=True)
    for old in glob.glob(os.path.join(args.output, "[0-9][0-9]-*.png")):
        os.remove(old)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=args.browser)
        limit = asyncio.Semaphore(args.jobs)
        results = await asyncio.gather(*(capture(browser, limit, args, n, *page) for n, page in numbered))
        await browser.close()
    if args.pages:
        return 0 if any(results) else 1
    rows = [row for result in results for row in result]
    with open(os.path.join(args.output, "labels.tsv"), "w") as f:
        f.write("# image\tdataset\tfonts\ttext (written by tools/captureScreens.py)\n")
        f.writelines(f"{file}\talpha\t{split}\t{line['text']}\n" for file, split, line, *_ in rows)
    with open(os.path.join(args.output, "details.json"), "w") as f:
        json.dump([dict(image=file, split=split, url=url, theme=theme, scale=scale, **line)
                   for file, split, line, url, theme, scale in rows], f, indent=1)
    print(f"{len(rows)} lines from {sum(bool(r) for r in results)} of {len(numbered)} pages in {args.output}")
    return 0 if rows else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cut labelled text lines out of real web pages")
    parser.add_argument("--output", "-o", help="folder for the crops")
    parser.add_argument("--marks", action="store_true", help="keep punctuation and accents, and open the Portuguese pages too")
    parser.add_argument("--pages", action="store_true", help="save whole windows and their words instead of lines")
    parser.add_argument("--lines", type=int, default=8, help="most lines per page")
    parser.add_argument("--jobs", "-j", type=int, default=6, help="pages open at the same time")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--browser", help="path of a Chromium to use instead of Playwright's own")
    sys.exit(asyncio.run(run(parser.parse_args())))
