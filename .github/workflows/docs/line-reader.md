---
layout: default
title: Line Reader
permalink: /line-reader.html
---

# Line Reader

Reads whole lines of text without cutting them into letters, so letters that touch, underlines and tight fonts are no
problem. It knows 133 characters: letters, digits, punctuation, common symbols and the accents of Portuguese.

```bash
make fonts          # about 400 free fonts
make lines          # draw 480,000 labelled lines (4 GB in IO/lines)
make train-lines    # about two hours on 16 cores; saves IO/models/line_reader.bin

./miniAI recognize --model IO/models/line_reader.bin --image screenshot.png   # one or more lines
./miniAI eval --model IO/models/line_reader.bin                               # phrases, validation fonts
```

## How the Demo's Model Was Trained

It was trained in five rounds, each starting from the model before (`train --lines IO/lines --resume`).
The first three had only drawn lines: 6 passes, 4 with a third of the lines looking photographed (averaged with the
first, `tools/averageModels.py`), and 5 with code, formulas and icons as well. For the fourth, `tools/growModel.py` made
the network larger, from 691,686 to 1,064,326 weights, and a quarter of the lines came from real photographs: receipts
and words in street scenes, cut out by `tools/realLines.py`. That took 5 passes over 640,000 lines.

The fifth added handwriting, more receipts and short text in table cells: 8 passes over 755,561 lines, of which 275,561
were real. It read handwriting far better but some receipts slightly worse, so the demo has 90% of its weights and 10% of
those before (`tools/averageModels.py --share 0.9`). That share was chosen on images not used in the tables below. All
rounds together took over sixteen hours on 16 cores.

The real photographs are from [CORD](https://github.com/clovaai/cord) (Park et al., 2019) and
[TextOCR](https://textvqa.org/textocr/) (Singh et al., 2021), both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from WildReceipt (Sun et al., 2021), and from
[BRESSAY](https://zenodo.org/records/11637681) (Neto et al., 2024): handwritten Brazilian essays, for research and
teaching that is not commercial. To train with them, download them as `tools/realLines.py`
says, then:

```bash
python3 tools/realLines.py --cord IO/real/cord --textocr IO/real/textocr --wildreceipt IO/real/wildreceipt --bressay IO/real/bressay.zip
python3 tools/generateLines.py --train 480000 --real IO/lines/real
```

`tools/shrinkModel.py` makes the file of a trained line reader four times smaller, about 1 MB, by storing its weights in
8 bits. On receipts, book pages and web pages it reads as well as before. The demo, the releases and the Docker image use
such a file; to train further, use the large one.

## Accuracy

Character error rate with the language model and the list of known words, in fonts and sites never used for training:

| | Validation | Test |
|---|---|---|
| Clean phrases | 0.0% | 0.0% |
| Drawn web-style lines | 2.4% | 4.6% |
| Lines cut out of real web pages, English | 0.2% | 0.9% |
| Lines cut out of real web pages, Portuguese | 0.0% | 0.1% |

The validation sites guided the design, so the test column is the one to trust. Lines from real pages count
punctuation and accents too. Most of the wrong characters in the drawn test lines are of one line in a thin script
font, which is not read at all.

## Whole Pages

`recognize` also takes a full screenshot. It finds the text among panels, buttons and pictures, and
reads column by column. On windows of 24 test sites it finds 96% of the words, and 90% of what it prints is right.
Much of the rest is text inside pictures, which the pages' own text, used as the reference, does not have. Icons are
mostly told apart from text. Text on photographs is read if it is light or dark throughout.

## Handwriting

On 957 lines of Brazilian essays by hand (BRESSAY, its test part), already cut out of the page, 12.6% of the characters
are wrong; before the fifth round it was 58.4%. That is without the language model and the word list. Whole pages of
notes are much harder: lines, formulas and drawings mix, and the result is seldom usable yet. All of the handwriting it
learned from is in Portuguese.

## Compared with Tesseract

Measured with tesseract.js 7.0.0 and its best English and Portuguese models, on images not used to tune miniAI.
Tesseract read screens as they are and enlarged twice; the better result counts. It ran with its default page mode, and
read photographs as they came: on receipts, cleaning the image first and choosing another mode would help it.

| | miniAI | Tesseract |
|---|---|---|
| 24 web pages: words found | **96.1%** | 85.2% |
| 24 web pages: printed words that are right | **89.8%** | 77.7% |
| 10 screens of code: wrong characters | **3.0%** | 4.8% |
| 112 photographed receipts: words found | **86.5%** | 56.6% |
| 112 photographed receipts: printed words that are right | **88.5%** | 22.1% |
| 30 pages of Portuguese books: words found | 93.9% | 93.7% |
| 30 pages of Portuguese books: printed words that are right | **92.0%** | 88.8% |

miniAI chose by itself between screen and photograph. The receipts are other images than those it was trained on, but of
the same collection (CORD, from Indonesia), so receipts from elsewhere may be read worse. The books are from ESTER-Pt
(CC BY 4.0), which was only used to tune and to measure. The sets are small, so close results may differ on others.

## In the Browser

The [demo page](https://nelsonramosua.github.io/miniAI/demo/) reads images and PDF pages without sending them anywhere,
and marks the text it finds. It also shows why cutting text into letters fails, and lets a feed-forward network and a CNN
name a letter you draw. `make web` compiles miniAI to WebAssembly (needs Emscripten) and `make web-pdf` downloads pdf.js,
which draws PDF pages; then serve `.github/workflows/website/demo` with any web server.

## Language and Known Words

**Language (optional):** e and c, or one word and two, can look the same. `make language` makes a small model of what
usually follows in English, Portuguese and code, `IO/models/language.bin` (4 MB; downloads 120 MB of text). If it is
beside the line reader, each line becomes the text that best fits both the image and the language, so `em quc` is read
as `em que`. Where the image is clear, it decides. The confidences are those of the image alone.

**Known words (optional):** `make words` makes a list of English and Portuguese words, `IO/models/words.txt`. If it is
beside the line reader, a word that is not on it becomes a listed one at most two letters away, provided that fits the
image nearly as well: `condicaonadas` is read as `condicionadas`. Other words, such as names, stay as they are. A 0, 1
or 5 inside a word becomes the letter it looks like if that spells a listed word: `1dentificação`. For another
language, add its words to that file, one per line; the network itself knows only the letters of English and
Portuguese. The Portuguese words come from a dictionary with its own licence, which also covers the copy in the demo:
see `.github/workflows/website/demo/words/LICENSES.txt`.

## Many Images and PDF Documents

`--image` takes several images, folders and PDF documents. With `--output`, the text of each image or
page goes into a file of its own, such as `texts/paper.pdf-002.txt`:

```bash
./miniAI recognize --model IO/models/line_reader.bin --image scans/ paper.pdf --output texts
```

Pages of PDF documents are drawn with `pdftoppm`, from Poppler (`apt install poppler-utils`, `brew install poppler`).
With `--json`, each image takes one row that starts with its `file` and `page`. If an image cannot be read, the others
still are, and the exit code is 1.

**PDF documents that can be searched:** with `--pdf`, the images or pages become one PDF document with the text that was
read lying on them, invisible, so that it can be searched, selected and copied:

```bash
./miniAI recognize --model IO/models/line_reader.bin --image scans/ --pdf scans.pdf
```

JPEG photographs are stored as they are. The text is then not printed; add `--output` or `--json` to have it as well.

**Pages on their side or upside down** are noticed and turned. This takes several times as long, but only for them and
for images that are hard to read.

## For Other Programs

`--json` prints only JSON, with places in pixels:

```bash
./miniAI recognize --json --model IO/models/line_reader.bin --image screenshot.png
```

```json
{"width": 1280, "height": 800, "lines": [
  {"text": "README (Docs)", "x": 100, "y": 273, "width": 105, "height": 13, "confidence": 0.996, "parts": [[100, 273, 105, 13]]}
]}
```

`parts` are the stretches of text that make up the line, such as the columns of a table: x, y, width and height.

<p align="center">
    <b>Line Reader Flow</b><br>
    <img src="diagrams/lineReaderFlow.png" alt="Line reader: from image to text" width="620">
</p>

## How It Works

`lineNormalize()` turns a line into 24 rows of ink. Convolutions slide along it and give, for every
two columns, a score per character plus "nothing new here". `ctcLoss()` (`src/core/Ctc.c`) adds up every way those
columns can spell the right text, so training needs only the text, not where each letter is.

<p align="center">
    <b>Line Reader Network</b><br>
    <img src="diagrams/lineReaderNetwork.png" alt="Layers of the line reader" width="520">
</p>

## Photographs of Paper (Experimental)

`recognize` tries an image as a photograph of a page when reading it as a screen leaves doubts, and keeps the reading
that is surer of more text. `--photo` skips the choice:

```bash
./miniAI recognize --photo --model IO/models/line_reader.bin --image letter.png
```

It evens out the light, removes what surrounds the sheet, straightens it by its ruled lines, erases those lines, parts
lines of text that touch and levels each by its letters (`src/image/Page.c`). The sheet should be clearly brighter than the table. On 112
photographed receipts (CORD) not used for training or tuning it finds 87% of the words, and 89% of what it prints is
right. Small
letters out of focus are often misread. Handwriting is only a beginning, see [Handwriting](#handwriting).

With `--json`, places are on the photograph as it came. As lines slope and bend there, each part also has `edges`: nine
points `[x, top, x, bottom]` from left to right.

## Why Convolutions?

CTC works with any network that gives scores along the line. To see what the convolutions add, a feed-forward network
was trained the same way: its fully connected layers look at a window of 31 columns that slides along the line. Both had
the same 480,000 lines, one pass and nearly as many weights; the model above is larger and was trained for much longer. One run each, on the test sites:

| | Feed-forward + CTC | CNN + CTC |
|---|---|---|
| Weights | 689,204 | 691,686 |
| Errors, lines in English | 3.1% | **1.4%** |
| Errors, lines in Portuguese | 1.2% | **0.3%** |
| Words found on whole pages | 86.2% | **93.7%** |
| Printed words that are right | 84.6% | **87.6%** |
