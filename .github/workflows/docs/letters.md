---
layout: default
title: Models for Single Letters
permalink: /letters.html
---

# Models for Single Letters

Models for single letters show how a network learns, and train in seconds or minutes. To read real text, use the
[line reader](line-reader.html).

## Two Kinds of Dataset

| | Static | PNG |
|---|---|---|
| Where the letters are | built into the program | images in `IO/images/` |
| Digits | 5×5 grid, 25 inputs, 10 classes | 8×8 grid, 64 inputs, 10 classes |
| Alphanumeric | 8×8 grid, 64 inputs, 62 classes | 16×16 grid, 256 inputs, 62 classes |
| Good for | quick experiments | letters and phrases in real images |

A model only works with the kind of dataset it was trained on.

<p align="center">
    <b>Dataset Types</b><br>
    <img src="diagrams/datasetTypes.png" alt="Dataset Types">
</p>

### Creating the PNG Images

The PNG training images are not tracked in git. Create them once after cloning:

```bash
make fonts              # download about 400 free fonts from Google Fonts (82 MB, into IO/fonts)
make dataset            # render them and the installed fonts: 62,000 letters (needs Python 3 + Pillow)
make dataset-download   # or download the archive attached to the latest release
```

Generation is seeded (`make dataset DATASET_SEED=2` for a different draw). The result still depends on
which fonts are installed, so each folder has a `manifest.json` listing the fonts and their hashes.

## Training

`./miniAI train` alone trains on the built-in alphanumeric letters.

```bash
./miniAI train --dataset digits              # built-in digits, about a second
./miniAI train --data                        # PNG letters and digits
./miniAI train --dataset digits --data /path/to/my/digits
```

**Example output of `train --data`:**
```
=== TRAINING MODE ===

Dataset: PNG from IO/images/alphanumericPNG
Loaded 9300 samples (62 classes) from IO/images/alphanumericPNG
Grid: 16x16 (256 inputs)
Classes: 62

Split by font: 7223 training, 696 validation images (test fonts left out)
Loaded config: Hidden=512, LR=0.0030, adamw
CNN: 256 inputs, 62 classes
  Conv2D     256 -> 3136   160 parameters
  ReLU      3136 -> 3136 
  MaxPool   3136 -> 784  
  Conv2D     784 -> 800    4640 parameters
  ReLU       800 -> 800  
  MaxPool    800 -> 288  
  Dense      288 -> 128    36992 parameters
  ReLU       128 -> 128  
  Dense      128 -> 62     7998 parameters
  Total: 49790 parameters
Optimizer: adamw, learning rate 0.0030, weight decay 0.0100

--- TRAINING PHASE (ALPHANUMERIC) [CNN] ---
Pass 5/1500 | Loss: 0.2564 | Validation: 74.28% (ignoring case 84.05%) | LR: 0.003000 | best
Pass 15/1500 | Loss: 0.1175 | Validation: 77.59% (ignoring case 87.07%) | LR: 0.003000 | best
Pass 25/1500 | Loss: 0.0205 | Validation: 78.16% (ignoring case 87.64%) | LR: 0.003000 | best
No improvement for 60 passes, stopping.
Kept pass 25: 78.16% on validation fonts
Model saved to IO/models/alpha_cnn_png.bin

--- VALIDATION (fonts never trained on) ---
Accuracy: 544/696 (78.16%)
Ignoring case: 87.64%
Weakest characters:  w 0%  o 33%  v 36%  t 39%  X 40%  W 42%  U 50%  E 54%
Top confusions (real->read):  X->x x9  t->T x9  w->W x9  v->V x6  E->B x5  o->O x5  s->S x5  0->O x4

--- STRESS TEST (SALT & PEPPER) (1000 SAMPLES) ---
Robustness Score (2-pixel noise): 68.60%

--- VISUAL DEMO ---
Noisy sample of '1':
(16x16 drawing)
AI Prediction: 'I' (Confidence: 55.64%)

Training complete!
```

## Gradient Histograms

A feedforward network sees each pixel on its own, so a letter one pixel further to the right is new to it. With
`--features hog` it sees instead how strong the edges are in each of 9 directions, in cells of 2×2 pixels (Histogram of
Oriented Gradients, normalized over blocks of 2×2 cells):

```bash
./miniAI train --data --features hog
./miniAI eval --data --features hog
```

Averages of six trainings each, on the test fonts:

| | Right letters | Ignoring case | Wrong characters in phrases | Right letters, trained on one in eight |
|---|---|---|---|---|
| Feedforward, pixels | 85.3% | 91.0% | 12.8% | 79.7% |
| Feedforward, HOG | 87.2% | 92.9% | 15.9% | 82.1% |
| CNN, pixels | 85.6% | 91.8% | 13.1% | 80.5% |

So HOG reads single letters better, above all when there is little to learn from, but phrases worse. Use it for letters
that are already apart; the default stays on pixels. It also makes the network larger: 935,486 weights, against 163,390
on pixels and 49,790 in the CNN. On the built-in digits of 5×5 pixels it does not help: there are hardly any edges, and
noise spoils it.

The histograms are the first layer of the network, so the model file says that it uses them, and commands given `--model`
need no `--features`.

## Accuracy on Unseen Fonts

```bash
./miniAI eval --data                  # validation fonts: use while tuning
./miniAI eval --data --split test     # test fonts: only for final numbers
./miniAI eval --data --verbose        # also prints what each phrase was read as
```

PNG images are assigned by font name (`VAL_FONTS` and `TEST_FONTS` in `src/dataset/Dataset.c`):

| Split | Fonts | Used for |
|---|---|---|
| train | everything else | training |
| val | Comic Sans, Courier, FreeMono, Noto | early stopping, benchmark, tuning |
| test | Georgia, Trebuchet, Ubuntu, Roboto | final numbers |

Training keeps the weights that scored best on the validation fonts and stops when they no longer improve.
Images whose names match no held-out font are all used for training.

`eval` also reports the character error rate (CER: edits needed to fix the text, divided by its length) on the
phrases in `IO/images/testPhrases/labels.tsv`, and on 80 web-style lines in `screens.tsv`: small and coloured text,
dark mode, one held-out font each. To measure real web pages, capture labelled lines from the sites in
`tools/screenPages.tsv` and pass them with `--phrases` (see `tools/captureScreens.py`). Recreate the built-in ones with `python3 tools/generatePhrases.py --eval` and `--screens`.

## One Image

```bash
# Test with single image (PNG mode automatic!):
./miniAI test --dataset digits --image test.png

# The system automatically:
# 1. Uses PNG mode when --image is provided.
# 2. Reads the network's layers and characters from the model file.
# 3. Shows top-5 predictions with confidence.
```

**Example output:**
```
=== TESTING MODE ===

Testing single image: test.png

Loaded CNN model from IO/models/alpha_cnn_png.bin
Loading image: test.png
Image size: 48x48 pixels, 1 channels
Preprocessing to 16x16 grid...

(16x16 drawing)

=== PREDICTION ===
Character: 'A'
Confidence: 100.00%

Top 5 predictions:
  1. 'A' - 100.00%
  2. 'a' - 0.00%
  3. '5' - 0.00%
  4. 'B' - 0.00%
  5. 'n' - 0.00%
```

## Phrases

```bash
# Recognize alphanumeric phrase
./miniAI recognize --dataset alpha --image phrase.png

# Recognize digits only
./miniAI recognize --dataset digits --image numbers.png
```

**Example output:**
```
=== PHRASE RECOGNITION MODE ===

Loading and segmenting phrase from: IO/images/testPhrases/val/Comic_Sans_MS_alpha1.png
Segmented 19 elements (chars + spaces + newlines)
Grid: 16x16 (256 inputs per character)

Loaded CNN model from IO/models/alpha_cnn_png.bin

========================================
         RECOGNIZED PHRASE
========================================

  "The quick brown fox"

--- Character Details ---
Pos | Char | Confidence
----|------|------------
  0 |  T   |   100.00%
  1 |  h   |   100.00%
  2 |  e   |   90.51%
  3 |      | (space)
  4 |  q   |   100.00%
  5 |  u   |   100.00%
  6 |  i   |   99.98%
  7 |  c   |   93.08%
  8 |  k   |   100.00%
  9 |      | (space)
 10 |  b   |   100.00%
 11 |  r   |   100.00%
 12 |  o   |   99.11%
 13 |  w   |   88.90%
 14 |  n   |   99.98%
 15 |      | (space)
 16 |  f   |   100.00%
 17 |  o   |   99.11%
 18 |  x   |   99.89%

========================================
```

## Best Settings

The system includes automatic grid search for optimal hyperparameters (benchmarking):

```bash
# Benchmark static dataset
./miniAI benchmark --dataset digits --static --reps 3

# Benchmark PNG dataset
./miniAI benchmark --dataset digits --data --reps 5
```

**Example output:**
```
RESULT Hidden=16   LR=0.0003 |  92.54% +- 0.44
RESULT Hidden=16   LR=0.0010 |  92.98% +- 0.00
RESULT Hidden=16   LR=0.0020 |  93.86% +- 0.00
RESULT Hidden=16   LR=0.0040 |  94.30% +- 0.44
RESULT Hidden=16   LR=0.0100 |  93.86% +- 0.00
RESULT Hidden=16   LR=0.0200 |  94.74% +- 0.88
...
WINNER: Hidden=64, LR=0.0100 (Avg: 95.18%)
Saved optimized config to IO/configs/best_config_digits_png.txt
```
**Note**: simplified output. It tests every hidden size in {16, 32, 64, 128, 256, 512, 1024} for every learning rate in {0.0003, 0.001, 0.002, 0.004, 0.01, 0.02}.
