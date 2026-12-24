# miniAI

[![Language](https://img.shields.io/badge/language-C-blue.svg)](https://devdocs.io/c/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![CI/CD Pipeline](https://github.com/nelsonramosua/miniAI/workflows/CI%2FCD%20Pipeline/badge.svg)
[![Docker Hub](https://img.shields.io/docker/pulls/nelsonramosua/miniai.svg)](https://hub.docker.com/r/nelsonramosua/miniai)

**miniAI** is an educational implementation of neural networks built entirely from scratch in pure C, with no external machine learning library dependencies. It reads text in screenshots and photographs, in English and Portuguese, with a network trained from nothing: you can [try it in the browser](https://nelsonramosua.github.io/miniAI/demo/). Smaller networks for single letters (feed-forward and CNN) show the fundamentals: forward propagation, backpropagation, weight decay, gradient clipping and hyperparameter search.

## Table of Contents

- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Compilation](#compilation)
- [Static vs PNG Datasets](#Static-vs-PNG-Datasets)
- [Usage](#usage)
- [Command reference](#command-reference)
- [Technical Architecture](#technical-architecture)
- [Unit Tests](#unit-tests)
- [Hyperparameter Configuration](#hyperparameter-configuration)
- [Implementation Details](#implementation-details)
- [Debugging and Troubleshooting](#Debugging-and-Troubleshooting)
- [Educational Concepts](#Educational-Concepts)
- [Possible Extensions](#Possible-Extensions)
- [References and Resources](#References-and-Resources)
- [Technical Notes](#Technical-Notes)
- [Contributing](#Contributing)
- [License](#License)
- [Author](#Author)
- [Acknowledgments](#Acknowledgments)

## Key Features

### Neural Network Architecture
- **Composable Layers**: dense, convolution, pooling, ReLU, dropout and residual layers share one interface; a model is a list of layers.
- **Polymorphic Model Interface**: Virtual table dispatch supporting multiple model types (FeedForward, CNN, line reader).
- **Feed-Forward Network**: Flexible architecture with configurable hidden layers.
- **Convolutional Neural Network (CNN)**: Conv layers, max pooling, and fully connected layers for image recognition.
- **Line Reader**: Convolutions along a whole line of text, trained with CTC, so letters need not be cut apart.
- **Activation Functions**: ReLU for hidden layers, Softmax for output layer.
- **Complete Backpropagation**: Full backpropagation implementation with ReLU derivatives.
- **Optimizers**: AdamW and SGD with momentum, both with decoupled weight decay.
- **Gradient Clipping**: Bounds the norm of the whole gradient, keeping its direction.
- **Reproducible Training**: The same `--seed` gives the same model on any number of threads.
- **Xavier/He Initialization**: Smart weight initialization for faster convergence.

### Recognition Capabilities

#### 1. Digit Recognition (0-9)
**Static Dataset:**
- 5×5 pixel grid (25 input features).
- 10 output classes.
- Fast in-memory training.

**PNG Dataset:**
- 8×8 pixel grid (64 input features).
- 10 output classes.
- Realistic image testing.

#### 2. Alphanumeric Recognition (0-9, A-Z, a-z)
**Static Dataset:**
- 8×8 pixel grid (64 input features).
- 62 output classes.
- Fast training with hardcoded data.

**PNG Dataset:**
- 16×16 pixel grid (256 input features).
- 62 output classes.
- High-resolution character recognition.

#### 3. Phrase Recognition
- Automatic character segmentation.
- Word space detection.
- PNG image processing.
- Full phrase support with alphanumeric characters.

#### 4. Line Reader
- Reads whole lines of text at once, in fonts it has never seen, on screenshots and photographed pages (see [Line Reader](#4-line-reader)).
- Punctuation, symbols and Portuguese accents; an optional language model and list of known words.
- Also runs in the browser, as WebAssembly.

### Unified Command-Line Interface
- **Single executable** (`miniAI`) with multiple commands.
- **train** - Train models with automatic hyperparameter optimization.
- **test** - Test models on datasets or individual images.
- **eval** - Measure accuracy on unseen fonts and character error rate on phrases.
- **benchmark** - Run hyperparameter grid search.
- **recognize** - Read the text in an image: a phrase, a screenshot or a photographed page.

### Memory Management
- **Arena Allocator**: Efficient and deterministic memory allocation system.
- **Scratch Arena**: Temporary recyclable memory between operations.
- **Permanent Arena**: Persistent memory for weights and model structures.

<p align="center">
    <b>Memory Architecture</b><br>
    <img src=".github/workflows/docs/diagrams/memoryArchitecture.png" alt="Memory Architecture">
</p>

### Image Processing
- **PNG Loading**: Native PNG image support via stb_image.
- **Preprocessing**: Glyphs are cropped, centred on their centre of mass and shrunk by area averaging, the same way for training images and phrases.
- **Otsu Threshold**: Automatic adaptive binarization.
- **Character Segmentation**: Detection and extraction of individual characters in phrases.

### Evaluation Tools
- **Robustness Testing**: Evaluation with artificial noise (salt & pepper).
- **Held-out Fonts**: PNG datasets are split by font, so accuracy is measured on fonts the model never saw.
- **Weakest Characters and Top Confusions**: Shows which characters fail and what they are read as.
- **Character Error Rate**: `eval` reads labelled phrase images, covering segmentation and recognition together.
- **Automatic Benchmarking**: Grid search for hyperparameter optimization.
- **Confidence Metrics**: Output probabilities for each prediction.

## Project Structure

```
miniAI/
├── headers/                   # One header per file in src/, in the same folders
│
├── src/
│   ├── cli/                   # Command line
│   │   ├── ArgParse.c         # Options
│   │   ├── Commands.c         # Choice of command
│   │   ├── Common.c           # Opening datasets, settings and models
│   │   └── commands/          # Train.c, Test.c, Eval.c, Benchmark.c, Recognize.c
│   ├── core/                  # Networks
│   │   ├── Arena.c            # Memory (arena allocator)
│   │   ├── Tensor.c           # Matrix operations and activations
│   │   ├── Grad.c             # Derivatives of activations
│   │   ├── Optim.c            # AdamW, SGD with momentum, gradient clipping
│   │   ├── ModelInterface.c   # Makes a model by type
│   │   ├── Ctc.c              # Loss and reading for lines without letter positions
│   │   ├── Language.c         # Settles look-alikes by what usually follows (CTC beam search)
│   │   ├── Words.c            # Settles words with a list of known ones
│   │   ├── layers/            # Dense.c, Conv2D.c, MaxPool.c, Activations.c, LineLayers.c; Layer.c
│   │   └── models/
│   │       ├── Sequential.c   # Training, prediction and model files for any list of layers
│   │       ├── FeedForward.c  # Layers of the feed-forward network
│   │       ├── CNN.c          # Layers of the convolutional network
│   │       └── LineReader.c   # Reads lines, screenshots and photographed pages
│   ├── dataset/               # Data and training
│   │   ├── Dataset.c          # Letters, built in or from PNGs, split by font
│   │   ├── LineDataset.c      # Lines of text and the line reader's training loop
│   │   ├── Metrics.c          # Accuracy, confusions, edit distance; joins letters into text
│   │   └── TestUtils.c        # Training loop for letters, noise test, benchmark, settings
│   ├── image/                 # Images
│   │   ├── ImageLoader.c      # PNG loader
│   │   ├── ImagePreprocess.c  # Grey levels, threshold, polarity
│   │   ├── Glyph.c            # Letter normalization shared by training and recognition
│   │   ├── Segmenter.c        # Cuts a phrase into letters
│   │   ├── LineLayout.c       # Upper/lower case from letter heights
│   │   ├── WordContext.c      # Lookalikes (l/I/1, O/0) from the rest of the word
│   │   ├── LineImage.c        # Normalizes lines of text; columns and reading order
│   │   ├── ScreenText.c       # Finds text among panels, buttons and pictures
│   │   ├── Page.c             # Photographs of paper: light, straightening, ruled lines
│   │   └── HOG.c              # Gradient histograms (not connected to any model yet)
│   ├── utils/                 # Random.c, TextEncoding.c (UTF-8), Utils.c
│   ├── web/WebApi.c           # Functions for the browser (make web)
│   └── tests/                 # One file per area, run by Tests.c (make unit-tests)
│
├── IO/                        # Input and output
│   ├── MemoryDatasets.c/.h    # Built-in letters
│   ├── images/                # digitsPNG/ and alphanumericPNG/ (make dataset, not in git), testPhrases/
│   ├── fonts/, lines/         # Fonts (make fonts) and lines of text (make lines), not in git
│   ├── models/                # Trained models (.bin), language.bin (make language), words.txt (make words)
│   ├── configs/               # Best settings found by benchmark
│   ├── external/stb_image.h         # Image decoder
│   └── external/stb_image_write.h   # Image encoder, for PDF documents
│
├── tools/                     # Python, only to prepare data and documentation
│   ├── downloadFonts.py       # Fonts for training, listed in googleFonts.tsv (make fonts)
│   ├── generateCharsMultiFont.py # PNG letters (make dataset)
│   ├── generateLines.py       # Labelled lines for the line reader (make lines)
│   ├── makeWords.py           # List of known words (make words)
│   ├── makeLanguage.py        # Language model (make language)
│   ├── captureScreens.py      # Labelled lines from real web pages, listed in screenPages.tsv
│   ├── generatePhrases.py     # Test phrases
│   ├── generateChars.py       # PNG letters in one font
│   ├── averageModels.py       # Average of two models
│   └── drawDiagrams.py        # The diagrams below (make diagrams)
│
├── .github/workflows/         # CI, releases, documentation (docs/) and website with the demo (website/)
├── AIHeader.h                 # Constants
├── miniAI.c                   # Entry point
└── Makefile
```

### Module Dependencies

<p align="center">
    <b>Module Dependencies</b><br>
    <img src=".github/workflows/docs/diagrams/moduleDependencies.png" alt="Module Dependencies">
</p>

## PNG Datasets

The PNG training images are not tracked in git. Create them once after cloning:

```bash
make fonts              # download about 400 free fonts from Google Fonts (82 MB, into IO/fonts)
make dataset            # render them and the installed fonts: 62,000 letters (needs Python 3 + Pillow)
make dataset-download   # or download the archive attached to the latest release
```

Generation is seeded (`make dataset DATASET_SEED=2` for a different draw). The result still depends on
which fonts are installed, so each folder has a `manifest.json` listing the fonts and their hashes.

## Compilation

### Prerequisites
- C Compiler (GCC recommended, but you can change that in Makefile).
- Make.
- POSIX system (Linux, macOS, WSL). On macOS, `brew install libomp` first.
- Standard math library (`libm`).
- Python 3 (for PNG generation scripts).

### Build

```bash
# Build miniAI executable
make

# Clean build files
make clean

# Clean models only
make clean-models

# Clean configs only
make clean-configs

# Clean everything
make clean-all

# Complete rebuild
make rebuild

# Build the code reference in docs/html (needs Doxygen)
make docs

# View help
make help
```

### Quick Start Examples

```bash
# Train with static dataset (fast, 5×5 digits)
make train-static-digits

# Train with PNG dataset (more realistic, 8×8 digits)
make train-png-digits

# Resume training from a saved model
make train-resume-static-digits

# Test static model
make test-static

# Test PNG model
make test-png

# Run benchmark
make benchmark-static

# Run unit tests
make unit-tests

# Show version
make version
```

## Static vs PNG Datasets

miniAI currently supports two types of datasets, for flexibility and performance:

### Static Datasets (In-Memory)
- **Digits**: 5×5 grid (25 inputs), hardcoded perfect samples.
- **Alpha**: 8×8 grid (64 inputs), hardcoded perfect samples.
- **Advantages**: Very fast training, no I/O overhead.
- **Use case**: Quick experiments, hyperparameter tuning.
- **Models**: `digit_brain.bin`, `alpha_brain.bin`.

### PNG Datasets (Realistic)
- **Digits**: 8×8 grid (64 inputs), PNG images.
- **Alpha**: 16×16 grid (256 inputs), high-res PNG images.
- **Advantages**: Realistic testing, external image support.
- **Use case**: Production models, phrase recognition.
- **Models**: `digit_brain_png.bin`, `alpha_brain_png.bin`.

<p align="center">
    <b>Dataset Types</b><br>
    <img src=".github/workflows/docs/diagrams/datasetTypes.png" alt="Dataset Types">
</p>

### Important Notes

**Models are NOT interchangeable!** A model trained on static data cannot be used with PNG data (and vice-versa) due to different input dimensions!

**Correct usage:**
```bash
# Train static -> Test static
./miniAI train --dataset digits --static
./miniAI test [--model IO/models/digit_brain.bin] --dataset digits --static
# model can be inferred by dataset type.

# Train PNG → Test PNG
./miniAI train --dataset digits --data
./miniAI test --dataset digits --data
```

**Incorrect usage (dimension mismatch):**
```bash
# Don't mix static model with PNG dataset!
./miniAI test --model IO/models/digit_brain.bin --dataset digits --data
# Error: IO/models/digit_brain.bin reads 25 inputs and 10 characters; this command needs 64 inputs and 10 characters.
#        Check --dataset, --grid and --static.
```

## Usage

### 1. Training Models

<p align="center">
    <b>Training Data Flow</b><br>
    <img src=".github/workflows/docs/diagrams/trainingDataFlow.png" alt="Training Data Flow">
</p>

#### Static Dataset (Faster)
```bash
# Train digits (5×5, fast)
./miniAI train --dataset digits [--static]
# --static flag is by default in the operations it is defined. It is not mandatory passing it.

# Train static alphanumeric (8×8, fast)
./miniAI train [--dataset alpha]
# alphanumeric dataset is default, not mandatory passing it.
# so, ./miniAI train --dataset alpha --static 
# =   ./miniAI train
```

#### PNG Dataset (Realistic)
```bash
# Train digits (8×8, more realistic)
./miniAI train --dataset digits --data

# Train alphanumeric (16×16, more realistic)
./miniAI train --data

# Use custom PNG directory
./miniAI train --dataset digits --data /path/to/custom/digit/pngs
# so, if no path is provided to --data flag, it uses the default PNGs, at IO/images/.
```

**Example Output:**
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

### 2. Testing Models

#### Test on Dataset
```bash
# Test static model on static dataset
./miniAI test --dataset digits --static

# Test PNG model on PNG dataset
./miniAI test  --dataset digits --data

# Use custom dataset (no guarantee recognition will be good...)
./miniAI test --dataset digits --data /custom/path
```

#### Evaluate on Unseen Fonts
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

#### Test on Single Image
```bash
# Test with single image (PNG mode automatic!):
./miniAI test --dataset digits --image test.png

# The system automatically:
# 1. Uses PNG mode when --image is provided.
# 2. Reads the network's layers and characters from the model file.
# 3. Shows top-5 predictions with confidence.
```

**Example Output:**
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

### 3. Phrase Recognition

```bash
# Recognize alphanumeric phrase (default)
./miniAI recognize --image phrase.png

# Recognize digits only
./miniAI recognize --dataset digits --image numbers.png
```

**Example Output:**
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

### 4. Line Reader

Reads whole lines of text without cutting them into letters, so letters that touch, underlines and tight fonts are no
problem. It knows 133 characters: letters, digits, punctuation, common symbols and the accents of Portuguese.

```bash
make fonts          # about 400 free fonts
make lines          # draw 480,000 labelled lines (4 GB in IO/lines)
make train-lines    # about two hours on 16 cores; saves IO/models/line_reader.bin

./miniAI recognize --model IO/models/line_reader.bin --image screenshot.png   # one or more lines
./miniAI eval --model IO/models/line_reader.bin                               # phrases, validation fonts
```

The demo's model was trained in four rounds, each starting from the model before (`train --lines IO/lines --resume`).
The first three had only drawn lines: 6 passes, 4 with a third of the lines looking photographed (averaged with the
first, `tools/averageModels.py`), and 5 with code, formulas and icons as well. For the fourth, `tools/growModel.py` made
the network larger, from 691,686 to 1,064,326 weights, and a quarter of the lines came from real photographs: receipts
and words in street scenes, cut out by `tools/realLines.py`. That took 5 passes over 640,000 lines. All rounds together
took over eight hours on 16 cores.

The real photographs are from [CORD](https://github.com/clovaai/cord) (Park et al., 2019) and
[TextOCR](https://textvqa.org/textocr/) (Singh et al., 2021), both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To train with them, download them as `tools/realLines.py`
says, then:

```bash
python3 tools/realLines.py --cord IO/real/cord --textocr IO/real/textocr   # see its help for two more collections
python3 tools/generateLines.py --train 480000 --real IO/lines/real
```

`tools/shrinkModel.py` makes the file of a trained line reader four times smaller, about 1 MB, by storing its weights in
8 bits. On receipts, book pages and web pages it reads as well as before. The demo, the releases and the Docker image use
such a file; to train further, use the large one.

Character error rate with the language model and the list of known words, in fonts and sites never used for training:

| | Validation | Test |
|---|---|---|
| Clean phrases | 0.0% | 0.0% |
| Drawn web-style lines | 2.4% | 2.4% |
| Lines cut out of real web pages, English | 0.3% | 0.9% |
| Lines cut out of real web pages, Portuguese | 0.1% | 0.2% |

The validation sites guided the design, so the test column is the one to trust. Lines from real pages count
punctuation and accents too.

**Whole pages:** `recognize` also takes a full screenshot. It finds the text among panels, buttons and pictures, and
reads column by column. On windows of 24 test sites it finds 96% of the words, and 90% of what it prints is right.
Much of the rest is text inside pictures, which the pages' own text, used as the reference, does not have. Icons are
mostly told apart from text. Text on photographs is read if it is light or dark throughout.

**Compared with Tesseract** (tesseract.js 7.0.0, its best English and Portuguese models), on images not used to tune
miniAI. Tesseract read screens as they are and enlarged twice; the better result counts:

| | miniAI | Tesseract |
|---|---|---|
| 24 web pages: words found | **96.1%** | 85.2% |
| 24 web pages: printed words that are right | **89.8%** | 77.7% |
| 10 screens of code: wrong characters | **2.9%** | 4.8% |
| 112 photographed receipts: words found | **86.5%** | 56.6% |
| 112 photographed receipts: printed words that are right | **88.5%** | 22.1% |
| 30 pages of Portuguese books: words found | 93.9% | 93.7% |
| 30 pages of Portuguese books: printed words that are right | **92.0%** | 88.8% |

miniAI chose by itself between screen and photograph. The receipts are other images than those it was trained on, but of
the same collection (CORD, from Indonesia), so receipts from elsewhere may be read worse. The books are from ESTER-Pt
(CC BY 4.0), which was only used to tune and to measure. The sets are small, so close results may differ on others.

**In the browser:** the [demo page](https://nelsonramosua.github.io/miniAI/demo/) reads images and PDF pages without sending them anywhere,
and marks the text it finds. It also shows why cutting text into letters fails, and lets a feed-forward network and a CNN
name a letter you draw. `make web` compiles miniAI to WebAssembly (needs Emscripten) and `make web-pdf` downloads pdf.js,
which draws PDF pages; then serve `.github/workflows/website/demo` with any web server.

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

**Many images:** `--image` takes several images, folders and PDF documents. With `--output`, the text of each image or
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

**For other programs:** `--json` prints only JSON, with places in pixels:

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
    <img src=".github/workflows/docs/diagrams/lineReaderFlow.png" alt="Line reader: from image to text" width="620">
</p>

**How it works:** `lineNormalize()` turns a line into 24 rows of ink. Convolutions slide along it and give, for every
two columns, a score per character plus "nothing new here". `ctcLoss()` (`src/core/Ctc.c`) adds up every way those
columns can spell the right text, so training needs only the text, not where each letter is.

<p align="center">
    <b>Line Reader Network</b><br>
    <img src=".github/workflows/docs/diagrams/lineReaderNetwork.png" alt="Layers of the line reader" width="520">
</p>

#### Photographs of Paper (experimental)

`recognize` tries an image as a photograph of a page when reading it as a screen leaves doubts, and keeps the reading
that is surer of more text. `--photo` skips the choice:

```bash
./miniAI recognize --photo --model IO/models/line_reader.bin --image letter.png
```

It evens out the light, removes what surrounds the sheet, straightens it by its ruled lines, erases those lines, parts
lines of text that touch and levels each by its letters (`src/image/Page.c`). The sheet should be clearly brighter than the table. On 112
photographed receipts (CORD) not used for training or tuning it finds 87% of the words, and 89% of what it prints is
right. Small
letters out of focus are often misread, and it does not read handwriting.

With `--json`, places are on the photograph as it came. As lines slope and bend there, each part also has `edges`: nine
points `[x, top, x, bottom]` from left to right.

#### Why Convolutions?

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

### 5. Hyperparameter Benchmarking

The system includes automatic grid search for optimal hyperparameters (benchmarking):

```bash
# Benchmark static dataset
./miniAI benchmark --dataset digits --static --reps 3

# Benchmark PNG dataset
./miniAI benchmark --dataset digits --data --reps 5
```

**Example Output:**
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

### 6. Complete Workflow Examples

#### Static Workflow (Fast Development)
```bash
# 1. Train
./miniAI train --dataset digits --static

# 2. Test
./miniAI test --dataset digits --static

# 3. Benchmark
./miniAI benchmark --dataset digits --static --reps 3

# 4. Test again with best hyperparameters
./miniAI test --dataset digits --static
```

#### PNG Workflow (More Realistic Testing)
```bash
# 1. Train
./miniAI train --dataset digits --data

# 2. Test on dataset
./miniAI test --dataset digits --data

# 3. Test on images
./miniAI test --image test1.png
./miniAI test --image test2.png

# 4. Benchmark
./miniAI benchmark --dataset digits --data --reps 5

# 5. Test again (on dataset or on images)
```

#### Phrase Recognition Workflow
```bash
# 1. Train PNG alpha model (or digit, if you want)
./miniAI train --dataset alpha --data

# 2. Recognize phrases
./miniAI recognize --image phrase1.png
./miniAI recognize --image phrase2.png
```

### Docker
```bash
# Use without installing anything.
docker pull nelsonramosua/miniai:latest

# Train
docker run --rm -v $(pwd)/IO:/app/IO nelsonramosua/miniai train --dataset digits --static

# Help
docker run --rm nelsonramosua/miniai help
```

## Command Reference

### Global Options
```
--dataset <type>    Dataset type: digits, alpha (default: alpha)
--data [path]       PNG dataset (optional path, defaults to IO/images/)
--static            Built-in dataset
--model <path>      Model file (optional for single letters, inferred from the dataset)
--model-type <type> feedforward or cnn (default: cnn for alpha PNG, feedforward otherwise)
--image <path>...   Image file; recognize with a line reader takes several, folders and PDF documents
--output <folder>   recognize, line reader: write the text of each image into a file there
--pdf <file>        recognize, line reader: write a PDF of the images whose text can be searched and copied
--photo             recognize: treat the image as a photograph of a page (default: decided from the image)
--json              recognize, line reader: text, places and confidence as JSON
--split <fonts>     Fonts for test and eval: train, val, test, all (default: val)
--phrases <file>    eval: labelled lines to read
--lines <folder>    train: a line reader, on lines from tools/generateLines.py
--passes <n>        train --lines: times over the data (default: 10)
--optimizer <name>  adamw or sgd (default: adamw, or the benchmark's choice)
--grid <size>       Grid size: 8 or 16 (default: auto)
--reps <n>          Benchmark repetitions (default: 3)
--load              Load existing model instead of training
--resume            Load existing model and continue training
--seed <n>          Fixed random seed for reproducibility (default: random)
--verbose, -v       More detail
```

### Commands

#### train
Train a new model or continue training an existing one.

```bash
./miniAI train --dataset <digits|alpha> [--static|--data [path]] [--model-type <type>] [--resume]
./miniAI train --lines <folder> [--passes <n>] [--resume]
```

#### test
Test model on dataset or single image.

```bash
# Test on dataset
./miniAI test [--model <path>] --dataset <type> [--static|--data [path]]

# Test on image (PNG mode automatic)
./miniAI test [--model <path>] --image <path>
```

#### eval
Measure accuracy on unseen fonts, and the character error rate on phrases.

```bash
./miniAI eval --data [--split <fonts>] [--phrases <file>]
./miniAI eval --model IO/models/line_reader.bin
```

#### benchmark
Run hyperparameter grid search.

```bash
./miniAI benchmark --dataset <type> [--static|--data [path]] [--reps <n>]
```

#### recognize
Read the text in an image. The line reader reads much better than the models for single letters.

```bash
./miniAI recognize [--dataset <type>] --image <path>
./miniAI recognize --model IO/models/line_reader.bin --image <path> [--photo] [--json] [--pdf <file>]
```

#### help
Show help message.

```bash
./miniAI help
```

#### version
Show version string (also available as `--version` or `-V`).

```bash
./miniAI version
./miniAI --version
```

## Unit Tests

miniAI includes a standalone unit test binary that verifies the correctness of all core components in isolation.

```bash
make unit-tests
```

The suite has 417 checks:

| Part | What is tested |
|---|---|
| **Arena, Tensor, Grad, Shuffle** | Alignment, overflow, reset; products, softmax and initialization against known values; derivatives |
| **FeedForward, CNN** | Shapes, finite outputs, falling loss, saving and opening |
| **Layers, Gradient check, Optimizers** | Each layer's backpropagation against finite differences; AdamW and SGD steps; gradient clipping |
| **Model file, Training checkpoint** | Exact round trip; damaged, old and mismatched files are refused; the best weights are kept |
| **Dataset split** | No font is in two of training, validation and test |
| **CTC, Line layers** | Loss against adding up every path; gradients; reading |
| **Image loading, Image preprocessing, Contrast, Line layout** | Transparent images; threshold, polarity, normalization; upper and lower case |
| **Word context, Lookalikes, Language, Known words, Lone shapes, Text encoding** | l/I/1 and O/0; doubtful words and digits inside them; UTF-8 |
| **Text on screens, Line images, Lines and their places, Pages on their side** | Panels, buttons, columns, reading order, JSON; turned pages |
| **Photographed pages** | Uneven light, slopes, ruled lines, text cut out without losing thin strokes or commas |

`make unit-tests CFLAGS="-g -O1 -fopenmp -fsanitize=address,undefined"` also looks for memory errors.

## Technical Architecture

### System Architecture

<p align="center">
    <b>System Architecture</b><br>
    <img src=".github/workflows/docs/diagrams/sysArchitecture.png" alt="System Architecture">
</p>

### Tensor Structure

```c
typedef struct {
    int rows;        // Number of rows
    int cols;        // Number of columns
    float *data;     // Data in row-major! format
} Tensor;
```

### Layers

Every layer works on whole batches (`[batch x features]`, one sample per row) and implements two functions:

```c
typedef struct {
    const char *name;
    Tensor* (*forward)(Layer *self, Tensor *in, Arena *scratch, int training);
    Tensor* (*backward)(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad);
} LayerVTable;
```

A model is a list of layer specs. This is the whole FeedForward model:

```c
LayerSpec specs[] = {
    { LAYER_DENSE, { inputSize, hiddenSize } },
    { LAYER_RELU,  { hiddenSize } },
    { LAYER_DENSE, { hiddenSize, outputSize } },
};
return sequentialCreate(arena, MODEL_FEEDFORWARD, specs, 3);
```

| Layer | Arguments |
|---|---|
| `LAYER_DENSE` | inputs, outputs |
| `LAYER_CONV2D` | channels, height, width, filters, kernel |
| `LAYER_MAXPOOL` | channels, height, width |
| `LAYER_RELU` | size |
| `LAYER_DROPOUT` | size, dropped units per thousand |
| `LAYER_LINE_CONV` | channels, height, filters, kernel height, kernel width (any image width) |
| `LAYER_LINE_POOL` | channels, height, window height, window width (any image width) |
| `LAYER_RESIDUAL` | channels, kernel, dilation (any image width) |

To add a layer kind, write its constructor in `src/core/layers/`, add it to `LayerKind` and `layerInit()`, and
include it in `testGradientCheck()`, which compares backpropagation with finite differences.

### Model Interface

miniAI uses a polymorphic model interface with virtual table dispatch, allowing different model architectures (FeedForward, CNN, line reader) to share a common API:

```c
typedef struct BaseModel {
    const ModelVTable *vtable;   // Virtual function table
    ModelType type;              // MODEL_FEEDFORWARD, MODEL_CNN or MODEL_LINE
    int inputSize;               // Input dimension
    int outputSize;              // Output classes
    int preprocess;              // Image preparation it was trained with
    char charMap[256];           // Character of each class
} BaseModel;

typedef struct {
    Tensor* (*forward)(BaseModel *self, Tensor *input, Arena *scratch);
    int (*accumulateBatch)(BaseModel *self, float **samples, const int *labels, int batchSize,
                           float noiseLevel, Arena *scratch);
    void (*updateWeights)(BaseModel *self, float lr, int batchSize);
    int (*predict)(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence);
    float (*computeLoss)(BaseModel *self, Tensor *output, int label, Arena *scratch);
    int (*save)(BaseModel *self, const char *filename);
    int (*load)(BaseModel *self, const char *filename);
    // ... additional methods
} ModelVTable;
```

### Model Creation

```c
// Create a FeedForward model (input -> hidden -> output)
BaseModel *ff = createFeedForwardModel(arena, inputSize, hiddenSize, outputSize);

// Create a CNN model (for image inputs)
BaseModel *cnn = createCNNModel(arena, inputSize, outputSize);

// Create a line reader (24 rows, any width)
BaseModel *reader = createLineReader(arena);

// By type
BaseModel *m = createModel(arena, MODEL_FEEDFORWARD, inputSize, hiddenSize, outputSize);

// From a trained model file, which describes its own architecture
BaseModel *trained = modelOpen(arena, "IO/models/alpha_cnn_png.bin");
```

### Forward Propagation

For each layer `i`:
1. **Linear**: `z[i] = a[i-1] * W[i] + b[i]`, one sample per row
2. **Activation**: 
   - Hidden layers: `a[i] = ReLU(z[i])`
   - Output layer: Raw z[i] passed directly to the objective function (Softmax is applied during loss calculation).

```c
// Polymorphic forward pass via vtable
Tensor *output = modelForward(model, input, scratch);

// Runs the layers in order (sequentialForward() in Sequential.c)
```
#### Forward Propagation Dataflow

<p align="center">
    <b>Forward Pass</b><br>
    <img src=".github/workflows/docs/diagrams/forwardPass.png" alt="Forward Pass">
</p>

### Backpropagation

The implemented backpropagation algorithm includes:

1. **Loss Function**: Cross-Entropy with Softmax
   ```
   L = -log(p_correct)
   ```

2. **Output Gradient** (Softmax + Cross-Entropy):
   ```
   delta_output = p - target
   ```
   where `target` is one-hot encoded

3. **Clipping**: if the norm of the whole averaged gradient exceeds `GRAD_CLIP_NORM`, it is scaled down to it.

4. **Weight Update** (AdamW; biases skip the decay):
   ```
   m <- 0.9 * m + 0.1 * grad
   v <- 0.999 * v + 0.001 * grad^2
   W <- W * (1 - lr * decay) - lr * m' / (sqrt(v') + 1e-8)      (m', v': corrected for starting at 0)
   ```
   `--optimizer sgd` uses `m <- 0.9 * m + grad` and `W <- W * (1 - lr * decay) - lr * m` instead.

5. **Error Propagation** (ReLU derivative):
   ```
   delta_prev = (delta_current * W^T) .* ReLU'(z_prev)
   ```
   where `.*` is element-wise multiplication

#### Backward Propagation Dataflow
<p align="center">
    <b>Backward Pass</b><br>
    <img src=".github/workflows/docs/diagrams/backwardPass_Layer_i.png" alt="Backward Pass">
</p>

### Activation Functions

#### ReLU (Rectified Linear Unit)
```c
float relu(float x) {
    return x > 0 ? x : 0;
}

// Derivative
float relu_derivative(float x) {
    return x > 0 ? 1.0f : 0.0f;
}
```

#### Softmax
```c
void tensorSoftmax(Tensor *out, Tensor *in) {
    float max = in->data[0];
    for (int i = 1; i < in->rows; i++) {
        if (in->data[i] > max) max = in->data[i];
    }
    
    float sum = 0;
    for (int i = 0; i < in->rows; i++) {
        out->data[i] = expf(in->data[i] - max);  // Numerical stability
        sum += out->data[i];
    }
    
    for (int i = 0; i < in->rows; i++) {
        out->data[i] /= sum;
    }
}
```

## Hyperparameter Configuration

### Main Parameters (AIHeader.h)

```c
// Network Architecture
#define DEFAULT_HIDDEN  512      // Hidden layer neurons

// Training Parameters
#define DEFAULT_LR      0.003f   // Initial learning rate (AdamW)
#define WEIGHT_DECAY    0.01f    // Shrinks weights by learning rate * this per step
#define GRAD_CLIP_NORM  5.0f     // Upper bound for the gradient norm
#define STATIC_NOISE    0.20f    // Pixel flip probability, static datasets
#define PNG_NOISE       0.0f     // Pixel flip probability, PNG datasets

// Training Configuration
#define TOTAL_PASSES    1500     // Most epochs to run
#define DECAY_STEP      300      // Epochs between LR decays, static datasets
#define PNG_DECAY_STEP  12       // The same for PNG datasets
#define DECAY_RATE      0.5f     // LR decay factor
#define VAL_INTERVAL      5      // Epochs between validation checks
#define EARLY_STOP_PASSES 15     // Stop after this many epochs without improvement
#define BATCH_SIZE      32       // mini-batch size

// Testing
#define STRESS_TRIALS   1000     // Robustness tests
#define STRESS_NOISE    2        // Noisy pixels
```

### Dynamic Configuration

The system supports **runtime configuration** overrides (via benchmarking) through TrainingConfig, passed by config files:

```c
typedef struct {
    int   hiddenSize;       // Hidden layer size.
    float learningRate;     // Learning rate.
    int   benchmarkReps;    // Benchmark repetitions.
    int   optimizer;        // 0 = AdamW, 1 = SGD with momentum.
    int   verbose;          // 0 = normal output, 1 = loss every 100 passes.
    int   seed;             // 0 = random seed, >0 = fixed reproducible seed.
} TrainingConfig;
```

**Config File Format** (`IO/configs/best_config_*.txt`):
```
128
0.020000
sgd
```
Line 1: Hidden size  
Line 2: Learning rate  
Line 3: Optimizer the learning rate was chosen for (`adamw` or `sgd`)

The system automatically:
1. Saves best config after benchmarking
2. Loads it before training; `--optimizer` overrides line 3

Testing and recognition do not need it: model files contain their architecture.

## Implementation Details

### Arena Allocator

The system uses a custom arena allocator for efficient memory management (`src/core/Arena.c`). It is designed for maximum performance through linear allocations and complete resets between inference/training steps.

```c
typedef struct {
    size_t capacity;    // Total capacity.
    size_t used;        // Bytes used.
    uint8_t *buffer;    // Memory buffer.
} Arena;

// Creation
Arena *arena = arenaInit(8 * MB);

// Allocation (no individual free)
float *data = (float*)arenaAlloc(arena, sizeof(float) * size);

// Reset (resets allocation pointer to 0, "freeing" everything instantly)
arenaReset(arena);

// Destruction
arenaFree(arena);
```

**Advantages:**
- Extremely fast allocation (just pointer arithmetic).
- No metadata overhead per allocation.
- No fragmentation.
- Frees everything at once (ideal for batch operations).

### Model Serialization

Models can be saved and loaded in binary format using the polymorphic interface:

```c
// Save model (any type)
modelSaveBase(model, "IO/models/digit_brain.bin");

// Open a model: the file describes its layers and characters
BaseModel *model = modelOpen(arena, "IO/models/digit_brain.bin");
```

**Binary File Format:**
```
[ModelHeader]            - Magic, format version, model type, preprocessing version, layer count, character map
[LayerSpec[]]            - Kind and arguments of each layer
[float32[]]              - Weights, then biases, of each layer in order
```

Files from other versions, cut short, or trained on differently prepared images are rejected with a message.

### Image Processing

#### Preprocessing Pipeline

1. **Loading**: PNG → RawImage (via stb_image, see Acknowledgments).
2. **Conversion**: RGB → Grayscale (luminance).
3. **Polarity**: Light-on-dark images are inverted.
4. **Crop**: Otsu threshold finds the ink. For phrases, the segmenter gives the box of each character.
5. **Normalization** (`glyphNormalize`): Centre of mass in the middle, longer side filling 2/3 of the grid, area
   averaging, ink = 1 and background = 0.

```c
typedef struct {
    int targetSize;      // Grid size (8 for 8x8).
    float threshold;     // Binarization threshold.
    int invertColors;    // -1 = auto-detect, 1 = dark-on-light source, 0 = light-on-dark.
} PreprocessConfig;

PreprocessConfig cfg = {
    .targetSize = 8,
    .threshold = 0.5f,
    .invertColors = -1
};

float *processed = imagePreprocess(rawImage, cfg);
```

#### Phrase Segmentation

Automatic character segmentation algorithm:

```c
typedef struct {
    float **chars;      // Character array.
    GlyphBox *boxes;    // Where each character was in the image.
    unsigned char *types; // Character, space or new line.
    int count;          // Number of characters.
    int capacity;       // Allocated capacity.
    int charSize;       // Size of each character.
} CharSequence;

SegmenterConfig cfg = defaultSegmenterConfig(16);
CharSequence *seq = segmentPhrase(image, cfg);
```

**Segmentation Algorithm:**
1. Convert to grayscale and binarize (Otsu threshold).
2. BFS flood-fill to find connected components.
3. Assign components to text lines based on vertical overlap.
4. Merge diacritics (dots, accents) with their base characters.
5. Split overly wide components using ink-valley detection.
6. Sort components left-to-right within each line.
7. Detect word spaces from inter-character gaps.
8. Extract and normalize each character to a uniform grid, and keep its box.

**Text on screens:** light and dark are told apart by the image's own levels, so white on cyan works; underlines are
erased; letters lower than 24 px are enlarged first. `wordContextRescore()` settles lookalikes (`l`/`I`/`1`, `O`/`0`)
with the rest of the word.

**Upper and lower case:** normalization gives every glyph the same size, so the network cannot tell `w` from `W`.
After prediction, `lineLayoutRescore()` finds the baseline and letter heights that explain the whole line best, and
reweights the probabilities by how well each character fits. A line where all letters are equally tall, such as `sox`,
stays ambiguous and follows the network.

#### Phrase Recognition Dataflow

<p align="center">
    <b>Phrase Recognition Flow</b><br>
    <img src=".github/workflows/docs/diagrams/phraseRecognitionFlow.png" alt="Phrase Recognition Flow">
</p>

### Multi-threading (OpenMP)

To ensure this pure-C implementation runs fast on the CPU, heavily nested loops (like matrix dot products and derivative mapping) are parallelized with OpenMP pragmas.

```c
#pragma omp parallel for schedule(static)
for (int i = 0; i < a->rows; i++) {
    // Math operations distributed across CPU cores...
}
```

## Debugging and Troubleshooting

### Common Issues

#### 1. Model and Dataset Do Not Match

```
Error: IO/models/digit_brain.bin reads 25 inputs and 10 characters; this command needs 64 inputs and 10 characters.
Check --dataset, --grid and --static.
```

**Cause**: a model trained on built-in letters is used with PNG images, or a digits model with `--dataset alpha`.

**Solution**: use the options the model was trained with. `was trained on differently prepared images` and
`of another miniAI version` mean that the model file is too old: train it again.

#### 2. Model Load Fails

```
Error: Could not open IO/models/alpha_brain_png.bin
```

**Causes:**
- Model file doesn't exist.
- Wrong path (missing `IO/` prefix or something of the kind).

**Solutions:**
```bash
# Check model exists
ls -la IO/models/

# Train model if missing
./miniAI train --dataset alpha --data

# Use correct path, if passing it
./miniAI test --model IO/models/alpha_brain_png.bin --image test.png
```

#### 3. Low Accuracy

**Cause**: Suboptimal hyperparameters.

**Solution**: Run benchmark to find optimal configuration.
```bash
./miniAI benchmark --dataset digits --data --reps 5
# Uses found config automatically in subsequent training/testing
```

#### 4. Out of Memory in an Arena

**Cause**: the network or the image needs more than an arena holds.

**Solution**: increase `MODEL_ARENA` (weights) or `READ_ARENA` (reading lines) in `AIHeader.h`.

#### 5. NaN in Loss

**Cause**: Exploding gradients.

**Solution**: 
- Reduce learning rate, or,
- Lower `GRAD_CLIP_NORM` in `AIHeader.h`.

### Advanced Debugging

To look inside a network, print what each layer gives, for example in `sequentialForward()`
(`src/core/models/Sequential.c`):

```c
// after the call to forward(), which leaves the layer's output in `in`
float low = in->data[0], high = low;
for (int k = 0; k < in->rows * in->cols; k++) {
    low = fminf(low, in->data[k]);
    high = fmaxf(high, in->data[k]);
}
fprintf(stderr, "%s: %.4f to %.4f\n", m->layers[i].vtable->name, low, high);
```

## Educational Concepts

### Feed-Forward Neural Networks

A feed-forward network consists of:
- **Input layer**: Receives features (image pixels).
- **Hidden layers**: Intermediate processing.
- **Output layer**: Produces class probabilities.

### Gradient Descent

Training goes downhill on the loss, a small step at a time:
- **Shuffle**: Random order of examples in each epoch.
- **Mini-batch**: One step per 32 letters, or per 64 lines.
- **AdamW** (default): each weight gets its own step size from the recent gradients; `--optimizer sgd` uses momentum.
- **Learning rate decay**: smaller steps towards the end, for fine convergence.

### Regularization

Techniques to prevent overfitting:

1. **Weight Decay**
   ```
   W <- W * (1 - lr * decay)
   ```
   Pulls large weights towards zero, favoring simpler models. It is separate from the gradient (the W in AdamW).

2. **Gradient Clipping**
   ```
   if ||grad|| > limit:  grad <- grad * limit / ||grad||
   ```
   Prevents gradient explosion and keeps the gradient's direction

3. **Early Stopping**: training ends when fonts it never saw are no longer read better.

4. **Varied Data**
   - Built-in letters: random pixels flipped (salt & pepper noise)
   - PNG letters and lines: hundreds of fonts; lines also vary in size, colour and background

### Xavier/He Initialization

Smart initialization based on layer size:

### Inference Dataflow

<p align="center">
    <b>Inference Dataflow</b><br>
    <img src=".github/workflows/docs/diagrams/inferenceDataFlow.png" alt="Inference Data Flow">
</p>

```c
void tensorFillXavier(Tensor *t, int inSize) {
    float scale = sqrtf(2.0f / (float)inSize);
    for (int i = 0; i < t->rows * t->cols; i++)
        t->data[i] = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * scale;
}
```

Maintains constant activation variance across layers, facilitating training.

## Possible Extensions

### Future Features

**Please, contribute**.

1. **Reading**
   - Handwriting.
   - Very small text, in icons and maps.
   - More languages.

2. **Networks**
   - Batch or layer normalization.
   - Weights in 8 bits, for smaller model files.
   - HOG features: `src/image/HOG.c` exists, but `--features hog` has no effect yet.

3. **Visualization** \
For those of you who are Python masters, which I'm definitely not.
   - Loss curve plotting.
   - Filter visualization.
   - Feature t-SNE.

4. **Dataset Loading**
   - MNIST and EMNIST loaders.
   - CSV/NPY format.

### How to Contribute


To add new features:

1. Maintain zero-dependency philosophy.
2. Use arena allocator for allocations.
3. Document functions with comments.
4. Add tests to the file in `src/tests` that covers the area; for a new command, also add its usage to the help.
5. Update this README, the pages in `.github/workflows/docs/` and, if the flow changes, the diagrams (`make diagrams`).

See Contributing section below for detailed guidelines.

## References and Resources

### Fundamental Concepts
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen.
- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow, Bengio, Courville.
- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/).

### Implementation Techniques
- [Backpropagation Algorithm](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf) - Yann LeCun.
- [Xavier Initialization](http://proceedings.mlr.press/v9/glorot10a.html) - Glorot & Bengio.
- [Adam Optimizer](https://arxiv.org/abs/1412.6980) - Kingma & Ba; [AdamW](https://arxiv.org/abs/1711.05101) - Loshchilov & Hutter.

- [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) - Graves et al., which trains the line reader.

### Regularization
- [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) - Srivastava et al (shoutout to Toronto Uni colleagues!).
- [Batch Normalization](https://arxiv.org/abs/1502.03167) - Ioffe & Szegedy.

## Technical Notes

### Known Limitations

1. **GPU**: No GPU acceleration support (CPU only); training the line reader takes hours on 16 cores.
2. **Text**: No handwriting. Letters out of focus, very small text and unusual lettering are often misread.
3. **Languages**: The line reader knows the letters of English and Portuguese only.
4. **Precision**: Uses float32.

### Design Decisions

1. **Zero Dependencies**: Only C stdlib and libm for maximum portability.
2. **Arena Allocator**: Trade-off between flexibility and performance.
3. **Row-Major**: Matrices in row-major for cache locality.
4. **Hardcoded Activations**: ReLU/Softmax hardcoded for simplicity.
5. **Unified CLI**: Single executable with multiple commands for ease of use.

## Contributing

Contributions are welcome! This project has automated CI/CD.

### Automated Checks 
- Build on Linux and macOS
- Run tests
- Check code quality

### Templates
- [Bug Reports](https://github.com/nelsonramosua/miniAI/issues/new?template=bug_report.md)
- [Feature Requests](https://github.com/nelsonramosua/miniAI/issues/new?template=feature_request.md)
- [Pull Requests](https://github.com/nelsonramosua/miniAI/pulls)

For detailed guidelines, see [CONTRIBUTING.md](.github/CONTRIBUTING.md).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Nelson Ramos**
- GitHub: [@nelsonramosua](https://github.com/nelsonramosua).
- LinkedIn: [Nelson Ramos](https://www.linkedin.com/in/nelsonrocharamos/).

## Acknowledgments

- [stb_image](https://github.com/nothings/stb) by Sean Barrett - PNG loading.
- Deep learning community for educational resources.
- All (eventual) contributors and testers.

---

*For questions, suggestions or bugs, please open an [issue](https://github.com/nelsonramosua/miniAI/issues).*