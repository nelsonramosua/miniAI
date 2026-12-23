# miniAI

[![Language](https://img.shields.io/badge/language-C-blue.svg)](https://devdocs.io/c/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![CI/CD Pipeline](https://github.com/nelsonramosua/miniAI/workflows/CI%2FCD%20Pipeline/badge.svg)
[![Docker Hub](https://img.shields.io/docker/pulls/nelsonramosua/miniai.svg)](https://hub.docker.com/r/nelsonramosua/miniai)

**miniAI** is an educational implementation of neural networks built entirely from scratch in pure C, with no external machine learning library dependencies. The project demonstrates the fundamentals of deep learning through multiple model architectures (FeedForward and CNN), including forward propagation, backpropagation, L2 regularization, gradient clipping, and hyperparameter optimization.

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
- **Composable Layers**: Dense, Conv2D, MaxPool, ReLU and Dropout share one interface; a model is a list of layers.
- **Polymorphic Model Interface**: Virtual table dispatch supporting multiple model types (FeedForward, CNN).
- **Feed-Forward Network**: Flexible architecture with configurable hidden layers.
- **Convolutional Neural Network (CNN)**: Conv layers, max pooling, and fully connected layers for image recognition.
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
- Reads whole lines of web text at once, in fonts it has never seen (see [Line Reader](#4-line-reader)).

### Unified Command-Line Interface
- **Single executable** (`miniAI`) with multiple commands.
- **train** - Train models with automatic hyperparameter optimization.
- **test** - Test models on datasets or individual images.
- **eval** - Measure accuracy on unseen fonts and character error rate on phrases.
- **benchmark** - Run hyperparameter grid search.
- **recognize** - Recognize phrases in images.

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
├── headers/                   # Organized headers by category
│   ├── cli/                   # Command-line interface
│   │   ├── ArgParse.h         # Argument parsing
│   │   └── Commands.h         # Command execution
│   ├── core/                  # Core neural network
│   │   ├── Arena.h            # Memory management (arena allocator)
│   │   ├── Tensor.h           # Matrix operations and activations
│   │   ├── ModelInterface.h   # Polymorphic model interface (vtable)
│   │   ├── Grad.h             # Gradients and derivatives
│   │   └── models/            # Model implementations
│   │       └── Sequential.h   # Model made of a list of layers
│   ├── dataset/               # Dataset management
│   │   ├── Dataset.h          # Unified dataset abstraction
│   │   └── TestUtils.h        # Testing utilities
│   ├── image/                 # Image processing
│   │   ├── ImageLoader.h      # PNG image loading
│   │   ├── ImagePreprocess.h  # Image preprocessing
│   │   └── Segmenter.h        # Character segmentation
│   ├── tests/                 # Unit test declarations
│   │   └── Tests.h            # Test suite interface
│   └── utils/                 # Utilities
│       ├── Random.h           # Random seed utilities
│       └── Utils.h            # Helper functions
│
├── src/                       # Implementations (mirrors headers/)
│   ├── cli/                   # CLI implementation
│   │   ├── ArgParse.c         # Argument parsing
│   │   ├── Commands.c         # Command dispatcher
│   │   └── commands/          # Command implementations
│   │       ├── Train.c        # Training command
│   │       ├── Test.c         # Testing command
│   │       ├── Benchmark.c    # Benchmarking command
│   │       └── Recognize.c    # Phrase recognition command
│   ├── core/                  # Core implementations
│   │   ├── Arena.c            # Arena allocator
│   │   ├── Tensor.c           # Tensor operations
│   │   ├── ModelInterface.c   # Model factory and dispatch
│   │   ├── Grad.c             # Gradient calculation
│   │   ├── Ctc.c              # Loss and reading for lines without letter positions
│   │   └── models/            # Model implementations
│   │       ├── FeedForward.c  # Feed-forward model (forward, backprop, save/load)
│   │       ├── CNN.c          # Layer list of the convolutional network
│   │       ├── LineReader.c   # Reads whole lines of text
│   │       └── Sequential.c   # Training, prediction and model files for any layer list
│   ├── dataset/               # Dataset implementations
│   │   ├── Dataset.c          # Dataset abstraction, split by font
│   │   ├── LineDataset.c      # Lines of text and the line reader's training loop
│   │   ├── Metrics.c          # Accuracy, confusions, edit distance
│   │   └── TestUtils.c        # Testing utilities
│   ├── image/                 # Image processing implementations
│   │   ├── Glyph.c            # Glyph normalization shared by training and recognition
│   │   ├── WordContext.c      # Lookalikes (l/I/1, O/0) from the rest of the word
│   │   ├── LineLayout.c       # Upper/lower case from letter heights
│   │   ├── LineImage.c        # Normalize lines of text; columns and reading order
│   │   ├── ScreenText.c       # Find text among panels, buttons and pictures
│   │   ├── ImageLoader.c      # PNG loader
│   │   ├── ImagePreprocess.c  # Preprocessing
│   │   └── Segmenter.c        # Character segmentation
│   ├── tests/                 # Unit test implementations
│   │   ├── Tests.c            # Full test suite (Arena, Tensor, Grad, Shuffle, Model, CNN, ImagePreprocess)
│   │   └── UnitTestsConfig.c  # g_trainConfig definition for test binary
│   └── utils/                 # Utility implementations
│       ├── Random.c           # Random seed
│       └── Utils.c            # Shuffle, printDigit
│
├── IO/                        # Input/Output and data
│   ├── MemoryDatasets.c       # Static in-memory datasets
│   ├── MemoryDatasets.h       # Dataset declarations
│   ├── images/                # PNG datasets
│   │   ├── digitsPNG/         # Digit images, not in git: make dataset
│   │   ├── alphanumericPNG/   # Alphanumeric images, not in git: make dataset
│   │   └── testPhrases/       # Test phrase images
│   ├── models/                # Trained models (.bin)
│   │   ├── digit_brain.bin         # Static digits (5×5)
│   │   ├── digit_brain_png.bin     # PNG digits (8×8)
│   │   ├── alpha_brain.bin         # Static alpha (8×8)
│   │   └── alpha_brain_png.bin     # PNG alpha (16×16)
│   ├── configs/               # Hyperparameter configs
│   │   ├── best_config_digits_static.txt
│   │   ├── best_config_digits_png.txt
│   │   ├── best_config_alpha_static.txt
│   │   └── best_config_alpha_png.txt
│   └── external/              # External libraries
│       └── stb_image.h        # Header-only PNG loader
│
├── tools/                     # Development tools
│   ├── generateChars.py       # Generate character PNGs (single font)
│   ├── captureScreens.py      # Cut labelled text lines out of real web pages
│   ├── screenPages.tsv        # Which pages
│   ├── downloadFonts.py       # Download the training fonts (make fonts)
│   ├── googleFonts.tsv        # Which fonts, with split and checksum
│   ├── generateCharsMultiFont.py # Generate the PNG datasets (make dataset)
│   ├── makeWords.py           # Make the list of known words (make words)
│   ├── generateLines.py       # Draw labelled lines for the line reader (make lines)
│   └── generatePhrases.py     # Generate phrase PNGs
│
├── AIHeader.h                 # Main unified header
├── miniAI.c                   # Main entry point
├── Makefile                   # Build system
└── README.md                  # This file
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
- POSIX system (Linux, macOS, WSL).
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
# Error: Layer 0 dimension mismatch! File: 1024x25, Expected: 1024x64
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
# 2. Loads correct config (hidden size, learning rate).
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
./miniAI recognize --model IO/models/digit_brain_png.bin [or: --dataset digits] --image numbers.png
# passing either model or dataset will infer that digits are being worked on.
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

Character error rate after 6 passes (`--passes 6`, 110 minutes on 16 cores), in fonts and sites never used for training:

| | Validation | Test |
|---|---|---|
| Clean phrases | 0.4% | 0.0% |
| Drawn web-style lines | 3.2% | 6.0% |
| Lines cut out of real web pages, English | 0.6% | 1.3% |
| Lines cut out of real web pages, Portuguese | 0.3% | 0.3% |

The validation sites guided the design, so the test column is the one to trust. Lines from real pages count
punctuation and accents too.

**Whole pages:** `recognize` also takes a full screenshot. It finds the text among panels, buttons and pictures, and
reads column by column. On windows of 24 test sites it finds 94% of the words, and 87% of what it prints is right. The
rest is mostly small text in icons and bits of photographs. Text on photographs is read if it is light or dark
throughout.

**In the browser:** the [demo page](https://nelsonramosua.github.io/miniAI/demo/) reads images without sending them anywhere,
and marks the text it finds. It also shows why cutting text into letters fails, and lets a feed-forward network and a CNN
name a letter you draw. `make web` compiles miniAI to WebAssembly (needs Emscripten); then serve
`.github/workflows/website/demo` with any web server.

**Known words (optional):** `make words` makes a list of English and Portuguese words, `IO/models/words.txt`. If it is
beside the line reader, a doubtful word that is not on it becomes a listed one at most two letters away, provided it fits
the image nearly as well: `condicaonadas` is read as `condicionadas`. Clear words stay as they are, listed or not. For
another language, add its words to that file, one per line; the network itself knows only the letters of English and
Portuguese. The Portuguese words come from a dictionary with its own licence, which also covers the copy in the demo:
see `.github/workflows/website/demo/words/LICENSES.txt`.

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

**How it works:** `lineNormalize()` turns a line into 24 rows of ink. Convolutions slide along it and give, for every
two columns, a score per character plus "nothing new here". `ctcLoss()` (`src/core/Ctc.c`) adds up every way those
columns can spell the right text, so training needs only the text, not where each letter is.

#### Photographs of Paper (experimental)

`recognize` tries an image as a photograph of a page when reading it as a screen leaves doubts, and keeps the reading
that is surer of more text. `--photo` skips the choice:

```bash
./miniAI recognize --photo --model IO/models/line_reader.bin --image letter.png
```

It evens out the light, removes what surrounds the sheet, straightens it by its ruled lines, erases those lines and
levels each line of text by its letters (`src/image/Page.c`). The sheet should be clearly brighter than the table. On 12
photographed receipts (CORD) not used for tuning it finds 64% of the words, and 64% of what it prints is right. Small
letters out of focus are often misread, and it does not read handwriting.

With `--json`, places are on the photograph as it came. As lines slope and bend there, each part also has `edges`: nine
points `[x, top, x, bottom]` from left to right.

#### Why Convolutions?

CTC works with any network that gives scores along the line. To see what the convolutions add, a feed-forward network
was trained the same way: its fully connected layers look at a window of 31 columns that slides along the line. Both had
the same 480,000 lines, one pass (the model above had six) and nearly as many weights. One run each, on the test sites:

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

# Treinar
docker run --rm -v $(pwd)/IO:/app/IO nelsonramosua/miniai train --dataset digits --static

# Ajuda
docker run --rm nelsonramosua/miniai help
```

## Command Reference

### Global Options
```
--dataset <type>    Dataset type: digits, alpha (default: alpha)
--data [path]       Use PNG dataset (optional path, defaults to IO/images/)
--static            Use static in-memory dataset
--model <path>      Path to model file (optional, can be inferred)
--image <path>      Path to image file
--grid <size>       Grid size: 5, 8, or 16 (default: auto)
--reps <n>          Benchmark repetitions (default: 3)
--load              Load existing model instead of training
--resume            Load existing model and continue training
--seed <n>          Fixed random seed for reproducibility (default: random)
--verbose, -v       Verbose output (loss every 100 passes, hyperparameter summary)
```

### Commands

#### train
Train a new model or continue training existing one.

```bash
./miniAI train --dataset <digits|alpha> [--static|--data [path]] [--load]
```

#### test
Test model on dataset or single image.

```bash
# Test on dataset
./miniAI test [--model <path>] --dataset <type> [--static|--data [path]]

# Test on image (PNG mode automatic)
./miniAI test [--model <path>] --image <path>
```

#### benchmark
Run hyperparameter grid search.

```bash
./miniAI benchmark --dataset <type> [--static|--data [path]] [--reps <n>]
```

#### recognize
Recognize phrase in image.

```bash
./miniAI recognize [--dataset <type>] --image <path>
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

The suite currently covers **9 modules** with over 160 individual assertions:

| Suite | What is tested |
|---|---|
| **Arena** | Init, 8-byte alignment, zero-init, overflow protection, reset, two independent arenas |
| **Tensor** | `tensorDot` (known values, identity matrix), `tensorAdd` (commutativity), `tensorSigmoid` (symmetry, monotonicity), `tensorSoftmax` (sum=1, ordering, uniform input, numeric stability), `tensorReLU`, `tensorFillXavier` (range, mean, variance) |
| **Grad** | `sigmoidDerivative` (value at 0, saturation, symmetry, non-negativity, peak), `tensorSigmoidPrime` (element-wise match), `tensorReLUDerivative` (threshold at 0, upstream scaling) |
| **Shuffle** | Element integrity, no duplicates, length-0/1 edge cases, statistical non-identity |
| **FeedForward Model** | Structure validation, vtable presence, model type checking, save/load bit-identical round-trip, architecture mismatch detection, missing file detection |
| **FeedForward Interface** | Forward pass shape and finiteness, `modelPredict` valid index and confidence range, `modelComputeLoss` positive and finite, backprop direction (loss decreases), convergence to correct label, correct-label loss < wrong-label loss, numeric stability across 10 random trials |
| **CNN Model** | Structure validation, vtable presence, model type checking, save/load round-trip with weight verification, missing file detection |
| **CNN Interface** | Forward pass shape and finiteness for 8×8 inputs, predict returns valid class with confidence, loss is positive and finite, backprop reduces loss, numeric stability across 10 random trials |
| **ImagePreprocess** | `rgbToGray` ITU-R 601 coefficients (red≈76, green≈149, blue≈29), channel ordering, monotonicity; `calculateOtsuThreshold` bimodal, uniform, two-cluster, binary inputs |

The test binary compiles only core, image, and utility objects — it never links dataset, CLI, or `miniAI.o`. This guarantees no accidental contamination between the test binary and the main executable.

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

miniAI uses a polymorphic model interface with virtual table dispatch, allowing different model architectures (FeedForward, CNN) to share a common API:

```c
typedef struct BaseModel {
    const ModelVTable *vtable;   // Virtual function table
    ModelType type;              // MODEL_FEEDFORWARD or MODEL_CNN
    int inputSize;               // Input dimension
    int outputSize;              // Output classes
    int preprocess;              // Image preparation it was trained with
    char charMap[128];           // Character of each class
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

// By type
BaseModel *m = createModel(arena, MODEL_FEEDFORWARD, inputSize, hiddenSize, outputSize);

// From a trained model file, which describes its own architecture
BaseModel *trained = modelOpen(arena, "IO/models/alpha_cnn_png.bin");
```

### Forward Propagation

For each layer `i`:
1. **Linear**: `z[i] = W[i] * a[i-1] + b[i]`
2. **Activation**: 
   - Hidden layers: `a[i] = ReLU(z[i])`
   - Output layer: Raw z[i] passed directly to the objective function (Softmax is applied during loss calculation).

```c
// Polymorphic forward pass via vtable
Tensor *output = modelForward(model, input, scratch);

// Runs the layers in order (runLayers() in Sequential.c)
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
   delta_prev = (W^T * delta_current) .* ReLU'(z_prev)
   ```
   where `.*` is element-wise multiplication

#### Backward Propagation Dataflow, on Layer i
<p align="center">
    <b>Backward Pass on Layer i</b><br>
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
// Save model (works for FeedForward and CNN)
modelSaveBase(model, "IO/models/digit_brain.bin");

// Load model (model must be pre-created with matching architecture)
BaseModel *model = createFeedForwardModel(arena, inputSize, hiddenSize, outputSize);
modelLoadBase(model, "IO/models/digit_brain.bin");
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

#### 1. Dimension Mismatch Error

```
Error: Layer 0 dimension mismatch! File: 128x64, Expected: 512x64
```

**Causes:**
- Using static model with PNG dataset (or vice-versa).
- Model trained with different hidden size than current config.

**Solutions:**
```bash
# Make sure model type matches dataset type
# Static model -> Static dataset
./miniAI test --model IO/models/digit_brain.bin --dataset digits --static

# PNG model -> PNG dataset
./miniAI test --model IO/models/digit_brain_png.bin --dataset digits --data

# Or retrain with current config
./miniAI train --dataset digits --data
```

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

#### 4. Segmentation Fault

**Cause**: Arena too small for large models.

**Solution**: Increase arena capacity in source code.
```c
// In command file (e.g., Train.c)
Arena *perm = arenaInit(32 * MB);  // Increase from 16 MB
```

#### 5. NaN in Loss

**Cause**: Exploding gradients.

**Solution**: 
- Reduce learning rate, or,
- Lower `GRAD_CLIP_NORM` in `AIHeader.h`.

### Advanced Debugging

To do a more advanced debugging, add debug prints in forward pass, with, for example:

```c
void debugForward(Model *m, Tensor *input) {
    for (int i = 0; i < m->count; i++) {
        printf("Layer %d:\n", i);
        printf("  Z min/max: %.4f / %.4f\n", 
               minValue(m->layers[i].z), 
               maxValue(m->layers[i].z));
        printf("  A min/max: %.4f / %.4f\n", 
               minValue(m->layers[i].a), 
               maxValue(m->layers[i].a));
    }
}
```

## Educational Concepts

### Feed-Forward Neural Networks

A feed-forward network consists of:
- **Input layer**: Receives features (image pixels).
- **Hidden layers**: Intermediate processing.
- **Output layer**: Produces class probabilities.

### Gradient Descent

Training uses Stochastic Gradient Descent (SGD) with:
- **Shuffle**: Random order of examples in each epoch.
- **Mini-batch**: One example at a time (kind-of online learning).
- **Learning rate decay**: Gradual LR reduction for fine convergence.

### Regularization

Techniques to prevent overfitting:

1. **L2 Regularization (Weight Decay)**
   ```
   Loss_total = Loss_CE + lambda * ||W||²
   ```
   Penalizes large weights, favoring simpler models

2. **Gradient Clipping**
   ```
   if |grad(W)| > threshold:
       grad(W) ← threshold * sign(grad(W))
   ```
   Prevents gradient explosion

3. **Data Augmentation**
   - Random pixel flipping (salt & pepper noise)
   - Increases model robustness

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

1. **Advanced Architectures**
   - Dropout layers.
   - Batch Normalization.

2. **Optimizers**
   - Adam optimizer.
   - RMSprop.
   - Momentum.

3. **Data Augmentation**
   - Rotation.
   - Scaling.
   - Translation.
   - Elastic deformation.

4. **Visualization** \
For those of you who are Python masters, which I'm definitely not.
   - Loss curve plotting.
   - Filter visualization.
   - Feature t-SNE.

5. **Dataset Loading**
   - MNIST loader.
   - CIFAR-10 loader.
   - CSV/NPY format.

### How to Contribute


To add new features:

1. Maintain zero-dependency philosophy.
2. Use arena allocator for allocations.
3. Document functions with comments.
4. Add tests in appropriate command (or create a new one, if that is the case (also add usage in help, in that case)).
5. Update this README.

See Contributing section below for detailed guidelines.

## References and Resources

### Fundamental Concepts
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen.
- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow, Bengio, Courville.
- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/) (I did not use a CNN, but there were some pretty good ideas here, which I used!).

### Implementation Techniques
- [Backpropagation Algorithm](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf) - Yann LeCun.
- [Xavier Initialization](http://proceedings.mlr.press/v9/glorot10a.html) - Glorot & Bengio.
- [Adam Optimizer](https://arxiv.org/abs/1412.6980) - Kingma & Ba (future implementation!).

### Regularization
- [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) - Srivastava et al (shoutout to Toronto Uni colleagues!).
- [Batch Normalization](https://arxiv.org/abs/1502.03167) - Ioffe & Szegedy.

## Technical Notes

### Known Limitations

1. **Scalability**: Current system designed for small datasets.
2. **GPU**: No GPU acceleration support (CPU only).
3. **Datasets**: Requires pre-segmented or preprocessed images. If we feed the AI non-segmented or non-preprocessed images, it will have a very hard time recognizing them.
4. **Precision**: Uses float32 (may be limiting for deeper models).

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

For detailed guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).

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