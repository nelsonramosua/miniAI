---
layout: default
title: Architecture
permalink: /architecture.html
---

# Architecture

For visual diagrams of every layer, see **[Diagrams](diagrams.html)** — system architecture, data flows, backpropagation, memory model, and module dependencies.

## System Overview

miniAI has four parts, from top to bottom:

```
Command line  -> Reads options and runs a command. The browser demo enters here too (src/web).
Datasets      -> Letters and lines of text, training, measurements.
Networks      -> Layers, models, optimizers, and the line reader.
Images        -> Finds, cuts and normalizes text in screenshots and photographs.
```

---

## Directory Structure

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
│   │   ├── SearchablePdf.c    # PDF documents with the text that was read
│   │   ├── layers/            # Dense.c, Conv2D.c, MaxPool.c, Activations.c, Hog.c, LineLayers.c; Layer.c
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
│   │   ├── Page.c             # Photographs of paper; PageLight.c, PageRules.c and PageText.c do the parts
│   │   └── HOG.c              # Gradient histograms, for --features hog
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
│   └── external/              # stb_image.h, stb_image_write.h: image decoder and encoder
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
│   ├── realLines.py           # Labelled lines cut out of real photographs
│   ├── averageModels.py       # Average of two models
│   ├── growModel.py           # Makes a trained line reader larger, to train it further
│   ├── shrinkModel.py         # Stores its weights in 8 bits
│   └── drawDiagrams.py        # The diagrams (make diagrams)
│
├── .github/workflows/         # CI, releases, documentation (docs/) and website with the demo (website/)
├── AIHeader.h                 # Constants
├── miniAI.c                   # Entry point
└── Makefile
```

---

## Core Components

### Arena Allocator (`src/core/Arena.c`)

Custom memory allocator. Instead of `malloc`/`free` per object, all allocations come from a pre-allocated slab. Reset is O(1) — just resets a pointer.

Two arenas are used at runtime:
- **`perm`** — persistent (model weights, layer structures)
- **`scratch`** — temporary (activations per forward pass, reset between iterations)

```c
Arena *perm    = arenaInit(MODEL_ARENA);   // 64 MB
Arena *scratch = arenaInit(16 * MB);       // READ_ARENA, 384 MB, to read lines

// ... training loop ...
arenaReset(scratch);  // free all temporaries instantly
```

### Tensor (`src/core/Tensor.c`)

2D matrix in row-major layout. Holds a `float*` data pointer into an arena — no ownership, no free.

```c
typedef struct {
    int rows, cols;
    float *data;   // row-major: data[i*cols + j]
} Tensor;
```

Key operations: `tensorDot` (matrix multiply), `tensorAdd`, `tensorReLU`, `tensorSoftmax`, `tensorFillXavier`.

Inner loops are parallelized with `#pragma omp parallel for`.

### Model Interface (`src/core/ModelInterface.c`)

Polymorphic model interface with virtual table dispatch. Supports multiple model types (FeedForward, CNN, line reader) through a common API.

```c
typedef struct BaseModel {
    const ModelVTable *vtable;   // Virtual function table
    ModelType type;              // MODEL_FEEDFORWARD, MODEL_CNN or MODEL_LINE
    int inputSize, outputSize;
    int preprocess;              // How its training images were prepared
    char charMap[256];           // Character of each class
} BaseModel;
```

### Layers (`src/core/layers/`)

Dense, Conv2D, MaxPool, ReLU and Dropout, and for lines of any width: LineConv, LinePool and Residual. Each implements `forward` and `backward` on whole batches (`headers/core/Layer.h`). Threads split the work so that results do not depend on how many there are.

### Sequential Model (`src/core/models/Sequential.c`)

Runs a list of layers and implements the model interface: training step, prediction, and model files. `FeedForward.c` and `CNN.c` only list their layers. Files store the layer list, so `modelOpen()` needs nothing but the path.

### Line Reader (`src/core/models/LineReader.c`)

Reads whole lines without cutting them into letters. Convolutions give a score per character for every two columns, and
`ctcRead()` (`src/core/Ctc.c`) turns the columns into text. The same file reads whole images: `lineReaderReadLines()` for
screens, `lineReaderReadPhoto()` for photographed pages, and `lineReaderReadAny()`, which decides between them.
`src/core/Language.c` searches for the text that best fits both the image and an optional language model
(`languageRead()`, a beam search with the chance of each character after the five before it). `src/core/Words.c` then
settles words with an optional list.

### Optimizers (`src/core/Optim.c`)

AdamW and SGD with momentum, with clipping of the whole gradient's norm.

### Grad (`src/core/Grad.c`)

Derivatives of activations, used by the unit tests. Backpropagation itself is in each layer.

---

## Data Flow

### Training

```
Dataset (static or PNG)
  ↓  shuffle samples each epoch
Forward pass  →  cross-entropy loss
  ↓
Backward pass  →  gradients
  ↓
Weight update  →  clip gradient norm, AdamW or SGD
  ↓
Validation fonts  →  keep the best weights, stop early
  ↓
Save model to IO/models/*.bin
Save config to IO/configs/*.txt
```

### Inference (test / recognize)

```
Image or dataset sample
  ↓  preprocess (grayscale → crop → centre and shrink → ink = 1)
Forward pass
  ↓  softmax probabilities
Top-1 prediction + confidence
```

### Phrase Recognition (models for single letters)

```
Input PNG
  ↓  binarize
  ↓  connected components → character bounding boxes
  ↓  gap detection → spaces
For each character segment:
  ↓  same glyph normalization as training
  ↓  forward pass
  ↓  probabilities
Upper/lower case from letter heights, lookalikes from the rest of the word
  ↓
Assemble string
```

### Line Reader

```
Screenshot                              Photograph of a page
  ↓  make panels and buttons plain        ↓  even out the light, straighten
  ↓  find pieces of text, columns         ↓  erase ruled lines, cut out each line
        ↓                                       ↓
        each line: 24 rows of ink  →  network  →  CTC  →  language, known words
        ↓
Lines in reading order, with places and confidence
```

---

## Hyperparameter Configuration (`AIHeader.h`)

All compile-time defaults live in `AIHeader.h`. Runtime overrides come from `IO/configs/*.txt`.

| Constant | Default | Description |
|----------|---------|-------------|
| `DEFAULT_HIDDEN` | 512 | Hidden layer neurons |
| `DEFAULT_LR` | 0.003 | Initial learning rate (AdamW) |
| `WEIGHT_DECAY` | 0.01 | Shrinks weights by learning rate × this per step |
| `GRAD_CLIP_NORM` | 5.0 | Upper bound for the gradient norm |
| `TOTAL_PASSES` | 1500 | Most epochs to run |
| `EARLY_STOP_PASSES` | 15 | Stop after this many epochs without a better validation score |
| `DECAY_STEP` / `PNG_DECAY_STEP` | 300 / 12 | Epochs between learning rate decays, static and PNG datasets |
| `DECAY_RATE` | 0.5 | Learning rate decay factor |
| `BATCH_SIZE` | 32 | Mini-batch size |
| `STATIC_NOISE` / `PNG_NOISE` | 0.20 / 0 | Share of pixels flipped while training |

---

## Tests

`make unit-tests` builds and runs 430 checks, one file per area in `src/tests/`:

| Part | What is tested |
|---|---|
| **Arena, Tensor, Grad, Shuffle** | Alignment, overflow, reset; products, softmax and initialization against known values; derivatives |
| **FeedForward, CNN, Gradient histograms** | Shapes, finite outputs, falling loss, saving and opening |
| **Layers, Gradient check, Optimizers** | Each layer's backpropagation against finite differences; AdamW and SGD steps; gradient clipping |
| **Model file, Training checkpoint** | Exact round trip; damaged, old and mismatched files are refused; the best weights are kept |
| **Dataset split** | No font is in two of training, validation and test |
| **CTC, Line layers** | Loss against adding up every path; gradients; reading |
| **Image loading, Image preprocessing, Contrast, Line layout** | Transparent images; threshold, polarity, normalization; upper and lower case |
| **Word context, Lookalikes, Language, Known words, Lone shapes, Text encoding** | l/I/1 and O/0; doubtful words and digits inside them; UTF-8 |
| **Text on screens, Line images, Lines and their places, Pages on their side** | Panels, buttons, columns, reading order, JSON; turned pages |
| **Photographed pages** | Uneven light, slopes, ruled lines, text cut out without losing thin strokes or commas |

To look for memory errors too, as every pull request does:

```bash
make clean
make unit-tests CFLAGS="-g -O1 -fopenmp -fsanitize=address,undefined"
```

---

## Adding Something New

### New command

1. Create `src/cli/commands/MyCommand.c` + header.
2. Add dispatch case in `src/cli/Commands.c`.
3. Add flag parsing in `src/cli/ArgParse.c`.
4. Update help text.
5. Update `.github/workflows/docs/api.md`.

### New layer or activation function

1. Write its `forward`, `backward` and constructor in `src/core/layers/`.
2. Add it to `LayerKind` in `headers/core/Layer.h` and to `layerInit()`.
3. Use it in a model's layer list, and cover it in `testGradientCheck()`.

### New dataset type

1. Add to `src/dataset/Dataset.c`. Lines of text are in `src/dataset/LineDataset.c`.
2. Add static data in `IO/MemoryDatasets.c` (if static) or a new `IO/images/` subfolder (if PNG).
3. Add dataset enum and string in `headers/dataset/Dataset.h`.