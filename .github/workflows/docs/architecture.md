---
layout: default
title: Architecture
permalink: /architecture.html
---

# Architecture

For visual diagrams of every layer, see **[Diagrams](diagrams.html)** — system architecture, data flows, backpropagation, memory model, and module dependencies.

## System Overview

miniAI is organized into four layers that communicate top-down:

```
CLI Layer          -> Parses commands and arguments.
Dataset Layer      -> Loads and prepares training data.
Core Layer         -> Neural network: forward pass, backprop, gradients.
Image Layer        -> PNG loading, preprocessing, segmentation.
```

---

## Directory Structure

```
miniAI/
├── headers/               # Public headers, mirroring src/
│   ├── core/              # Arena, Tensor, Layer, Optim, ModelInterface, Grad
│   │   ├── layers/        # Layers.h
│   │   └── models/        # Sequential.h
│   ├── cli/               # ArgParse, Commands
│   ├── dataset/           # Dataset, Metrics, TestUtils
│   ├── image/             # ImageLoader, ImagePreprocess, Glyph, Segmenter
│   └── utils/
├── src/                   # Implementations
│   ├── core/
│   │   ├── layers/        # Dense.c, Conv2D.c, MaxPool.c, Activations.c
│   │   └── models/        # Sequential.c, FeedForward.c, CNN.c
│   ├── cli/
│   │   └── commands/      # Train.c, Test.c, Eval.c, Benchmark.c, Recognize.c
│   ├── dataset/
│   └── image/
├── IO/
│   ├── MemoryDatasets.c/h # Hardcoded static datasets
│   ├── images/            # PNG training data
│   ├── models/            # Trained .bin model files
│   └── configs/           # Saved hyperparameter configs
├── docs/                  # Documentation source (this site)
├── tools/                 # Python scripts for PNG generation
├── AIHeader.h             # Central include — all constants and types
└── miniAI.c               # Entry point
```

---

## Core Components

### Arena Allocator (`src/core/Arena.c`)

Custom memory allocator. Instead of `malloc`/`free` per object, all allocations come from a pre-allocated slab. Reset is O(1) — just resets a pointer.

Two arenas are used at runtime:
- **`perm`** — persistent (model weights, layer structures)
- **`scratch`** — temporary (activations per forward pass, reset between iterations)

```c
Arena *perm    = arenaInit(16 * MB);
Arena *scratch = arenaInit(4 * MB);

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

Polymorphic model interface with virtual table dispatch. Supports multiple model types (FeedForward, CNN) through a common API.

```c
typedef struct BaseModel {
    const ModelVTable *vtable;   // Virtual function table
    ModelType type;              // MODEL_FEEDFORWARD or MODEL_CNN
    int inputSize, outputSize;
} BaseModel;
```

### Layers (`src/core/layers/`)

Dense, Conv2D, MaxPool, ReLU and Dropout. Each implements `forward` and `backward` on whole batches (`headers/core/Layer.h`). Threads split the work so that results do not depend on how many there are.

### Sequential Model (`src/core/models/Sequential.c`)

Runs a list of layers and implements the model interface: training step, prediction, and model files. `FeedForward.c` and `CNN.c` only list their layers. Files store the layer list, so `modelOpen()` needs nothing but the path.

### Optimizers (`src/core/Optim.c`)

AdamW and SGD with momentum, with clipping of the whole gradient's norm.

### Grad (`src/core/Grad.c`)

- **`Grad.c`** — backpropagation helpers: delta propagation through ReLU derivative, gradient accumulation.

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

### Phrase Recognition

```
Input PNG
  ↓  binarize
  ↓  connected components → character bounding boxes
  ↓  gap detection → spaces
For each character segment:
  ↓  same glyph normalization as training
  ↓  forward pass
  ↓  top-1 prediction
Assemble string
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

## Adding Something New

### New command

1. Create `src/cli/commands/MyCommand.c` + header.
2. Add dispatch case in `src/cli/Commands.c`.
3. Add flag parsing in `src/cli/ArgParse.c`.
4. Update help text.
5. Update `docs/api.md`.

### New layer or activation function

1. Write its `forward`, `backward` and constructor in `src/core/layers/`.
2. Add it to `LayerKind` in `headers/core/Layer.h` and to `layerInit()`.
3. Use it in a model's layer list, and cover it in `testGradientCheck()`.

### New dataset type

1. Add to `src/dataset/Dataset.c`.
2. Add static data in `IO/MemoryDatasets.c` (if static) or a new `IO/images/` subfolder (if PNG).
3. Add dataset enum and string in `headers/dataset/Dataset.h`.