---
layout: default
title: Quick Start
permalink: /quickstart.html
---

# Quick Start Guide

## Installation

### Option 1: Download Release Binary

Download the latest pre-built binary for your platform:

- [Linux x64](https://github.com/nelsonramosua/miniAI/releases/latest)
- [macOS on Apple silicon](https://github.com/nelsonramosua/miniAI/releases/latest)

```bash
unzip miniAI-linux-x64.zip        # on macOS: miniAI-macos-arm64.zip
cd miniAI
./miniAI recognize --image screenshot.png
```

It comes with a trained model. On macOS it needs OpenMP: `brew install libomp`. PDF documents need `pdftoppm`, from
Poppler (`apt install poppler-utils` or `brew install poppler`).

### Option 2: Build from Source

**Prerequisites:** GCC (or Clang on macOS), Make, Python 3 (optional, for PNG generation)

```bash
git clone https://github.com/nelsonramosua/miniAI.git
cd miniAI
make
./miniAI help
```

**macOS note:** OpenMP is handled automatically by the Makefile. If you hit issues, install `libomp`:
```bash
brew install libomp
```

### Option 3: Docker

```bash
docker pull nelsonramosua/miniai:latest
docker run --rm -v "$PWD:/data" nelsonramosua/miniai recognize --image /data/screenshot.png
```

---

## Read a Screenshot

The release and the Docker image use their model by themselves:

```bash
./miniAI recognize --image screenshot.png
```

Built from source, name the browser demo's model, which is in the repository:

```bash
./miniAI recognize --model .github/workflows/website/demo/models/ctc.bin --image screenshot.png
```

It reads English and Portuguese, on screenshots and on photographs of pages. Or [try it in your browser](demo/).

---

## Your First Model

### Train on digits (about a second)

```bash
./miniAI train --dataset digits --static
```

### Test the model

```bash
./miniAI test --dataset digits --static
```

### That's it — you trained a neural network in C!

---

## Common Workflows

### Static workflow (fast, for development)

```bash
# Train
./miniAI train --dataset digits --static

# Test
./miniAI test --dataset digits --static

# Find best hyperparameters
./miniAI benchmark --dataset digits --static --reps 3

# Train again with the settings it found
./miniAI train --dataset digits --static
```

### PNG workflow (realistic images)

The images are not in git: create them once with `make fonts` and `make dataset` (Python 3 with Pillow).

```bash
# Train
./miniAI train --dataset digits --data

# Test on dataset
./miniAI test --dataset digits --data

# Test on a single image
./miniAI test --dataset digits --image my_digit.png

# Benchmark
./miniAI benchmark --dataset digits --data --reps 3
```

### Alphanumeric + phrase recognition

```bash
# Train alphanumeric PNG model
./miniAI train --dataset alpha --data

# Accuracy on fonts it never saw, and errors on phrases
./miniAI eval --data

# Recognize a phrase in an image
./miniAI recognize --dataset alpha --image IO/images/testPhrases/hello_world_train.png
```

### Train your own line reader

About two hours on 16 cores.

```bash
make fonts          # about 400 free fonts
make lines          # 480,000 labelled lines (4 GB)
make train-lines    # saves IO/models/line_reader.bin
make words          # optional: list of known words, to settle doubtful ones
make language       # optional: what usually follows in English, Portuguese and code
```

---