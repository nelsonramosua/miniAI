---
layout: default
title: API Reference
permalink: /api.html
---

# API Reference

## Commands

### `train`

Train a new model, or continue training one.

```bash
./miniAI train --dataset <digits|alpha> [--static | --data [path]] [--model-type <type>] [--resume]
./miniAI train --lines <folder> [--passes <n>] [--resume]
```

| Flag | Description |
|------|-------------|
| `--dataset digits` | Train on digit recognition (0–9) |
| `--dataset alpha` | Train on alphanumeric recognition (0–9, A–Z, a–z) — **default** |
| `--static` | Use in-memory static dataset — **default when no mode given** |
| `--data [path]` | Use PNG dataset (create it with `make dataset`). Optional custom path; defaults to `IO/images/` |
| `--model-type <type>` | `feedforward` or `cnn`. Default: `cnn` for alpha PNG, `feedforward` otherwise |
| `--resume` | Load an existing model and continue training |
| `--load` | Load an existing model and only measure it |
| `--optimizer <name>` | `adamw` or `sgd`. Default: `adamw`, or the benchmark's choice |
| `--lines <folder>` | Train a line reader on lines from `make lines` |
| `--passes <n>` | With `--lines`: times over the data. Default: 10 |

PNG datasets are split by font. Training watches the validation fonts, keeps the best weights and stops when they no
longer improve.

**Examples:**

```bash
# Static digits (fastest)
./miniAI train --dataset digits --static

# PNG alphanumeric (realistic)
./miniAI train --dataset alpha --data

# Custom PNG directory
./miniAI train --dataset digits --data /path/to/my/digits/

# Continue training an existing model
./miniAI train --dataset alpha --data --resume

# Line reader (about two hours on 16 cores; needs make fonts and make lines)
./miniAI train --lines IO/lines --model IO/models/line_reader.bin
```

---

### `test`

Test a trained model on a full dataset or a single image.

```bash
# Test on dataset
./miniAI test [--model <path>] --dataset <type> [--static | --data [path]]

# Test on single image (PNG mode automatic)
./miniAI test [--model <path>] --image <path>
```

| Flag | Description |
|------|-------------|
| `--model <path>` | Path to `.bin` model file. Inferred from dataset type if omitted |
| `--dataset <type>` | Dataset type: `digits` or `alpha` |
| `--static` | Use static dataset |
| `--data [path]` | Use PNG dataset |
| `--split <fonts>` | PNG datasets: `train`, `val`, `test` or `all` fonts. Default: `val` |
| `--image <path>` | Test on a single image (auto-selects PNG model) |

**Examples:**

```bash
# Test static digit model
./miniAI test --dataset digits --static

# Test PNG alpha model
./miniAI test --dataset alpha --data

# Predict a single image
./miniAI test --image my_char.png

# Explicit model path
./miniAI test --model IO/models/digit_brain_png.bin --image test.png
```

**Important:** Models are not interchangeable between static and PNG. Static models expect different input dimensions than PNG models.

---

### `eval`

Measure accuracy on fonts never used in training, and the character error rate (CER) on phrases.

```bash
./miniAI eval --data [--split <fonts>] [--phrases <file>]
./miniAI eval --model IO/models/line_reader.bin
```

| Flag | Description |
|------|-------------|
| `--split <fonts>` | `val` (default) while tuning, `test` only for final numbers |
| `--phrases <file>` | Read these labelled lines instead of the built-in ones |
| `--verbose` | Print what each phrase was read as |

---

### `benchmark`

Run a hyperparameter grid search to find the best hidden size and learning rate.

```bash
./miniAI benchmark --dataset <type> [--static | --data [path]] [--reps <n>]
```

| Flag | Description |
|------|-------------|
| `--reps <n>` | Number of repetitions per configuration (default: 3). More = more stable results |

Searches over:
- Hidden sizes: `{16, 32, 64, 128, 256, 512, 1024}`
- Learning rates: `{0.0003, 0.001, 0.002, 0.004, 0.01, 0.02}`

A CNN has no hidden size to choose, so only learning rates are tried.

The best configuration is automatically saved to `IO/configs/` and used by later training runs.

**Examples:**

```bash
./miniAI benchmark --dataset digits --static --reps 3
./miniAI benchmark --dataset alpha --data --reps 5
```

---

### `recognize`

Read the text in an image: a phrase, a screenshot or a photographed page.

```bash
./miniAI recognize [--dataset <type>] [--model <path>] --image <path>
./miniAI recognize --model IO/models/line_reader.bin --image <path> [--photo] [--json] [--pdf <file>]
```

With a **line reader**, whole lines are read at once: English and Portuguese, with punctuation and accents, on
screenshots and photographs. With a model for **single letters**, the phrase is cut into letters first, which only works
for clean text.

| Flag | Description |
|------|-------------|
| `--photo` | Treat the image as a photograph of a page. By default miniAI decides from the image |
| `--json` | Print only JSON: text, places in pixels and confidence of each line |

If there is a `language.bin` (`make language`) or a `words.txt` (`make words`) beside the line reader, they help to settle
letters and words that look alike.

**Examples:**

```bash
# Screenshot
./miniAI recognize --model IO/models/line_reader.bin --image screenshot.png

# Phrase, with the model for single letters
./miniAI recognize --image IO/images/testPhrases/hello_world_train.png

# Digits only
./miniAI recognize --dataset digits --image numbers.png
```

---

### `help`

Show usage information.

```bash
./miniAI help
```

### `version`

```bash
./miniAI version    # also --version, -V
```

---

## Global Options

| Flag | Description |
|------|-------------|
| `--dataset <type>` | Dataset type: `digits` or `alpha` (default: `alpha`) |
| `--data [path]` | Use PNG dataset. Path optional |
| `--static` | Use static in-memory dataset |
| `--model <path>` | Explicit path to model `.bin` file |
| `--image <path>` | Path to input PNG image |
| `--grid <size>` | Grid size: `8` or `16` (default: auto-detected) |
| `--reps <n>` | Benchmark repetitions (default: `3`) |
| `--load` | Load existing model instead of creating a new one |
| `--resume` | Load existing model and continue training |
| `--seed <n>` | Fixed random seed: the same seed gives the same model (default: random) |
| `--verbose` | Verbose output |

---

## Model Files

| Model | Dataset | Input | Classes |
|-------|---------|-------|---------|
| `IO/models/digit_brain.bin` | Digits static | 5×5 = 25 | 10 |
| `IO/models/digit_brain_png.bin` | Digits PNG | 8×8 = 64 | 10 |
| `IO/models/digit_cnn_png.bin` | Digits PNG, `--model-type cnn` | 8×8 = 64 | 10 |
| `IO/models/alpha_brain.bin` | Alpha static | 8×8 = 64 | 62 |
| `IO/models/alpha_cnn_png.bin` | Alpha PNG | 16×16 = 256 | 62 |
| `IO/models/alpha_brain_png.bin` | Alpha PNG, `--model-type feedforward` | 16×16 = 256 | 62 |
| `IO/models/line_reader.bin` | Lines of text | 24 rows, any width | 133 |

A model file holds its layers and characters, so opening it needs nothing else. Files from older versions are refused.

---

## Config Files

Best hyperparameters are saved to `IO/configs/` after benchmarking:

```
IO/configs/best_config_digits_static.txt
IO/configs/best_config_digits_png.txt
IO/configs/best_config_alpha_static.txt
IO/configs/best_config_alpha_png.txt
```

Those of a CNN end in `_cnn.txt`. Format (3 lines):
```
256       ← hidden size
0.010000  ← learning rate
adamw     ← optimizer the learning rate was chosen for
```

These are loaded automatically before training. You can edit them manually.

---

## Docker

```bash
# Pull
docker pull nelsonramosua/miniai:latest

# Train (mount IO/ to persist models)
docker run --rm -v $(pwd)/IO:/app/IO nelsonramosua/miniai train --dataset digits --static

# Test
docker run --rm -v $(pwd)/IO:/app/IO nelsonramosua/miniai test --dataset digits --static

# Help
docker run --rm nelsonramosua/miniai help
```