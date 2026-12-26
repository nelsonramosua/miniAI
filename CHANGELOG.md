# Changelog

All notable changes to miniAI are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).  
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [0.2.0] — Whole lines, photographs and the first handwriting

### Added
- The line reader of the demo, the releases and the Docker image has begun to read handwriting: 12.6% wrong characters on lines it has not seen, 58.4% before.
- `tools/generateLines.py` also draws lines as photographed with a moving hand: smeared, or double. The published model was trained before that.
- Demo page: saves the image on show as a PDF document whose text can be searched.
- `recognize --pdf <file>` writes a PDF document of the images whose text can be searched, selected and copied.
- `tools/shrinkModel.py` stores the weights of a line reader in 8 bits, in a quarter of the room. The model of the demo, the releases and the Docker image is now 1 MB.
- `tools/realLines.py` also cuts lines out of WildReceipt (receipts) and BRESSAY (handwritten essays), and `tools/generateLines.py` draws short text in the cells of tables.
- Demo page: opens PDF documents, page by page (`make web-pdf`).
- `recognize` reads several images, folders and PDF documents, and `--output` writes the text of each into a file.
- Pages on their side or upside down are turned by themselves.
- `make docs` builds a reference of all functions with Doxygen.
- `tools/realLines.py` cuts training lines out of the CORD receipts and TextOCR photographs, and `tools/growModel.py` makes a trained line reader larger.
- Releases and the Docker image contain the line reader with its language and word lists.
- **Line reader**: `train --lines` trains a network that reads whole lines of text without cutting them into letters (CTC). `recognize` and `eval` accept its models. `make lines`, `make train-lines`.
- Demo page: miniAI reads images in the browser, marks the text found, and compares a feed-forward network with a CNN on single letters. `make web` compiles it to WebAssembly.
- The line reader knows 133 characters: punctuation, symbols and Portuguese accents. Model files made by earlier versions, of any kind, no longer open and have to be trained again.
- `recognize` decides by itself whether an image is a screen or a photograph of a page, and `--json` gives the places of text on photographs too.
- `make words`: with a list of known words beside the line reader, doubtful words are settled by the ones that fit the image.
- `recognize --json` prints the text, place and confidence of each line, for other programs.
- The line reader takes whole screenshots: text on panels and buttons, beside and on pictures, and in columns.
- Layers for images of any width: `LAYER_LINE_CONV`, `LAYER_LINE_POOL`, `LAYER_RESIDUAL`.
- `recognize --photo` (experimental) reads photographed sheets of paper: removes the table and shadows, straightens the page, erases ruled lines and levels bent lines of text.
- `tools/captureScreens.py` cuts labelled lines out of real web pages; `eval --phrases <file>` reads them.
- Word context settles lookalikes: `PubIic` is read as `Public`.
- `make fonts` downloads about 400 free fonts from Google Fonts, pinned by commit and checksum. Related families stay on the same side of the training/validation/test split.
- `eval` also reads 80 web-style lines (`screens.tsv`): small and coloured text and dark mode in held-out fonts.
- The dataset generator varies font weight, draws half of the varied images at screen-text sizes, and uses several processes.
- Phrases use each letter's height and position in its line to tell upper from lower case (`lineLayoutRescore`).
- Layer engine: Dense, Conv2D, MaxPool, ReLU and Dropout behind one `Layer` interface, and `Sequential`, which turns a list of layers into a model.
- AdamW and SGD with momentum (`--optimizer adamw|sgd`).
- `modelOpen()`: model files store their architecture, character map and preprocessing version.
- `eval` command: accuracy on held-out fonts and character error rate on labelled phrases. `--split train|val|test|all` applies to `eval` and `test`.
- PNG datasets are split by font into training, validation and test. Training keeps the best validation checkpoint and stops early.
- `make dataset`, `make dataset-download`, `make eval`; seeded dataset generation with a manifest of fonts.
- **Polymorphic Model Interface**: New `ModelInterface.h` with virtual table dispatch supporting multiple model architectures through a common API (`modelForward`, `modelPredict`, `modelComputeLoss`, `modelAccumulateGradients`, `modelUpdateWeights`, `modelSaveBase`, `modelLoadBase`).
- **Convolutional Neural Network (CNN)**: Full CNN implementation in `src/core/models/CNN.c` with convolution layers, ReLU activation, max pooling, and fully-connected layers. Supports automatic architecture scaling based on input size.
- **FeedForward Model**: Refactored feed-forward network now implements the polymorphic interface in `src/core/models/FeedForward.c`.
- **CNN Unit Tests**: Comprehensive test suite for CNN model structure, vtable validation, save/load round-trip, forward pass, prediction, loss computation, backpropagation, and numeric stability.
- **FeedForward Interface Tests**: Expanded tests for ModelInterface functions.
- `--seed <n>` flag for reproducible training and benchmarking.
- `--resume` flag for `train` command to continue training from existing model.
- `--verbose` flag prints loss every 100 passes during training.
- `version` command and `--version` / `-V` flag.
- `MINIAI_VERSION` constant in `AIHeader.h`.
- Unit test suite with 230+ assertions covering Arena, Tensor, Grad, Shuffle, FeedForward Model, FeedForward Interface, CNN Model, CNN Interface, ImagePreprocess, font splits and metrics, training checkpoints, layers, optimizers, model files, and backprop against finite differences. Run with `make unit-tests`.

### Removed
- PNG training images and the built binary are no longer tracked in git (see `make dataset`).
- `testPerfect` and the random confusion matrix, which checked one training image per class. Replaced by metrics over every sample.
- **Legacy Model/Glue code**: Deleted `Model.h`, `Model.c`, `Glue.h`, `Glue.c`. All functionality now provided by the polymorphic model interface.
- Marks the dataset generator drew over `0`, `1`, `I`, `i` and `l`. Real text does not have them.

### Changed
- `recognize` without `--model` uses the line reader in `IO/models`, if there is one. The one in the releases and the Docker image works as they come. `--dataset`, `--model-type` and the other options for single letters still choose a model for those.
- Releases are drafts until someone publishes them, after their packages and the Docker image have read an example. Publishing one also publishes the Docker image.
- The line reader is larger and was trained on real photographs too: on 112 receipts not used before it finds 86% of the words, before 71%.
- Unknown options and wrong values are errors, and errors no longer print the whole help.
- The lines of a page are read on several threads.
- The unit tests are in one file per area.
- **Model files have a new format; train models again.** Older files are rejected with a message.
- Models train on whole batches. The CNN step measured 7 times faster on one thread and 3 times faster on four.
- Training images and segmented characters go through the same glyph normalization (`glyphNormalize`).
- `make dataset` renders at 48x48 instead of the network's grid size. PNG training no longer flips pixels; static training still does.
- Config files have a third line with the optimizer. Files without it are ignored with a warning.
- Weight decay is separate from the gradient, and clipping limits the norm of the whole gradient.
- `benchmark` picks the best validation accuracy for PNG datasets instead of noise robustness on training images, skips the hidden-size sweep for CNN, and stores CNN results in a separate `_cnn` config file.
- Renamed `*New()` functions in TestUtils to remove redundant suffix (`trainModel`, `testPerfect`, `testRobustness`, etc.).
- Updated all command implementations (Train, Test, Benchmark, Recognize) to use the new BaseModel interface.
- `trainModel` progress output now includes total passes (`Pass 500/3000`).

### Fixed
- The Linux package starts on older systems too: its program has all its libraries inside.
- Photographed sheets: yellowish shadows at the sides were taken for table and cut off, with the text in them.
- Lines that still slope on a straightened sheet are levelled before they are read.
- Table lines are erased up to the blur of the numbers beside them, instead of leaving dashes.
- A narrow table beside the text of a photographed sheet is read as a column of its own, not at the end of its lines.
- The end of a long line was sometimes left out, when a reading of only part of the line was slightly surer.
- A closing bracket at the end of a line was sometimes left out because the language model did not expect it.
- Phone photographs stored sideways are turned upright, and transparent images get a background.
- Training further no longer replaces a model with a worse one, and a failed save keeps the old file.
- Model files with unfit layers are refused; some could write outside memory.
- Demo page: a slow download no longer replaces the image chosen after it.
- Very long and noisy images are read much faster.
- Photographs of paper: thin strokes, commas and the dots of letters were lost when a line was cut out of the page.
- Light text on mid-tone colours was read as background, underlined links as letters, and small `m`, `n` and `h` were split in two.
- Spaces appeared inside words with tight letters.
- The ink threshold overflowed an `int` on images above roughly 90,000 pixels and could come out wrong.
- Grey and coloured text reached the network fainter than black text. Contrast is now evened out for training and recognition.
- The generator's thinning step could erase letters with thin strokes.
- `eval` without `--data` looked for the static model, which has no phrases to read. It now uses the PNG model.
- `--seed` gives the same model on any number of threads.
- **Critical:** Training used ink = 0 while phrase segmentation produced ink = 1, so `recognize` read negatives of what the model had learned. **PNG models must be retrained.**
- `--static` with a `--grid` other than the built-in size read past the end of the data; it is now rejected.
- Training creates `IO/models` if missing and fails if the model cannot be saved.
- **Critical:** Double `rand()` call in benchmark stress test caused random pixels to be read from one index and written to a different index. Both now flip the same pixel.
- **Critical:** Learning rate decay in `runSingleExperiment` (benchmark) was `DECAY_STEP / outputSize` times faster than in `trainModel`. Both now decay at the same `DECAY_STEP` interval.
- `actions/first-interaction`: altered workflow to work correctly.
- `discussion category forms`: removed invalid `category:` top-level key from all templates.
- `Segmenter.c`: `realloc` pattern for `bounds` and `gaps` arrays now uses temporary variables to prevent memory leaks.
- `Recognize.c`: removed useless ternary `phrase[i == 0 ? 0 : i]`.
- `Makefile` `.PHONY`: removed non-existent targets; added all new targets.

---

## [0.1.0] — Initial Release

### Added
- Feed-forward neural network in pure C with no ML library dependencies.
- Arena allocator for deterministic, zero-fragmentation memory management.
- Digit recognition: 5×5 static dataset and 8×8 PNG dataset.
- Alphanumeric recognition (62 classes): 8×8 static and 16×16 PNG datasets.
- Phrase recognition with automatic character segmentation via vertical projection.
- Otsu thresholding, bilinear resize, and center-of-mass centering in the image preprocessing pipeline.
- Mini-batch SGD with gradient clipping, L2 regularisation, and learning rate decay.
- Hyperparameter benchmark: grid search over hidden sizes and learning rates, saves best config automatically.
- Unified CLI: `train`, `test`, `benchmark`, `recognize`, `help`.
- `--load` flag to skip training and test an existing model.
- Salt-and-pepper robustness test and confusion matrix.
- OpenMP parallelisation for `tensorDot` and `tensorReLUDerivative`.
- Multi-platform CI/CD (Ubuntu + macOS), nightly builds, CodeQL, Trivy, Valgrind, cppcheck.
- GitHub Pages documentation site.
- Docker image published to Docker Hub and GitHub Container Registry on release.
- Dependabot for GitHub Actions and Docker updates.