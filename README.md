# miniAI

[![Language](https://img.shields.io/badge/language-C-blue.svg)](https://devdocs.io/c/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![CI/CD Pipeline](https://github.com/nelsonramosua/miniAI/workflows/CI%2FCD%20Pipeline/badge.svg)
[![Docker Hub](https://img.shields.io/docker/pulls/nelsonramosua/miniai.svg)](https://hub.docker.com/r/nelsonramosua/miniai)

**miniAI** reads text in screenshots and photographs, in English and Portuguese, with neural networks written from scratch
in pure C: no machine learning library, no dependencies. **[Try it in the browser](https://nelsonramosua.github.io/miniAI/demo/)**;
images stay on your computer.

It is also made to learn from. Smaller networks for single letters, a feed-forward one and a CNN, train in seconds or
minutes and show the fundamentals: forward propagation, backpropagation, weight decay, gradient clipping and
hyperparameter search.

## Read an Image

You need GCC and Make, on Linux, macOS (first `brew install libomp`) or WSL. The demo's model is in the repository, so
there is nothing to train:

```bash
make
MODEL=.github/workflows/website/demo/models/ctc.bin
./miniAI recognize --model $MODEL --image screenshot.png                # a screenshot or a photographed page
./miniAI recognize --model $MODEL --image scans/ paper.pdf --output texts   # many images, folders and PDF documents
./miniAI recognize --model $MODEL --image scans/ --pdf scans.pdf        # a PDF whose text can be searched
./miniAI recognize --model $MODEL --image screenshot.png --json         # text, places and confidence
```

The [releases](https://github.com/nelsonramosua/miniAI/releases) and the Docker image come with the model and need no `--model`:

```bash
docker run --rm -v "$PWD:/data" nelsonramosua/miniai recognize --image /data/screenshot.png
```

## How Well It Reads

Compared with Tesseract in its default settings, on images not used to tune miniAI. Tesseract read the photographs as they
came, which costs it much on receipts. How this was measured, and more figures, are in
[Line Reader](.github/workflows/docs/line-reader.md):

| | miniAI | Tesseract |
|---|---|---|
| 24 web pages: words found | **96.1%** | 85.2% |
| 24 web pages: printed words that are right | **89.9%** | 77.7% |
| 10 screens of code: wrong characters | **3.0%** | 4.8% |
| 112 photographed receipts: words found | **86.3%** | 56.6% |
| 112 photographed receipts: printed words that are right | **89.0%** | 22.1% |
| 30 pages of Portuguese books: words found | 94.2% | 93.7% |
| 30 pages of Portuguese books: printed words that are right | **91.9%** | 88.8% |

It knows the letters of English and Portuguese only, and handwriting is only a beginning. Letters out of focus, very small text and
unusual lettering are often misread. There is no GPU support.

<p align="center">
    <b>Line Reader Flow</b><br>
    <img src=".github/workflows/docs/diagrams/lineReaderFlow.png" alt="Line reader: from image to text" width="620">
</p>

## Train a Network

```bash
./miniAI train --dataset digits --static    # built-in digits, about a second
./miniAI test --dataset digits --static

make fonts dataset                          # draw letters in hundreds of fonts (Python 3 with Pillow)
./miniAI train --data                       # a CNN for letters and digits
./miniAI eval --data                        # accuracy on fonts it never saw

make lines train-lines                      # a line reader: about two hours on 16 cores
```

## What Is Inside

- **Layers** with their own backpropagation: dense, convolution, pooling, ReLU, dropout and residual. A model is a list of layers.
- **Models**: feed-forward, CNN, and a line reader trained with CTC, which needs no letter positions.
- **Training**: AdamW or SGD with momentum, gradient clipping, early stopping on fonts never trained on, and the same
  result for the same `--seed` on any number of threads.
- **Images**: finds text among panels, buttons and pictures; evens out, straightens and cleans photographed pages.
- **Language**: an optional language model and list of known words settle letters that look alike.
- **Memory**: arenas, so nothing is allocated piece by piece while training.

<p align="center">
    <b>System Architecture</b><br>
    <img src=".github/workflows/docs/diagrams/sysArchitecture.png" alt="System Architecture">
</p>

## Documentation

| Page | What is there |
|---|---|
| [Quick Start](.github/workflows/docs/quickstart.md) | Installation and the first model |
| [Line Reader](.github/workflows/docs/line-reader.md) | Reading images, accuracy, training your own |
| [Models for Single Letters](.github/workflows/docs/letters.md) | Datasets, training, testing, phrases |
| [API Reference](.github/workflows/docs/api.md) | Every command and option, and troubleshooting |
| [Architecture](.github/workflows/docs/architecture.md) | Files, components, how to add something |
| [How It Works](.github/workflows/docs/internals.md) | Backpropagation, training, memory, model files, images |
| [Diagrams](.github/workflows/docs/diagrams.md) | All of the above, drawn |

`make help` lists the other targets. `make docs` builds a reference of the code (needs Doxygen).

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](.github/CONTRIBUTING.md). `make unit-tests` runs the tests. Ideas:
better handwriting, more languages, very small text, batch or layer normalization, loaders for MNIST and EMNIST, and plots of
loss and filters.

## License

MIT, see [LICENSE](LICENSE). The word lists of the demo have licences of their own, in
`.github/workflows/website/demo/words/LICENSES.txt`.

## Author

**Nelson Ramos**: [GitHub](https://github.com/nelsonramosua), [LinkedIn](https://www.linkedin.com/in/nelsonrocharamos/).

## Acknowledgments

[stb_image and stb_image_write](https://github.com/nothings/stb) by Sean Barrett read and write images. The line reader
also learned from [CORD](https://github.com/clovaai/cord) and [TextOCR](https://textvqa.org/textocr/), both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
