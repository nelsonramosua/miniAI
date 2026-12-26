miniAI reads text in screenshots and photographs, in English and Portuguese, with neural networks written from scratch in
pure C. **[Try it in the browser](https://nelsonramosua.github.io/miniAI/demo/)**; images stay on your computer.

## What It Does

- Reads whole screenshots, photographed pages, receipts and PDF documents. The packages come with a trained model.
- Writes PDF documents whose text can be searched and copied (`--pdf`), or places and confidence as JSON (`--json`).
- Has begun to read handwriting. Single lines often work; whole pages of notes seldom do.
- Also trains small networks for single letters, to learn how they work.

How well it reads, with measurements: [Line Reader](https://nelsonramosua.github.io/miniAI/line-reader.html).
All changes: [CHANGELOG.md](https://github.com/nelsonramosua/miniAI/blob/main/CHANGELOG.md).

## Downloads

- **Linux (x64)**: `miniAI-linux-x64.zip`
- **macOS (Apple silicon)**: `miniAI-macos-arm64.zip`. Needs OpenMP: `brew install libomp`.
- `miniai-dataset.tar.gz`: pictures of letters, only for training networks for single letters.

The `.sha256` files hold the checksums.

```bash
unzip miniAI-linux-x64.zip
cd miniAI
./miniAI recognize --image screenshot.png
```

macOS may refuse to open a downloaded program. If you trust it, allow it with `xattr -d com.apple.quarantine miniAI`.
PDF documents need `pdftoppm`, from Poppler (`apt install poppler-utils` or `brew install poppler`).

With Docker:

```bash
docker run --rm -v "$PWD:/data" nelsonramosua/miniai recognize --image /data/screenshot.png
```

## Good to Know

- **Models from earlier versions do not open** and have to be trained again.
- **The trained model is not for commercial use.** It learned handwriting from BRESSAY, which is for research and teaching
  only. `IO/models/LICENSES.txt` in the packages names all its sources. The code has its own licence, in `LICENSE`.
