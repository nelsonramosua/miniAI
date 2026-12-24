---
layout: default
title: How It Works
permalink: /internals.html
---

# How It Works

How the networks and the image code work. For which file does what, see [Architecture](architecture.html).

## Layers and Models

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
| `LAYER_HOG` | side, cell, block, bins (first layer only: it has no gradient) |

To add a layer kind, write its constructor in `src/core/layers/`, add it to `LayerKind` and `layerInit()`, and
include it in `testGradientCheck()`, which compares backpropagation with finite differences.

### Making a Model

```c
// Create a FeedForward model (input -> hidden -> output)
BaseModel *ff = createFeedForwardModel(arena, inputSize, hiddenSize, outputSize);

// The same, on gradient histograms of the image
BaseModel *hog = createHogModel(arena, inputSize, hiddenSize, outputSize);

// Create a CNN model (for image inputs)
BaseModel *cnn = createCNNModel(arena, inputSize, outputSize);

// Create a line reader (24 rows, any width)
BaseModel *reader = createLineReader(arena);

// By type
BaseModel *m = createModel(arena, MODEL_FEEDFORWARD, inputSize, hiddenSize, outputSize);

// From a trained model file, which describes its own architecture
BaseModel *trained = modelOpen(arena, "IO/models/alpha_cnn_png.bin");
```

## Forward Pass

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
### Dataflow

<p align="center">
    <b>Forward Pass</b><br>
    <img src="diagrams/forwardPass.png" alt="Forward Pass">
</p>

## Backpropagation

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

### Dataflow
<p align="center">
    <b>Backward Pass</b><br>
    <img src="diagrams/backwardPass_Layer_i.png" alt="Backward Pass">
</p>

## Training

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

### Initial Weights

Each starts at random, in a range that depends on the size of its layer (Xavier/He). That keeps the spread of activations
about the same from layer to layer:

```c
float scale = sqrtf(2.0f / (float)inSize);
t->data[i] = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * scale;
```

## Memory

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

## Model Files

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
[float32[]]              - Weights, then biases, of each layer in order; 8 bits each, with a scale per row,
                           in files made by tools/shrinkModel.py
```

Files from other versions, cut short, or trained on differently prepared images are rejected with a message.

## Images

### Preprocessing Pipeline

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

### Phrase Segmentation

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

### Phrase Recognition Dataflow

<p align="center">
    <b>Phrase Recognition Flow</b><br>
    <img src="diagrams/phraseRecognitionFlow.png" alt="Phrase Recognition Flow">
</p>

## Threads

Threads (OpenMP) share the work of the longest loops, such as matrix products. Results do not depend on how many there are.

## References

### Fundamental Concepts
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen.
- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow, Bengio, Courville.
- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/).

### Implementation Techniques
- [Backpropagation Algorithm](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf) - Yann LeCun.
- [Xavier Initialization](http://proceedings.mlr.press/v9/glorot10a.html) - Glorot & Bengio.
- [Adam Optimizer](https://arxiv.org/abs/1412.6980) - Kingma & Ba; [AdamW](https://arxiv.org/abs/1711.05101) - Loshchilov & Hutter.
- [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) - Graves et al., which trains the line reader.

### Regularization Papers
- [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) - Srivastava et al (shoutout to Toronto Uni colleagues!).
- [Batch Normalization](https://arxiv.org/abs/1502.03167) - Ioffe & Szegedy.

## Design Decisions

1. **Zero Dependencies**: Only C stdlib and libm for maximum portability.
2. **Arena Allocator**: Trade-off between flexibility and performance.
3. **Row-Major**: Matrices in row-major for cache locality.
4. **Hardcoded Activations**: ReLU/Softmax hardcoded for simplicity.
5. **Unified CLI**: Single executable with multiple commands for ease of use.
