---
layout: default
title: Diagrams
permalink: /diagrams.html
---

# Architecture Diagrams

The images in the README are drawn from this page. After changing a diagram here, run `make diagrams`.

---

## 1. System Architecture

The parts of miniAI and what each one does. An arrow means "uses".

<!-- image: sysArchitecture -->
```mermaid
flowchart TB
    subgraph CLI["Command line (src/cli)"]
        AP["ArgParse.c, Commands.c<br/>options, choice of command"]
        CM["commands/<br/>train - test - eval - benchmark - recognize"]
    end
    WEB["src/web/WebApi.c<br/>the same code in the browser"]

    subgraph DATA["Datasets (src/dataset)"]
        DS["Dataset.c<br/>built-in or PNG letters, split by font"]
        LD["LineDataset.c<br/>lines of text, training of the line reader"]
        TU["TestUtils.c, Metrics.c<br/>training of letters, benchmark, accuracy, CER"]
    end

    subgraph CORE["Networks (src/core)"]
        LR["models/LineReader.c<br/>reads whole lines, pages and photographs"]
        WO["Ctc.c, Language.c, Words.c<br/>columns to text, language, known words"]
        SE["models/Sequential.c<br/>any list of layers: train, predict, save, open"]
        FC["models/FeedForward.c, CNN.c<br/>lists of layers for single letters"]
        LA["layers/<br/>dense - convolution - pooling - ReLU - dropout - residual"]
        OP["Optim.c<br/>AdamW, SGD with momentum"]
        TA["Tensor.c, Arena.c<br/>matrices and memory"]
    end

    subgraph IMAGE["Images (src/image)"]
        ST["ScreenText.c, LineImage.c<br/>text on screens, columns, lines"]
        PG["Page.c<br/>photographs of paper"]
        SG["Segmenter.c, Glyph.c<br/>cut a phrase into letters"]
        CX["LineLayout.c, WordContext.c<br/>upper and lower case, lookalikes"]
        IP["ImageLoader.c, ImagePreprocess.c<br/>PNG, grey levels, threshold"]
    end

    AP --> CM
    CM --> DS & LD & TU & LR
    WEB --> LR & SG
    LD --> LR
    TU --> SE & CX
    LR --> SE & WO & ST & PG
    FC --> SE
    SE --> LA & OP
    LA & OP --> TA
    DS --> SG & IP
    ST & PG & SG --> IP

    style CLI fill:#dbeafe,stroke:#3b82f6
    style CORE fill:#dcfce7,stroke:#22c55e
    style DATA fill:#fef9c3,stroke:#eab308
    style IMAGE fill:#fce7f3,stroke:#ec4899
```

---

## 2. Module Dependencies

Which headers include which. Each `.c` file includes its own header; `AIHeader.h` holds the constants.

<!-- image: moduleDependencies -->
```mermaid
flowchart LR
    subgraph CLI["cli"]
        CMD["Commands.h"] --> ARG["ArgParse.h"]
        COM["Common.h"] --> ARG
    end

    subgraph DATASET["dataset"]
        TU["TestUtils.h"] --> DS["Dataset.h"]
        ME["Metrics.h"] --> DS
        LD["LineDataset.h"]
    end

    subgraph CORE["core"]
        LR["LineReader.h"] --> SQ["Sequential.h"]
        SQ --> MI["ModelInterface.h"]
        SQ --> OP["Optim.h"]
        WO["Language.h, Words.h"] --> MI
        OP --> LY["Layer.h"]
        LS["Layers.h"] --> LY
        LY --> TE["Tensor.h"]
        MI --> TE
        GR["Grad.h"] --> TE
        TE --> AR["Arena.h"]
        CT["Ctc.h"] --> AR
    end

    subgraph IMAGE["image"]
        SG["Segmenter.h"] --> IP["ImagePreprocess.h"]
        IP --> IL["ImageLoader.h"]
        PG["Page.h"] --> IL
        LI["LineImage.h"] --> IL
        PG --> GL["Glyph.h"]
        LI --> GL
        SG --> GL
        ST["ScreenText.h"] --> GL
        LL["LineLayout.h"] --> GL
        WC["WordContext.h"]
    end

    ARG --> DS
    ARG --> MI
    COM --> DS
    TU --> MI
    ME --> MI
    LD --> LR
    DS --> SG
    LR --> GL
    LR --> IL

    style CLI fill:#dbeafe,stroke:#3b82f6
    style CORE fill:#dcfce7,stroke:#22c55e
    style DATASET fill:#fef9c3,stroke:#eab308
    style IMAGE fill:#fce7f3,stroke:#ec4899
```

---

## 3. Training Data Flow

What `./miniAI train` does for single letters: `cmdTrain()`, then `trainModel()`.

<!-- image: trainingDataFlow -->
```mermaid
flowchart TB
    A(["miniAI train --data"]) --> C{"--static?"}
    C -- yes --> D["datasetCreateMemory()<br/>digits 5x5, alpha 8x8"]
    C -- no --> E["datasetCreatePNG()<br/>digits 8x8, alpha 16x16"]
    E --> S["datasetSplit()<br/>fonts for training, validation and test"]
    D & S --> F["benchmark's best settings, if saved<br/>IO/configs/best_config_*.txt"]
    F --> G["createModel(), or modelOpen()<br/>with --load or --resume"]
    G --> I

    subgraph loop["Repeat"]
        I["shuffle the samples"] --> L["for each batch of 32:<br/>modelAccumulateBatch(), forward and backward<br/>modelUpdateWeights(), AdamW or SGD"]
        L --> P["learning rate x 0.5 every 12 passes<br/>(built-in letters: every 300)"]
        P --> K["every 5 passes: measure the validation fonts,<br/>save the model if it is the best so far"]
        K --> V["again, until 15 passes bring nothing better<br/>or 1500 are done"]
    end

    V --> Q["go back to the best saved weights"]
    Q --> R["accuracy, confusions, noise test, demo"]

    style loop fill:#f0fdf4,stroke:#22c55e
```

Built-in letters have no validation fonts: they train for all passes and are saved at the end. The line reader has its
own loop, `trainLineReader()`: 64 lines per step, CTC loss, AdamW with a warm-up and a cosine learning rate, and a check
of the validation lines every 1000 steps.

---

## 4. Inference Data Flow

What `./miniAI test --image` does with a picture of one letter.

<!-- image: inferenceDataFlow -->
```mermaid
flowchart TB
    A(["miniAI test --image char.png"]) --> B["modelOpen()<br/>the file lists the layers, the characters<br/>and how images were prepared"]
    B --> C["imageLoad()"]

    subgraph prep["imagePreprocess()"]
        D["grey levels<br/>0.299 R + 0.587 G + 0.114 B"] --> E["light text on dark? invert"]
        E --> F["Otsu threshold<br/>box around the ink"]
        F --> G["glyphNormalize()<br/>centre, shrink by area average, ink = 1"]
    end

    C --> D
    G --> H["modelPredict()<br/>each layer's forward()"]
    H --> I["softmax<br/>scores to probabilities"]
    I --> J(["best five characters"])

    style prep fill:#fce7f3,stroke:#ec4899
```

---

## 5. Phrase Recognition Flow

What `./miniAI recognize` does with a model for single letters. It cuts the text into letters first; the line reader
below does not.

<!-- image: phraseRecognitionFlow -->
```mermaid
flowchart TB
    A(["miniAI recognize --image phrase.png"]) --> C

    subgraph seg["segmentPhrase()"]
        C["grey levels, dark text on light,<br/>Otsu threshold"] --> D["remove specks and underlines<br/>enlarge small text"]
        D --> E["findComponents()<br/>connected shapes"]
        E --> F["join dots and accents to letters<br/>split shapes that are too wide"]
        F --> G["lines, order from left to right,<br/>spaces from the gaps"]
        G --> H["glyphNormalize() for each letter"]
    end

    H --> I["modelForward() and softmax<br/>for each letter"]
    I --> J["lineLayoutRescore()<br/>upper or lower case from the letter's height"]
    J --> K["wordContextRescore()<br/>l, I or 1 and O or 0 from the rest of the word"]
    K --> L(["text and confidence of each letter"])

    style seg fill:#fdf4ff,stroke:#a855f7
```

---

## 6. Line Reader Flow

What `./miniAI recognize` and the browser demo do with a line reader: `lineReaderReadAny()`.

<!-- image: lineReaderFlow -->
```mermaid
flowchart TB
    A(["screenshot or photograph"]) --> S1

    subgraph screen["Read as a screen"]
        S1["flattenBackgrounds()<br/>panels and buttons become plain"] --> S2["findTextPieces(), findTextLines()<br/>pieces of text, columns"]
        S2 --> S3["read each piece<br/>and light or dark marks on pictures"]
        S3 --> S4["keep the readings to trust,<br/>put them in reading order"]
    end

    S4 --> Q{"mean confidence<br/>at least 0.993?"}
    Q -- yes --> Z(["lines: text, place, confidence"])
    Q -- no --> P1
    A -- "with --photo" --> P1

    subgraph photo["Read as a photo"]
        P1["even out the light<br/>remove what surrounds the sheet"] --> P2["straighten the page<br/>erase ruled lines"]
        P2 --> P3["pageFindText()<br/>cut out each line and level it"]
        P3 --> P4["read each line"]
    end

    P4 --> K["if read both ways, keep the one<br/>that is surer of more text"]
    K --> Z

    subgraph line["Each line"]
        L1["lineNormalize()<br/>24 rows of ink"] --> L2["lineReaderRead(): the network gives<br/>a score per character for every two columns"]
        L2 --> L3["languageRead(), or ctcRead() without a language<br/>columns to text"]
        L3 --> L4["fixLookalikes(), wordsRepair()<br/>lookalikes, known words"]
    end

    S3 -.-> L1
    P4 -.-> L1

    style screen fill:#dbeafe,stroke:#3b82f6
    style photo fill:#fce7f3,stroke:#ec4899
    style line fill:#dcfce7,stroke:#22c55e
```

---

## 7. Line Reader Network

The layers of `createLineReader()`, 691,686 weights. The model of the demo was made larger with `tools/growModel.py`: twice
as many filters in the first three convolutions, and a fourth residual block; 1,064,326 weights. Sizes are channels x rows x columns, for a line W pixels wide.

<!-- image: lineReaderNetwork -->
```mermaid
flowchart TB
    A["line of text<br/>1 x 24 x W"] --> B["convolution 3x3, ReLU<br/>24 x 24 x W"]
    B --> C["pooling 2x2<br/>24 x 12 x W/2"]
    C --> D["convolution 3x3, ReLU<br/>48 x 12 x W/2"]
    D --> E["pooling 2x1<br/>48 x 6 x W/2"]
    E --> F["convolution 3x3, ReLU<br/>64 x 6 x W/2"]
    F --> G["convolution over all 6 rows<br/>192 x 1 x W/2"]
    G --> H["3 residual blocks, width 5, spread 1, 2 and 4<br/>each column sees about five letters either side"]
    H --> I["ReLU, then a score for 133 characters<br/>and for nothing new: 134 x W/2"]
    I --> J["training: ctcLoss()<br/>every way the columns can spell the right text"]
    I --> K["reading: ctcRead()<br/>best score per column, repeats joined"]

    style J fill:#fef9c3,stroke:#eab308
    style K fill:#dcfce7,stroke:#22c55e
```

---

## 8. Memory Architecture

Two arenas per command. `arenaAlloc()` moves a pointer and clears the memory; `arenaReset()` puts the pointer back.

<!-- image: memoryArchitecture -->
```mermaid
flowchart TB
    subgraph perm["Permanent arena: 64 MB"]
        P1["model and its list of layers"]
        P2["weights, biases and their gradients"]
        P3["the optimizer's running averages"]
    end

    subgraph scratch["Scratch arena: 16 MB, or 384 MB to read lines"]
        S1["batch of inputs"]
        S2["output of every layer,<br/>kept for the backward pass"]
        S3["gradients passed between layers"]
    end

    P0(["whole command"]) --> perm
    S0(["one batch, or one line"]) --> scratch
    scratch --> R["arenaReset()<br/>everything freed at once"]
    R --> S0

    style perm fill:#dcfce7,stroke:#16a34a
    style scratch fill:#fee2e2,stroke:#dc2626
```

The line reader trains on several threads, and each has its own pair of arenas.

---

## 9. Forward Pass

`modelForward()` for the feed-forward network. A batch has one sample per row.

<!-- image: forwardPass -->
```mermaid
flowchart TB
    IN["input X<br/>batch x inputs"] --> Z0

    subgraph L0["Hidden layer"]
        Z0["Dense: Z0 = X W0 + b0<br/>W0 is inputs x hidden"] --> A0["ReLU: A0 = max(0, Z0)"]
    end

    subgraph L1["Output layer"]
        Z1["Dense: Z1 = A0 W1 + b1<br/>W1 is hidden x classes"]
    end

    A0 --> Z1
    Z1 --> SM["softmax<br/>less the largest score, to avoid overflow"]
    SM --> OUT["most likely class and its probability"]

    style L0 fill:#dbeafe,stroke:#3b82f6
    style L1 fill:#dcfce7,stroke:#22c55e
```

---

## 10. Backpropagation of One Batch

`modelAccumulateBatch()`, then `modelUpdateWeights()`.

<!-- image: backwardPass_Layer_i -->
```mermaid
flowchart TB
    A["batch of samples"] --> B["built-in letters only:<br/>flip 20% of the pixels"]
    B --> C["forward() of each layer<br/>each keeps what its backward() needs"]
    C --> E["softmax, then<br/>gradient of the scores = probabilities - target"]
    E --> F

    subgraph back["From last layer to first"]
        F["backward() of the layer<br/>adds to the gradients of its weights"] --> H["gradient of its input:<br/>what the layer before starts from"]
    end

    H --> M

    subgraph update["Update"]
        M["average over the batch"] --> N["scale down if the norm of<br/>the whole gradient is above 5"]
        N --> O["AdamW or SGD step, weight decay<br/>gradients back to 0"]
    end

    style back fill:#fdf4ff,stroke:#a855f7
    style update fill:#f0fdf4,stroke:#22c55e
```

---

## 11. Dataset Types

<!-- image: datasetTypes -->
```mermaid
flowchart LR
    subgraph s["Built-in letters (--static)"]
        direction TB
        S1["IO/MemoryDatasets.c"] --> S2["digits: 10 samples, 5x5<br/>alpha: 62 samples, 8x8"]
        S2 --> S3["no held-out fonts<br/>20% of pixels flipped in training"]
    end

    subgraph p["PNG letters (--data)"]
        direction TB
        P1["make dataset<br/>IO/images/"] --> P2["digits: 10 classes, 8x8<br/>alpha: 62 classes, 9,300 images, 16x16"]
        P2 --> P3["split by font:<br/>training, validation, test"]
    end

    subgraph l["Lines of text (--lines)"]
        direction TB
        L1["make fonts, make lines<br/>IO/lines/"] --> L2["480,000 lines, 24 rows, any width<br/>133 characters, English and Portuguese"]
        L2 --> L3["split by font:<br/>training, validation, test"]
    end

    s ~~~ p ~~~ l

    style s fill:#fef9c3,stroke:#eab308
    style p fill:#dbeafe,stroke:#3b82f6
    style l fill:#dcfce7,stroke:#22c55e
```
