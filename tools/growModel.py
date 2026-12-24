#!/usr/bin/env python3
"""Makes a line reader larger without changing what it reads, to train it further from there.

    python3 tools/growModel.py line_reader.bin --output larger.bin
    ./miniAI train --lines IO/lines --resume --model larger.bin

Each filter that looks at the image is doubled, and what follows shares its weight unevenly between the two, so
that they learn different things from then on (Chen et al., Net2Net, 2016). A residual block that adds nothing yet
is put at the end. Needs numpy.
"""

import argparse
import struct

import numpy as np

HEADER = 5 * 4 + 256    # ModelHeader in headers/core/ModelInterface.h
RELU, LINE_CONV, LINE_POOL, RESIDUAL = 4, 6, 7, 8    # LayerKind in headers/core/Layer.h


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--output", required=True)
    parser.add_argument("--blocks", type=int, default=1, help="residual blocks to add (default: 1)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    with open(args.model, "rb") as f:
        data = f.read()
    header = list(struct.unpack_from("<5i", data))
    count = header[4]
    specs = [list(struct.unpack_from("<6i", data, HEADER + 24 * i)) for i in range(count)]
    weights, at = np.frombuffer(data, "<f4", offset=HEADER + 24 * count), 0
    layers = []
    for spec in specs:
        kind, a = spec[0], spec[1:]
        params = []
        if kind in (LINE_CONV, RESIDUAL):
            filters, size = (a[2], a[0] * a[3] * a[4]) if kind == LINE_CONV else (a[0], a[0] * a[1])
            for shape in ((filters, size), (filters,)):
                params.append(weights[at:at + int(np.prod(shape))].reshape(shape))
                at += params[-1].size
        layers.append((spec, params))
    assert at == len(weights), "not a line reader"

    # The convolutions before the one that covers the whole height are doubled
    convs = [i for i, (s, _) in enumerate(layers) if s[0] == LINE_CONV]
    last = next(i for i in convs if layers[i][0][4] == layers[i][0][2])
    for i in range(last + 1):
        spec, params = layers[i]
        if spec[0] == RELU:
            spec[1] *= 2
        elif spec[0] == LINE_POOL:
            spec[1] *= 2
        elif i > convs[0]:   # its input has twice the channels
            w = params[0].reshape(spec[3], spec[1], -1)
            share = rng.uniform(0.2, 0.8, w.shape).astype("f4")
            spec[1] *= 2
            params[0] = np.concatenate((w * share, w * (1 - share)), 1).reshape(spec[3], -1)
        if spec[0] == LINE_CONV and i < last:
            spec[3] *= 2
            params[:] = [np.concatenate((p, p)) for p in params]

    end = max(i for i, (s, _) in enumerate(layers) if s[0] == RESIDUAL)
    for _ in range(args.blocks):
        spec, params = layers[end]
        layers.insert(end + 1, (list(spec), [np.zeros_like(p) for p in params]))

    if len(layers) > 24:
        raise SystemExit(f"Error: {len(layers)} layers, but miniAI opens models of up to 24 (SEQ_MAX_LAYERS)")
    header[4] = len(layers)
    with open(args.output, "wb") as f:
        f.write(struct.pack("<5i", *header) + data[20:HEADER])
        for spec, _ in layers:
            f.write(struct.pack("<6i", *spec))
        for _, params in layers:
            for p in params:
                f.write(p.astype("<f4").tobytes())
    print(f"{len(weights)} weights became {sum(p.size for _, q in layers for p in q)}, saved to {args.output}")


if __name__ == "__main__":
    main()
