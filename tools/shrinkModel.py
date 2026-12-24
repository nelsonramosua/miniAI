#!/usr/bin/env python3
"""Makes the file of a line reader about four times smaller, with weights of 8 bits instead of 32.

    python3 tools/shrinkModel.py line_reader.bin --output small.bin

Each row of a matrix is rounded to 255 steps of its own. miniAI opens both kinds of file, and turns the weights
back into 32 bits when it does, so reading takes as long as before. Train with the large file. Needs numpy.
"""

import argparse
import struct

import numpy as np

HEADER = 5 * 4 + 256    # ModelHeader in headers/core/ModelInterface.h
LARGE, SMALL = 3, 4     # MODEL_FILE_VERSION and MODEL_FILE_SMALL
LINE_CONV, RESIDUAL = 6, 8    # LayerKind in headers/core/Layer.h


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        data = f.read()
    header = list(struct.unpack_from("<5i", data))
    assert header[1] == LARGE, "not a file with 32 bit weights"
    start = HEADER + 24 * header[4]
    specs = [struct.unpack_from("<6i", data, HEADER + 24 * i) for i in range(header[4])]
    weights, at, out = np.frombuffer(data, "<f4", offset=start), 0, []
    for kind, *a in specs:
        if kind not in (LINE_CONV, RESIDUAL):
            continue
        rows, cols = (a[2], a[0] * a[3] * a[4]) if kind == LINE_CONV else (a[0], a[0] * a[1])
        matrix = weights[at:at + rows * cols].reshape(rows, cols)
        scale = np.abs(matrix).max(1) / 127
        scale[scale == 0] = 1
        out += [scale.astype("<f4").tobytes(), np.round(matrix / scale[:, None]).astype("i1").tobytes()]
        at += rows * cols
        out.append(weights[at:at + rows].tobytes())    # what is added to each row stays as it is
        at += rows
    assert at == len(weights), "not a line reader"

    header[1] = SMALL
    small = struct.pack("<5i", *header) + data[20:start] + b"".join(out)
    with open(args.output, "wb") as f:
        f.write(small)
    print(f"{len(data)} bytes became {len(small)}, saved to {args.output}")


if __name__ == "__main__":
    main()
