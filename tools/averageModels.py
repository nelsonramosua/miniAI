#!/usr/bin/env python3
"""Average the weights of two models of the same kind, the second one trained further from the first.

The average often keeps what each does best:
    python3 tools/averageModels.py before.bin after.bin --share 0.75 --output line_reader.bin
"""
import argparse
import array
import struct
import sys

HEADER = 5 * 4 + 256    # ModelHeader in headers/core/ModelInterface.h: five integers and the character map


def read(path, spec_size):
    with open(path, "rb") as f:
        data = f.read()
    layers = struct.unpack_from("<i", data, 16)[0]
    start = HEADER + layers * spec_size
    weights = array.array("f")
    weights.frombytes(data[start:])
    return data[:start], weights


def main():
    parser = argparse.ArgumentParser(description="Average the weights of two models")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--share", type=float, default=0.75, help="weight of the second model, 0 to 1 (default: 0.75)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    spec_size = 6 * 4   # LayerSpec in headers/core/Layer.h
    head, before = read(args.before, spec_size)
    other, after = read(args.after, spec_size)
    if head != other or len(before) != len(after):
        sys.exit("Error: the models have different layers or characters")
    mixed = array.array("f", (a + args.share * (b - a) for a, b in zip(before, after)))
    with open(args.output, "wb") as f:
        f.write(head + mixed.tobytes())
    print(f"{len(mixed)} weights saved to {args.output}")


if __name__ == "__main__":
    main()
