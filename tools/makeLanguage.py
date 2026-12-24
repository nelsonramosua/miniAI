#!/usr/bin/env python3
"""Make the language model that helps the line reader choose between readings that look alike.

    python3 tools/makeLanguage.py --output IO/models/language.bin

It holds how likely each character is after the five before it, in small letters and with every digit
as 0, counted in the beginning of Wikipedia and in sentences from Tatoeba (English and Portuguese,
120 MB downloaded once to IO/text) and in the modules that come with Python. Wikipedia is under
CC BY-SA 4.0 and Tatoeba under CC BY 2.0. Both change, so the result differs a little over time.

Format: "LANG", order and size (int32), then `size` entries of 4 bytes: 2 of the key's hash (0 is
empty), minus the log probability and minus the log weight of shorter contexts, both in 1/16.
src/core/Language.c reads it.
"""
import argparse
import bz2
import glob
import html
import os
import re
import struct
import urllib.request

import numpy as np

import generateLines as lines

ORDER = 6
KEPT = (1, 1, 2, 5, 12, 25)    # times a sequence of 1, 2, ... characters must appear
TEXT_DIR = "IO/text"
WIKIPEDIA = {"en": "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream1.xml-p1p41242.bz2",
             "pt": "https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles-multistream.xml.bz2"}
TATOEBA = {"en": "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2",
           "pt": "https://downloads.tatoeba.org/exports/per_language/por/por_sentences.tsv.bz2"}
WIKIPEDIA_BYTES = 40 << 20      # of each language, compressed
SENTENCES = 400000
MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)


def download(url, most=None):
    headers = {"User-Agent": "python-urllib"}
    if most:
        headers["Range"] = f"bytes=0-{most - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        return response.read()


def paragraphs(text):
    """The plain paragraphs of an article."""
    text = html.unescape(html.unescape(text))
    text = re.sub(r"<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>|<math.*?</math>|<gallery.*?</gallery>|\{\|.*?\|\}", "", text, flags=re.S)
    for _ in range(5):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:File|Image|Ficheiro|Imagem|Arquivo|Category|Categoria)[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", text)
    text = re.sub(r"'{2,}|<[^>]*>|^[*#:;|!=]+.*$|\{[^}]*\}|__\w+__", "", text, flags=re.M)
    return [line.strip() for line in text.split("\n") if len(line.strip()) > 40 and not re.search(r"[|{}\[\]]", line)]


def collect(language):
    """Downloads the text of a language to a file, once."""
    path = os.path.join(TEXT_DIR, f"{language}.txt")
    if os.path.exists(path):
        return path
    data, parts = download(WIKIPEDIA[language], WIKIPEDIA_BYTES), []
    while data:   # the dump is many small bz2 files in a row, the last one cut short
        stream = bz2.BZ2Decompressor()
        parts.append(stream.decompress(data))
        data = stream.unused_data
    dump = b"".join(parts).decode("utf-8", "ignore")
    sentences = bz2.decompress(download(TATOEBA[language])).decode("utf-8").splitlines()[:SENTENCES]
    os.makedirs(TEXT_DIR, exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        for article in re.finditer(r"<ns>0</ns>.*?<text[^>]*>(.*?)</text>", dump, re.S):
            f.writelines(line + "\n" for line in paragraphs(article[1]))
        f.writelines(line.split("\t")[2] + "\n" for line in sentences)
    os.replace(path + ".part", path)
    return path


def read(path, most):
    with open(path, encoding="utf-8") as f:
        f.seek(0, 2)
        step = max(1, f.tell() // (most * 1000000))
        f.seek(0)
        return "".join(line for i, line in enumerate(f) if i % step == 0)[:most * 1000000]


def encode(text):
    """Bytes of cp1252: small letters, 0 for digits, and a space for line ends and unknown characters."""
    for shown, plain in zip("“”‘’–…·", ('"', '"', "'", "'", "-", "...", "•")):
        text = text.replace(shown, plain)
    data = np.frombuffer(text.encode("cp1252", "replace"), np.uint8)
    table = np.full(256, ord(" "), np.uint8)
    for c in lines.CHARACTERS:
        table[c.encode("cp1252")[0]] = ord("0") if c.isdigit() else c.lower().encode("cp1252")[0]
    data = table[data]
    space = data == ord(" ")
    return data[~(space & np.roll(space, 1))]


def count(data):
    """For each length, the sequences (packed in 64 bits) and how often they appear."""
    keys, out = np.zeros(len(data), np.uint64), []
    for n in range(1, ORDER + 1):
        keys = (keys[:-1] if n > 1 else keys) << np.uint64(8) | data[n - 1:].astype(np.uint64)
        out.append(np.unique(keys, return_counts=True))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--millions", type=int, default=30, help="characters to use of each language, in millions (needs 3 GB of memory for 30)")
    parser.add_argument("--output", default="IO/models/language.bin")
    args = parser.parse_args()

    parts = [encode(read(collect(language), args.millions)) for language in ("en", "pt")]
    code = []
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            code.append(f.read())
    parts.append(encode("".join(code)))
    data = np.concatenate(parts)
    counts = count(data)

    kept_keys, kept_logs, weights = [], [], {}
    shorter_keys, shorter_p = None, None
    for n, (keys, times) in enumerate(counts, 1):
        # Witten and Bell: a context seen with many different characters says less
        context = keys >> np.uint64(8)
        starts = np.flatnonzero(np.r_[True, context[1:] != context[:-1]])
        total, kinds = np.add.reduceat(times, starts), np.diff(np.r_[starts, len(keys)])
        group = np.repeat(np.arange(len(starts)), kinds)
        if n == 1:
            lower = np.full(len(keys), 1 / 130)
        else:
            lower = shorter_p[np.searchsorted(shorter_keys, keys & np.uint64((1 << 8 * (n - 1)) - 1))]
        p = (times + kinds[group] * lower) / (total + kinds)[group]
        keep = times >= KEPT[n - 1]
        if n > 1:
            rest = np.maximum(1 - np.add.reduceat(p * keep, starts), 1e-4)
            rest /= np.maximum(1 - np.add.reduceat(lower * keep, starts), 1e-4)
            used = np.add.reduceat(keep.astype(int), starts) > 0
            weights.update(zip(context[starts][used].tolist(), np.log(rest[used]).tolist()))
        kept_keys.append(keys[keep])
        kept_logs.append(np.log(p[keep]))
        shorter_keys, shorter_p = keys, p
        print(f"{n} characters: {keep.sum()} of {len(keys)} sequences kept")

    keys, logs = np.concatenate(kept_keys), np.concatenate(kept_logs)
    size = 1
    while size < len(keys) * 1.15:
        size *= 2
    table = np.zeros(size, [("mark", "<u2"), ("log", "u1"), ("rest", "u1")])
    with np.errstate(over="ignore"):
        hashes = keys * MULTIPLIER
        hashes ^= hashes >> np.uint64(29)
        hashes *= MULTIPLIER
    marks, rests = table["mark"], np.array([weights.get(k, 0.0) for k in keys.tolist()])
    byte = lambda logs: np.clip(np.round(-logs * 16), 0, 255).astype(np.uint8)
    for h, log, rest in zip(hashes.tolist(), byte(logs).tolist(), byte(rests).tolist()):
        slot = h & (size - 1)
        while marks[slot]:
            slot = (slot + 1) & (size - 1)
        table[slot] = ((h >> 48) or 1, log, rest)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(b"LANG" + struct.pack("<ii", ORDER, size) + table.tobytes())
    print(f"Wrote {len(keys)} sequences to {args.output}, {os.path.getsize(args.output) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
