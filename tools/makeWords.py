#!/usr/bin/env python3
"""Make the list of English and Portuguese words that settles doubtful readings.

Usage:
    python3 tools/makeWords.py --output IO/models/words.txt
    python3 tools/makeWords.py --language pt --output pt.txt

miniAI uses words.txt if it is in the same folder as a line reader. English words come from
/usr/share/dict/words (on Debian and Ubuntu, the package wamerican). Portuguese words come from the LibreOffice
dictionary of the Natura project (Universidade do Minho), with all their endings. That dictionary has
its own licence (GPL, LGPL or MPL), so it is no part of miniAI and its MIT licence.

For another language, add its words to words.txt, one per line. The line reader knows only the letters
of English and Portuguese.
"""
import argparse
import hashlib
import os
import re
import urllib.request

import generateLines as lines

RULES_URL = lines.PORTUGUESE_URL.replace("pt_PT.dic", "pt_PT.aff")
RULES_SHA = "975a209fcc892cb382fa5f34a28c391a39668661ce373ae071287809c5fcae24"


def load_rules():
    """The endings and beginnings that each letter after a dictionary word allows."""
    request = urllib.request.Request(RULES_URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != RULES_SHA:
        raise SystemExit(f"Error: {RULES_URL} is not the expected file")
    rules = {}
    for line in data.decode("utf-8").splitlines():
        part = line.split()
        if len(part) < 5 or part[0] not in ("SFX", "PFX"):
            continue
        kind, flag, strip, add, condition = part[:5]
        strip, add = ("" if x == "0" else x.split("/")[0] for x in (strip, add))
        pattern = re.compile(condition + "$" if kind == "SFX" else "^" + condition)
        rules.setdefault(flag, []).append((kind, strip, add, pattern))
    return rules


def portuguese_words():
    lines.load_portuguese()   # downloads the dictionary if it is missing
    rules, words = load_rules(), set()
    with open(lines.PORTUGUESE, encoding="utf-8") as f:
        for line in f:
            word, _, flags = line.split("\t")[0].strip().partition("/")
            words.add(word)
            for flag in flags.split()[0] if flags.split() else "":
                for kind, strip, add, pattern in rules.get(flag, ()):
                    if not word or not pattern.search(word):
                        continue
                    if kind == "SFX" and word.endswith(strip):
                        words.add(word[:len(word) - len(strip)] + add)
                    elif kind == "PFX" and word.startswith(strip):
                        words.add(add + word[len(strip):])
    return words


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="IO/models/words.txt")
    parser.add_argument("--language", choices=("all", "en", "pt"), default="all")
    args = parser.parse_args()
    words = portuguese_words() if args.language != "en" else set()
    if args.language != "pt":
        with open(lines.DICTIONARY, encoding="utf-8") as f:
            words |= {w.strip() for w in f}
    known = set(lines.CHARACTERS)
    words = sorted({w.lower() for w in words if w.isalpha() and 3 < len(w) <= 22 and set(w) <= known})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    print(f"Wrote {len(words)} words to {args.output}")


if __name__ == "__main__":
    main()
