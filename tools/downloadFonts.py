#!/usr/bin/env python3
"""Download the free fonts used to render training images.

tools/googleFonts.tsv lists them: split, category, path in github.com/google/fonts and SHA-256, all
at one commit, so everyone gets the same files. They are saved in IO/fonts/ as <split>-<Font>.ttf
and are not tracked in git. Icon fonts, listed by address, go to IO/fonts/icons/. Their licences (OFL, Apache, UFL, MIT) allow this use.

    python3 tools/downloadFonts.py
"""
import concurrent.futures
import hashlib
import os
import sys
import urllib.parse
import urllib.request

LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "googleFonts.tsv")
FONT_DIR = "IO/fonts"
URL = "https://raw.githubusercontent.com/google/fonts/{commit}/{path}"


def read_list(path=LIST):
    """Returns (commit, [(split, category, path, sha256)])."""
    commit, rows = None, []
    with open(path) as f:
        for line in f:
            if line.startswith("# commit "):
                commit = line.split()[2]
            elif line.strip() and not line.startswith("#"):
                rows.append(tuple(line.rstrip("\n").split("\t")))
    return commit, rows


def local_name(split, path):
    """Roboto[wdth,wght].ttf in the training split -> train-Roboto.ttf"""
    if path.startswith("https://"):
        return f"icons/{split}-{os.path.basename(path)}"
    stem = os.path.basename(path).rsplit(".", 1)[0].split("[")[0]
    return f"{split}-{stem}.ttf"


def fetch(commit, path):
    url = path if path.startswith("https://") else URL.format(commit=commit, path=urllib.parse.quote(path))
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def install(commit, row):
    split, _, path, sha = row
    target = os.path.join(FONT_DIR, local_name(split, path))
    if os.path.exists(target):
        with open(target, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() == sha:
                return "kept"
    data = fetch(commit, path)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"{path}: checksum does not match {LIST}")
    with open(target + ".part", "wb") as f:
        f.write(data)
    os.replace(target + ".part", target)
    return "downloaded"


def main():
    commit, rows = read_list()
    os.makedirs(os.path.join(FONT_DIR, "icons"), exist_ok=True)
    counts, failed = {}, 0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs = {pool.submit(install, commit, row): row for row in rows}
        for job in concurrent.futures.as_completed(jobs):
            try:
                result = job.result()
                counts[result] = counts.get(result, 0) + 1
            except (OSError, ValueError) as e:
                failed += 1
                print(f"Error: {jobs[job][2]}: {e}", file=sys.stderr)
    print(f"Fonts in {FONT_DIR}: " + ", ".join(f"{n} {what}" for what, n in sorted(counts.items())))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
