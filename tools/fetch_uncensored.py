#!/usr/bin/env python3
"""Build the folder for the uncensored model: fetch_uncensored.py MISTRAL_MODEL_DIR OUT_DIR

synthetic0x/NemoChonk-Nano-95B-A7B-Heretic differs from Mistral's model in 73 of its 60,861
weights. This downloads only those (0.8 GB, checked by SHA-256) into one file and links
everything else to the Mistral weights already on this machine. Stdlib only.
"""
import concurrent.futures
import hashlib
import itertools
import json
import os
import struct
import sys
import time
import urllib.request

REPO = "synthetic0x/NemoChonk-Nano-95B-A7B-Heretic"
REV = "10de1c683c072e9aa50965cd629faad8e1e76a1c"
EXTRA = "uncensored-changed-weights.safetensors"
SHA256 = "956e926d574ddc861f57ae13de3b291e19deca02d7af15cf27b81d0398d857b1"
INDEX = "consolidated.safetensors.index.json"

ATTENTION = [20, 21, 23, 25, 27, 29, 30, 32, 34, 36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56]
ATTENTION_SCALES = [21, 30, 39, 48]
EXPERTS = [21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54]
NAMES = ([f"layers.{i}.attention.wo.weight" for i in ATTENTION]
         + [f"layers.{i}.attention.wo.qscale_weight" for i in ATTENTION_SCALES]
         + [f"layers.{i}.{name}" for i in EXPERTS for name in
            ("shared_experts.w2.weight", "shared_experts.w2.qscale_weight", "routed_expert_up_proj.weight")])


def fetch(file, first, last):
    """Bytes first to last (inclusive) of one file in the repository."""
    request = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/{REV}/{file}",
                                     headers={"User-Agent": "python", "Range": f"bytes={first}-{last}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            if len(data) == last - first + 1:
                return data
        except OSError as e:
            print(f"fetch_uncensored.py: {e}, trying again", file=sys.stderr)
        time.sleep(2 * (attempt + 1))
    sys.exit(f"fetch_uncensored.py: could not download {file} from {REPO}")


def download(files, path):
    """Write the 73 weights to one safetensors file. files: weight name -> file it is in."""
    start, tensors = {}, {}
    for file in sorted({files[n] for n in NAMES}):
        size = struct.unpack("<Q", fetch(file, 0, 7))[0]
        start[file], tensors[file] = 8 + size, json.loads(fetch(file, 8, 7 + size))
    header, ranges, end = {}, [], 0
    for name in NAMES:
        file = files[name]
        info = tensors[file][name]
        a, b = info["data_offsets"]
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [end, end + b - a]}
        ranges.append((file, start[file] + a, start[file] + b - 1))
        end += b - a
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    digest = hashlib.sha256()
    with open(path + ".part", "wb") as out, concurrent.futures.ThreadPoolExecutor(8) as pool:
        for data in itertools.chain([struct.pack("<Q", len(raw)) + raw], pool.map(lambda r: fetch(*r), ranges)):
            out.write(data)
            digest.update(data)
    if digest.hexdigest() != SHA256:
        os.remove(path + ".part")
        sys.exit("fetch_uncensored.py: the download is damaged; run this again")
    os.replace(path + ".part", path)


def main(base, out):
    os.makedirs(out, exist_ok=True)
    with open(f"{base}/{INDEX}") as f:
        index = json.load(f)
    files = index["weight_map"]
    extra = f"{out}/{EXTRA}"
    if not os.path.exists(extra):
        print("fetch_uncensored.py: downloading the 73 changed weights (0.8 GB)", file=sys.stderr)
        download(files, extra)
    for name in os.listdir(base):  # link again every time, in case the Mistral weights moved
        if name.startswith(".") or name in (INDEX, "README.md"):
            continue
        link = f"{out}/{name}"
        if os.path.islink(link):
            os.remove(link)
        os.symlink(os.path.realpath(f"{base}/{name}"), link)
    files.update({name: EXTRA for name in NAMES})
    with open(f"{out}/{INDEX}.part", "w") as f:
        json.dump(index, f)
    os.replace(f"{out}/{INDEX}.part", f"{out}/{INDEX}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
