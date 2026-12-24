"""Fetch one split of LCC-FASD (cross-dataset test only, never used for training)."""
import json
import pickle
import struct
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import requests

from src.common import DATA
from src.remote_zip import unpack

FOLDER = DATA / "lcc_fasd"
URL = "https://www.kaggle.com/api/v1/datasets/download/faber24/lcc-fasd"
TOTAL = 5196000412
local, lock, link = threading.local(), threading.Lock(), {}


def signed_link(old=None):
    with lock:
        if link.get("url") in (None, old):
            link["url"] = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=False, timeout=30).headers["Location"]
        return link["url"]


def get_range(start, length):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    url = signed_link()
    for attempt in range(6):
        try:
            r = local.session.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=90)
            if r.status_code == 206 and len(r.content) == length:
                return r.content
            error = f"HTTP {r.status_code}"
            if r.status_code in (400, 401, 403):  # the signed link expired
                url = signed_link(url)
        except requests.RequestException as problem:
            error = type(problem).__name__
        time.sleep(1.5 * 2 ** attempt)
    raise IOError(error)


def load_index():
    cache = FOLDER / "index.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    tail = get_range(TOTAL - 65536, 65536)
    at = tail.rfind(b"PK\x05\x06")
    size, offset = struct.unpack("<II", tail[at + 12:at + 20])
    if offset == 0xFFFFFFFF:
        at = tail.rfind(b"PK\x06\x06")
        size, offset = struct.unpack("<QQ", tail[at + 40:at + 56])
    blob, entries, p = get_range(offset, size), [], 0
    while blob[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", blob[p + 10:p + 12])[0]
        csize, usize, n, x, c = struct.unpack("<IIHHH", blob[p + 20:p + 34])
        header = struct.unpack("<I", blob[p + 42:p + 46])[0]
        name, extra, q = blob[p + 46:p + 46 + n].decode("utf-8", "replace"), blob[p + 46 + n:p + 46 + n + x], 0
        while q + 4 <= len(extra):
            tag, length = struct.unpack("<HH", extra[q:q + 4])
            if tag == 1:  # 64-bit values, stored only for the fields that overflowed, in this order
                big = iter(struct.unpack(f"<{length // 8}Q", extra[q + 4:q + 4 + length // 8 * 8]))
                usize = next(big) if usize == 0xFFFFFFFF else usize
                csize = next(big) if csize == 0xFFFFFFFF else csize
                header = next(big) if header == 0xFFFFFFFF else header
            q += 4 + length
        entries.append((name, header, csize, method, usize))
        p += 46 + n + x + c
    cache.write_bytes(pickle.dumps(entries))
    return entries


def fetch_block(split, block):
    base = block[0][1]
    blob, rows = get_range(base, min(block[-1][1] + block[-1][2] + 400, TOTAL) - base), []
    for e in block:
        image = cv2.imdecode(np.frombuffer(unpack(blob, base, e), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print("unreadable:", e[0], flush=True)
            continue
        kind, name = e[0].split("/")[-2:]
        h, w = image.shape[:2]
        r = min(1.0, 640 / max(h, w))  # the kiosk works at 640 pixels too
        if r < 1:
            image = cv2.resize(image, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        file = f"{split}/{kind}/{name.rsplit('.', 1)[0]}.jpg"
        cv2.imwrite(str(FOLDER / file), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"file": file, "live": kind == "real", "size": [w, h]})
    return rows, len(blob)


def main(split="evaluation", block_size=6_000_000, workers=4):
    groups = defaultdict(list)
    for e in load_index():
        if e[4]:
            groups["/".join(e[0].split("/")[1:-1])].append(e)
    for k, v in groups.items():
        print(k, len(v), "files", round(sum(e[2] for e in v) / 1e6), "MB", flush=True)
    log = FOLDER / f"{split}.jsonl"
    done = {json.loads(l)["file"] for l in open(log)} if log.exists() else set()
    blocks = []
    for kind in ("real", "spoof"):
        (FOLDER / split / kind).mkdir(parents=True, exist_ok=True)
        current = []
        for e in sorted(groups[f"LCC_FASD_{split}/{kind}"], key=lambda e: e[1]):
            if f"{split}/{kind}/{e[0].rsplit('/', 1)[1].rsplit('.', 1)[0]}.jpg" in done:
                continue
            if current and e[1] + e[2] - current[0][1] > block_size:
                blocks.append(current)
                current = []
            current.append(e)
        if current:
            blocks.append(current)
    blocks = [blocks[i] for i in np.random.default_rng(0).permutation(len(blocks))]
    start, size, images, failed = time.time(), 0, 0, 0
    with ThreadPoolExecutor(workers) as pool, open(log, "a") as out:
        for i, f in enumerate(as_completed([pool.submit(fetch_block, split, b) for b in blocks]), 1):
            try:
                rows, n = f.result()
                out.writelines(json.dumps(r) + "\n" for r in rows), out.flush()
                size, images = size + n, images + len(rows)
            except Exception as problem:
                failed += 1
                print("failed:", repr(problem)[:150], flush=True)
            if i % 10 == 0 or i == len(blocks):
                s = time.time() - start
                print(f"{time.strftime('%T')} block {i}/{len(blocks)} {images} images {size / 1e6:.0f} MB {size / 1e6 / s:.2f} MB/s failed {failed}", flush=True)
    print("finished", "with failures, run again" if failed else "cleanly", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
