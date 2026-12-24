"""Fetch a subject-disjoint subset of CelebA-Spoof and keep only face crops.

People follow the official intra-dataset lists, so no test person is ever in training.
Randomly chosen 8 MB blocks of the archive are downloaded and every image inside them is kept,
which needs few requests. Stopping early still leaves a random sample.

Source: the authors' Google Drive was over its download quota on 24 December 2026, so the images
come from a public Kaggle copy. The labels are the authors' own, and every file name and size in
the copy was compared with the index of the official archive (results/celeba_spoof_source_check.json).
"""
import json
import sys
import threading
import time

import cv2
import numpy as np

from src.common import DATA
from src.faces import YuNet
from src.kaggle_zip import KaggleZip
from src.remote_zip import FOLDER, load_index, unpack

TYPES = ["Live", "Photo", "Poster", "A4", "Face mask", "Upper body mask", "Region mask", "PC", "Pad", "Phone", "3D mask"]
WANT = {"train": 62000, "test": 10300}  # the brief asks for at least 30,000 and 10,000
BLOCK = 8_000_000
LARGE_BLOCKS = 130
COPY = KaggleZip("attentionlayer241/celeba-spoof-for-face-antispoofing", FOLDER / "kaggle_index.pkl")
CONTEXT, STORE = 2.2, 320   # crop side as a multiple of the face box, and the largest size stored
local, lock = threading.local(), threading.Lock()


def trusted_index():
    """The copy's index, limited to files whose name and size match the official archive."""
    official = {e[0]: e[4] for e in load_index()}
    entries = ((e[0].removeprefix("CelebA_Spoof_/"), *e[1:]) for e in COPY.index())
    return {e[0]: e for e in entries if e[4] and official.get(e[0]) == e[4]}


def all_blocks(split, index):
    """Every 8 MB block of consecutive files, in random order."""
    entries = sorted((e for e in index.values() if e[0].startswith(f"CelebA_Spoof/Data/{split}/") and e[4]), key=lambda e: e[1])
    blocks, current = [], []
    for e in entries:
        if current and e[1] + e[2] + 200 - current[0][1] > BLOCK:
            blocks.append(current)
            current = []
        current.append(e)
    count = lambda block: sum(e[0].endswith(("jpg", "png")) for e in block)
    mixed = lambda some: [some[i] for i in np.random.default_rng(0).permutation(len(some))]
    if split == "test":  # never filtered
        return mixed(blocks)
    # Blocks holding very large files (sharp photos of computer screens) give few images each, so a
    # purely random download would take far longer. A fixed number of them goes first.
    return mixed([b for b in blocks if count(b) < 60])[:LARGE_BLOCKS] + mixed([b for b in blocks if count(b) >= 60])


def context_crop(image, box):
    """Square window around the face, kept inside the picture, plus the face box inside that window."""
    h, w = image.shape[:2]
    side = int(min(max(box[2], box[3]) * CONTEXT, h, w))
    x0 = int(np.clip(box[0] + box[2] / 2 - side / 2, 0, w - side))
    y0 = int(np.clip(box[1] + box[3] / 2 - side / 2, 0, h - side))
    crop = image[y0:y0 + side, x0:x0 + side]
    scale = min(1.0, STORE / side)
    if scale < 1:
        crop = cv2.resize(crop, (STORE, STORE), interpolation=cv2.INTER_AREA)
    return crop, [float(v) for v in ((box[0] - x0) * scale, (box[1] - y0) * scale, box[2] * scale, box[3] * scale)]


def fetch_block(split, labels, block):
    base = block[0][1]
    blob = COPY.read(base, block[-1][1] + block[-1][2] + 200 - base)
    inside, rows = {e[0]: e for e in block}, []
    for e in block:
        note = inside.get(e[0].rsplit(".", 1)[0] + "_BB.txt")
        value = labels.get(e[0].removeprefix("CelebA_Spoof/"))
        if e[0].endswith(("jpg", "png")) and note and value:
            try:
                rows.append(keep(split, e[0], value, unpack(blob, base, e), unpack(blob, base, note)))
            except (IOError, ValueError, cv2.error) as problem:
                print("skipped", e[0], repr(problem)[:100], flush=True)
    return rows, len(blob)


def keep(split, name, value, data, box_text):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError("unreadable image")
    h, w = image.shape[:2]
    bx, by, bw, bh = [float(v) for v in box_text.split()[:4]]
    given = np.array([bx * w / 224, by * h / 224, bw * w / 224, bh * h / 224])  # boxes are stored on a 224x224 scale
    if not hasattr(local, "yunet"):
        local.yunet = YuNet()
    faces = local.yunet(image)
    # The kiosk will use YuNet boxes, so training does too. Fall back to the supplied box.
    match = max(faces, key=lambda f: iou(f, given), default=None)
    found = match is not None and iou(match, given) > 0.3
    crop, box = context_crop(image, match[:4] if found else given)
    stem = f"{split}/{value[40]:02d}_{name.split('/')[-3]}_{name.rsplit('/', 1)[1].rsplit('.', 1)[0]}.jpg"
    cv2.imwrite(str(FOLDER / stem), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    row = {"file": stem, "split": split, "subject": name.split("/")[-3], "type": value[40], "light": value[41], "place": value[42],
           "box": box, "yunet": bool(found), "size": [w, h]}
    if split == "test" and hash_pick(stem):  # sample kept whole for the detector comparison
        r = min(1.0, 640 / max(h, w))
        cv2.imwrite(str(FOLDER / "whole" / stem.split("/")[1]), cv2.resize(image, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        row["whole_box"] = (given * r).tolist()
    return row


def hash_pick(text, share=0.2):
    import zlib
    return zlib.crc32(text.encode()) % 1000 < 1000 * share


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def rare_format_blocks(index, seen):
    """Blocks with every image of the training people whose spoofs use the rare 640x480 format (see find_formats.py)."""
    sizes = json.loads((FOLDER / "formats.json").read_text())
    people = {s for s, v in sizes.items() if v and sorted(v) == [480, 640]}
    entries = sorted((e for e in index.values() if e[0].startswith("CelebA_Spoof/Data/train/") and e[0].split("/")[3] in people
                      and e[0].rsplit("/", 1)[1].split(".")[0].split("_")[0] not in seen), key=lambda e: e[1])
    blocks = []
    for e in entries:
        if blocks and e[1] - blocks[-1][-1][1] - blocks[-1][-1][2] < 5000 and e[1] + e[2] - blocks[-1][0][1] < BLOCK:
            blocks[-1].append(e)
        else:
            blocks.append([e])
    return blocks


def main(splits, workers=5):
    index = trusted_index()
    for d in ("train", "test", "whole"):
        (FOLDER / d).mkdir(exist_ok=True)
    log, finished = FOLDER / "rows.jsonl", FOLDER / "blocks.txt"
    done = set(finished.read_text().split()) if finished.exists() else set()
    have = {s: 0 for s in splits}
    if log.exists():
        for line in open(log):
            split = json.loads(line)["split"]
            have[split] = have.get(split, 0) + 1
    if splits == ["rare"]:
        seen = {json.loads(l)["file"].rsplit("_", 1)[1][:-4] for l in open(log) if '"train/' in l}
        splits, WANT["train"] = ["train"], 10 ** 9
        waiting = {"train": rare_format_blocks(index, seen)}
    else:
        waiting = {s: [b for b in all_blocks(s, index) if str(b[0][1]) not in done] for s in splits}
    labels = {s: json.loads((FOLDER / f"{s}_label.json").read_text()) for s in splits}
    state, start = {"bytes": 0, "blocks": 0, "failed": 0}, time.time()

    def work():
        while True:
            with lock:  # training images first, because training can start while the test images arrive
                split = next((s for s in splits if have[s] < WANT[s] and waiting[s]), None)
                if split is None:
                    return
                block = waiting[split].pop(0)
            try:
                rows, n = fetch_block(split, labels[split], block)
            except IOError as problem:
                with lock:
                    state["failed"] += 1
                print("failed:", problem, flush=True)
                continue
            with lock:
                with open(log, "a") as out, open(finished, "a") as mark:
                    out.writelines(json.dumps(r) + "\n" for r in rows)
                    mark.write(f"{block[0][1]}\n")
                have[split] += len(rows)
                state["bytes"] += n
                state["blocks"] += 1
                if state["blocks"] % 20 == 0:
                    s = time.time() - start
                    print(f"{time.strftime('%T')} {have} {state['bytes'] / 1e6:.0f} MB {state['bytes'] / 1e6 / s:.2f} MB/s, failed {state['failed']}", flush=True)

    threads = [threading.Thread(target=work) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("finished", have, flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(","))
