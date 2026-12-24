"""F1: classical (Haar) against deep (YuNet) face detection, on LFW and on whole CelebA-Spoof test images."""
import json
import sys
import time

import cv2
import numpy as np

from src.common import DATA, RESULTS
from src.faces import Haar, YuNet
from src.fetch_celeba_spoof import iou


def bench(items, judge):
    """judge(face box, reference) -> True when the detection is the labelled face."""
    cv2.setNumThreads(4)
    detectors, out = {"yunet": YuNet(), "haar": Haar()}, {}
    tally = {k: {"found": 0, "extra": 0, "ms": []} for k in detectors}
    for image, reference in items:
        for key, detector in detectors.items():
            start = time.perf_counter()
            faces = detector(image)
            tally[key]["ms"].append(1000 * (time.perf_counter() - start))
            hits = [judge(f, reference) for f in faces]
            tally[key]["found"] += any(hits)
            tally[key]["extra"] += len(hits) - any(hits)
    for key, t in tally.items():
        n = len(t["ms"])
        out[key] = {"images": n, "rate": t["found"] / n, "extra_per_image": t["extra"] / n, "ms": float(np.median(t["ms"]))}
    return out


def lfw_items(step):
    from src.lfw import images
    for i, (_, image) in enumerate(images()):
        if i % step == 0:
            yield image, (image.shape[1] / 2, image.shape[0] / 2)


def spoof_items():
    folder = DATA / "celeba_spoof"
    for line in open(folder / "rows.jsonl"):
        row = json.loads(line)
        if "whole_box" in row:
            yield cv2.imread(str(folder / "whole" / row["file"].split("/")[1])), row["whole_box"]


def main(which="lfw", step=1):
    path = RESULTS / "detection.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    if which == "lfw":  # LFW pictures are centred on the labelled face
        out["LFW"] = bench(lfw_items(int(step)), lambda f, c: f[0] <= c[0] <= f[0] + f[2] and f[1] <= c[1] <= f[1] + f[3])
    else:
        out["CelebA-Spoof"] = bench(spoof_items(), lambda f, box: iou(f, box) >= 0.4)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
