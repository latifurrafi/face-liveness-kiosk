"""LFW: detection, alignment ablation, View 2 verification, open-set identification, attribute slices."""
import json
import tarfile
import time

import cv2
import numpy as np

from src.common import DATA, RESULTS
from src.faces import ArcFace, SFace, YuNet, align, crop_only, most_central

LFW = DATA / "lfw"
CACHE = LFW / "features.npz"
SLICES = {"Eyeglasses": "Eyeglasses", "Hat": "Wearing Hat", "Harsh lighting": "Harsh Lighting"}


def images():
    """name -> BGR image, read straight from the archive so nothing is unpacked on disk."""
    with tarfile.open(LFW / "lfw.tgz") as archive:
        for item in archive:
            if item.isfile() and item.name.endswith(".jpg"):
                data = np.frombuffer(archive.extractfile(item).read(), np.uint8)
                yield item.name.rsplit("/", 1)[1][:-4], cv2.imdecode(data, cv2.IMREAD_COLOR)


def holds_centre(box, shape):
    x, y, w, h = box[:4]
    return x <= shape[1] / 2 <= x + w and y <= shape[0] / 2 <= y + h


def extract():
    """Detect every face, then embed it four ways: 2 models x with/without alignment."""
    yunet, models = YuNet(), {"arcface": ArcFace(), "sface": SFace()}
    names, stats = [], {d: {"found": 0, "extra": 0, "ms": []} for d in ("yunet",)}
    fallback, features = [], {f"{m}_{a}": [] for m in models for a in ("aligned", "crop")}
    batch = {"aligned": [], "crop": []}

    def flush():
        for m, net in models.items():
            for a in batch:
                if batch[a]:
                    features[f"{m}_{a}"].append(net(batch[a]))
        for a in batch:
            batch[a].clear()

    for i, (name, image) in enumerate(images()):
        for key, detector in (("yunet", yunet),):
            start = time.perf_counter()
            faces = detector(image)
            stats[key]["ms"].append(1000 * (time.perf_counter() - start))
            hit = any(holds_centre(f, image.shape) for f in faces)
            stats[key]["found"] += hit
            stats[key]["extra"] += len(faces) - hit
            if key == "yunet":
                found = faces
        face = most_central(found, image.shape)
        if face is None:  # keep every protocol pair: use LFW's fixed central region
            fallback.append(name)
            face = np.array([83, 78, 84, 100, *([0] * 10), 0], np.float32)
            batch["aligned"].append(crop_only(image, face))
        else:
            batch["aligned"].append(align(image, face))
        batch["crop"].append(crop_only(image, face))
        names.append(name)
        if len(batch["crop"]) == 32:
            flush()
        if i % 2000 == 0:
            print(i, flush=True)
    flush()
    n = len(names)
    detection = {k: {"rate": s["found"] / n, "extra_per_image": s["extra"] / n, "ms": float(np.median(s["ms"])), "images": n}
                 for k, s in stats.items()}
    np.savez(CACHE, names=np.array(names), detection=json.dumps(detection), fallback=np.array(fallback, dtype=str),
             **{k: np.concatenate(v).astype(np.float32) for k, v in features.items()})


def load_pairs():
    rows = [r.split("\t") for r in (LFW / "pairs.txt").read_text().splitlines()]
    pairs, same = [], []
    for r in rows[1:]:
        if len(r) == 3:
            pairs.append((f"{r[0]}_{int(r[1]):04d}", f"{r[0]}_{int(r[2]):04d}")), same.append(True)
        elif len(r) == 4:
            pairs.append((f"{r[0]}_{int(r[1]):04d}", f"{r[2]}_{int(r[3]):04d}")), same.append(False)
    assert len(pairs) == 6000 and sum(same) == 3000, (len(pairs), sum(same))
    return pairs, np.array(same), np.arange(6000) // 600


def best_threshold(scores, same):
    """Threshold with the highest accuracy, taken midway between neighbouring scores."""
    order = np.argsort(scores)
    s, y = scores[order], same[order]
    correct = np.concatenate([[y.sum()], y.sum() - np.cumsum(y) + np.cumsum(~y)])  # threshold just above item i
    cuts = np.concatenate([[s[0] - 1e-6], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-6]])
    return float(np.median(cuts[correct == correct.max()]))


def far_threshold(impostor, far=0.01):
    """Lowest threshold at which at most `far` of the impostor scores pass (score >= threshold)."""
    s = np.sort(impostor)[::-1]
    return float(np.nextafter(s[int(np.floor(far * len(s)))], np.inf))


def verification(scores, same, fold):
    """Every number for a fold uses a threshold chosen on the other nine folds."""
    accuracy, tar, far, cuts, cuts_far = [], [], [], [], []
    decision = np.zeros(len(scores), bool)
    for k in range(10):
        train, test = fold != k, fold == k
        cut = best_threshold(scores[train], same[train])
        strict = far_threshold(scores[train & ~same])
        decision[test] = scores[test] >= cut
        accuracy.append(float((decision[test] == same[test]).mean()))
        tar.append(float((scores[test & same] >= strict).mean()))
        far.append(float((scores[test & ~same] >= strict).mean()))
        cuts.append(cut), cuts_far.append(strict)
    return {"accuracy": float(np.mean(accuracy)), "accuracy_std": float(np.std(accuracy, ddof=1)),
            "tar_at_far1": float(np.mean(tar)), "far_measured": float(np.mean(far)),
            "tar_at_far1_pooled": float((scores[same] >= far_threshold(scores[~same])).mean()),
            "threshold": float(np.mean(cuts)), "threshold_far1": float(np.mean(cuts_far)), "folds": accuracy}, decision


def open_set(features, people, seeds=5, far=0.01):
    """Gallery: one image of everyone with 2+ images. Probes: their other images, plus everyone with one image.
    The threshold comes from one half of the unknown people and is applied to the other half."""
    ids, index, counts = np.unique(people, return_inverse=True, return_counts=True)
    unknown = np.where(counts[index] == 1)[0]
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        gallery = np.array([rng.choice(np.where(index == i)[0]) if seed else np.where(index == i)[0][0]
                            for i in np.where(counts >= 2)[0]])
        known = np.setdiff1d(np.where(counts[index] >= 2)[0], gallery)
        sims_known, sims_unknown = features[known] @ features[gallery].T, features[unknown] @ features[gallery].T
        right = index[gallery][sims_known.argmax(1)] == index[known]
        top, alarm = sims_known.max(1), sims_unknown.max(1)
        cut = far_threshold(alarm, far)
        shuffled = rng.permutation(len(unknown))
        half = shuffled[:len(unknown) // 2], shuffled[len(unknown) // 2:]
        crossed = [(far_threshold(alarm[a], far), b) for a, b in (half, half[::-1])]
        runs.append({"dir": float((right & (top >= cut)).mean()), "rank1": float(right.mean()), "threshold": cut,
                     "dir_crossval": float(np.mean([(right & (top >= t)).mean() for t, _ in crossed])),
                     "far_crossval": float(np.mean([(alarm[b] >= t).mean() for t, b in crossed]))})
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    return {**out, "gallery": len(gallery), "known_probes": len(known), "unknown_probes": len(unknown),
            "dir_min": min(r["dir"] for r in runs), "dir_max": max(r["dir"] for r in runs), "first_image_gallery": runs[0]}


def attributes():
    lines = (LFW / "lfw_attributes.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    header = next(l for l in lines if l.startswith("#") and "Eyeglasses" in l).lstrip("#").strip("\t ").split("\t")
    table = {}
    for line in lines:
        if line and not line.startswith("#"):
            cells = line.split("\t")
            table[f"{cells[0].replace(' ', '_')}_{int(cells[1]):04d}"] = dict(zip(header[2:], map(float, cells[2:])))
    return table


def slices(pairs, same, scores, decision, strict):
    table, out = attributes(), {}
    for label, column in SLICES.items():
        flag = np.array([-1 if a not in table or b not in table else int(table[a][column] > 0 or table[b][column] > 0)
                         for a, b in pairs])
        entry = {"no_label": int((flag < 0).sum())}
        for key, value in (("with", 1), ("without", 0)):
            m = flag == value
            entry[key] = {"pairs": int(m.sum()), "accuracy": float((decision[m] == same[m]).mean()),
                          "errors": int((decision[m] != same[m]).sum()),
                          "tar": float((scores[m & same] >= strict).mean()), "far": float((scores[m & ~same] >= strict).mean())}
        entry["gap_points"] = 100 * (entry["without"]["accuracy"] - entry["with"]["accuracy"])
        entry["tar_gap_points"] = 100 * (entry["without"]["tar"] - entry["with"]["tar"])
        out[label] = entry
    return out


def main():
    if not CACHE.exists():
        extract()
    data = np.load(CACHE)
    names = data["names"]
    row = {n: i for i, n in enumerate(names)}
    people = np.array([n.rsplit("_", 1)[0] for n in names])
    pairs, same, fold = load_pairs()
    a, b = np.array([row[p] for p, _ in pairs]), np.array([row[q] for _, q in pairs])
    out = {"images": len(names), "people": len(set(people)), "detection": json.loads(str(data["detection"])),
           "fallback_images": len(data["fallback"]), "verification": {}, "open_set": {}}
    for key in ("arcface_aligned", "arcface_crop", "sface_aligned", "sface_crop"):
        f = data[key]
        scores = (f[a] * f[b]).sum(1)
        out["verification"][key], decision = verification(scores, same, fold)
        out["open_set"][key] = open_set(f, people)
        if key == "arcface_aligned":
            out["slices"] = slices(pairs, same, scores, decision, out["verification"][key]["threshold_far1"])
            np.savez(RESULTS / "lfw_scores.npz", scores=scores, same=same, fold=fold)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "lfw.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
