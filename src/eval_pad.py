"""A3 and A4: score the liveness system on CelebA-Spoof test people and on LCC-FASD (never seen, no tuning)."""
import json
import sys

import cv2
import joblib
import numpy as np
import torch

from src.common import DATA, RESULTS
from src.faces import YuNet, largest
from src.fetch_celeba_spoof import FOLDER, TYPES
from src.pad import FUSION_FILE, SVM_FILE, VIEW_FILES, VIEWS, face_crop, fft_features, lbp_features, load_cnn, to_input
from src.train_pad import eer, load_rows

LCC = DATA / "lcc_fasd"


def lcc_face(row):
    image = cv2.imread(str(LCC / row["file"]))
    if not hasattr(lcc_face, "net"):
        lcc_face.net = YuNet()
    face = largest(lcc_face.net(image))
    if face is None:  # the pictures are already framed on the face, so use the whole one
        h, w = image.shape[:2]
        return image, (0, 0, w, h), False
    return image, face[:4], True


def _work(job):
    kind, row = job
    cv2.setNumThreads(1)
    image, box, found = lcc_face(row) if kind == "lcc" else (cv2.imread(str(FOLDER / row["file"])), row["box"], row["yunet"])
    crops = {k: face_crop(image, box, VIEWS[k]) for k in VIEWS}
    return {k: to_input(c) for k, c in crops.items()}, lbp_features(crops["cnn"]), fft_features(crops["cnn"]), found


@torch.inference_mode()
def cues(kind, rows):
    from concurrent.futures import ProcessPoolExecutor
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    nets = {k: load_cnn(device, f) for k, f in VIEW_FILES.items() if f.exists()}
    classic, out = joblib.load(SVM_FILE), {k: [] for k in (*nets, "lbp", "fft", "found")}
    with ProcessPoolExecutor(7) as pool:
        for i in range(0, len(rows), 1024):
            x, lbp, fft, found = zip(*pool.map(_work, [(kind, r) for r in rows[i:i + 1024]], chunksize=32))
            for k, net in nets.items():
                for j in range(0, len(x), 128):
                    out[k].append(net(torch.from_numpy(np.stack([v[k] for v in x[j:j + 128]])).to(device)).squeeze(1).float().cpu().numpy())
            out["lbp"].append(classic["lbp"].decision_function(np.stack(lbp)))
            out["fft"].append(classic["fft"].decision_function(np.stack(fft)))
            out["found"].append(np.array(found))
            print(kind, i + len(x), flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def fuse(c, fusion):
    return 1 / (1 + np.exp(-(fusion["bias"] + sum(w * c[k] for k, w in fusion["weights"].items()))))


def rates(score, live, cut):
    apcer, bpcer = float((score[~live] >= cut).mean()), float((score[live] < cut).mean())
    return {"apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2, "eer": eer(score, live)}


def interval(values, groups, seed=0, rounds=1000):
    """95% interval that resamples whole people, because pictures of one person are alike."""
    ids, index = np.unique(groups, return_inverse=True)
    hit, n = np.bincount(index, values), np.bincount(index)
    draws = np.random.default_rng(seed).integers(0, len(ids), (rounds, len(ids)))
    return [float(v) for v in np.percentile(hit[draws].sum(1) / n[draws].sum(1), [2.5, 97.5])]


def report_celeba(rows, c, fusion):
    score, kinds, cut = fuse(c, fusion), np.array([r["type"] for r in rows]), fusion["threshold"]
    live, people = kinds == 0, np.array([r["subject"] for r in rows])
    out = rates(score, live, cut) | {"images": len(rows), "live": int(live.sum()), "spoof": int((~live).sum()), "people": len(set(people)), "threshold": cut}
    out["apcer_interval"] = interval((score[~live] >= cut).astype(float), people[~live])
    out["bpcer_interval"] = interval((score[live] < cut).astype(float), people[live])
    out["per_type"] = {TYPES[k]: {"n": int((kinds == k).sum()), "apcer": float((score[kinds == k] >= cut).mean()),
                                  "interval": interval((score[kinds == k] >= cut).astype(float), people[kinds == k])}
                       for k in range(1, 11) if (kinds == k).any()}
    out["apcer_worst_type"] = max(v["apcer"] for v in out["per_type"].values())
    for field, names in (("light", ["Live", "Normal", "Strong", "Back", "Dark"]), ("place", ["Live", "Indoor", "Outdoor"])):
        value = np.array([r[field] for r in rows])
        out[f"per_{field}"] = {names[k]: {"n": int(((value == k) & ~live).sum()), "apcer": float((score[(value == k) & ~live] >= cut).mean())}
                               for k in range(1, len(names)) if ((value == k) & ~live).any()}
    out["cues"] = {k: {"eer": eer(c[k], live)} for k in ("cnn", "wide", "lbp", "fft") if k in c}
    return out


def report_lcc(rows, c, fusion):
    score, live = fuse(c, fusion), np.array([r["live"] for r in rows])
    out = rates(score, live, fusion["threshold"]) | {"images": len(rows), "live": int(live.sum()), "spoof": int((~live).sum()),
                                                     "face_found": float(c["found"].mean())}
    out["cues"] = {k: {"eer": eer(c[k], live)} for k in ("cnn", "wide", "lbp", "fft") if k in c}
    rng, hits = np.random.default_rng(0), []
    a, b = (score[~live] >= fusion["threshold"]), (score[live] < fusion["threshold"])
    for _ in range(1000):
        hits.append((rng.choice(a, len(a)).mean() + rng.choice(b, len(b)).mean()) / 2)
    out["acer_interval"] = [float(v) for v in np.percentile(hits, [2.5, 97.5])]
    return out


def main(which="both"):
    """celeba or lcc scores one set and saves it; report makes the tables from the saved scores; both does everything."""
    fusion, out = json.loads(FUSION_FILE.read_text()), {}
    sets = {"celeba": (load_rows("test"), report_celeba), "lcc": ([json.loads(l) for l in open(LCC / "evaluation.jsonl")], report_lcc)}
    for name, (rows, report) in sets.items():
        path = RESULTS / f"pad_{name}_scores.npz"
        if which in ("both", name):
            truth = {"kind": [r["type"] for r in rows]} if name == "celeba" else {"live": [r["live"] for r in rows]}
            np.savez(path, **cues(name, rows), **truth)
        if which not in ("both", "report"):
            continue
        saved = np.load(path)
        assert len(saved["cnn"]) == len(rows)
        out[name] = report(rows, saved, fusion)
    if which not in ("both", "report"):  # one half only, so that both can run at the same time
        return
    (RESULTS / "pad.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
