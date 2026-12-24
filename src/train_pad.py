"""Train the liveness cues on CelebA-Spoof only. LCC-FASD and the CelebA-Spoof test people are never read here."""
import json
import sys
import time
import zlib

import cv2
import joblib
import numpy as np
import torch
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.common import RESULTS
from src.fetch_celeba_spoof import FOLDER
from src.pad import (FUSION_FILE, SVM_FILE, VIEW_FILES, VIEWS, build_cnn, face_crop, fft_features, lbp_features, load_cnn, to_input)

EPOCHS, BATCH, RATE = {"mobilenet_v3_small": 6, "efficientnet_b0": 3}, 64, 1e-3
PER_EPOCH = 40000
AREA = {"cnn": (1.15, 1.75), "wide": (1.6, 2.3)}  # random crop sizes in training


def people_in_both_lists():
    """The authors' official lists share three people. They are left out so that no test person is ever trained on."""
    train, test = ({name.split("/")[-3] for name in json.loads((FOLDER / f"{s}_label.json").read_text())} for s in ("train", "test"))
    return train & test


def load_rows(split):
    shared = people_in_both_lists()
    return [r for r in map(json.loads, open(FOLDER / "rows.jsonl")) if r["split"] == split and r["subject"] not in shared]


def split_people(rows):
    """Hold out one person in ten, by a fixed rule on the ID, to choose the fusion weights and the threshold."""
    held = lambda r: zlib.crc32(r["subject"].encode()) % 10 == 0
    return [r for r in rows if not held(r)], [r for r in rows if held(r)]


def augment(image, box, rng, view="cnn"):
    """Vary framing, colour, sharpness and compression so the CNN cannot lean on one camera's look."""
    crop = face_crop(image, box, scale=rng.uniform(*AREA[view]), dx=rng.uniform(-.06, .06), dy=rng.uniform(-.06, .06))
    if rng.random() < .5:
        crop = crop[:, ::-1].copy()
    if rng.random() < .3:
        matrix = cv2.getRotationMatrix2D((112, 112), rng.uniform(-12, 12), 1.1)
        crop = cv2.warpAffine(crop, matrix, (224, 224), borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < .4:  # lower resolution
        n = int(rng.integers(72, 200))
        crop = cv2.resize(cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_LINEAR)
    if rng.random() < .25:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(.4, 1.6))
    x = crop.astype(np.float32)
    if rng.random() < .8:
        x = x * rng.uniform(.65, 1.35)
        x = (x - x.mean()) * rng.uniform(.7, 1.3) + x.mean()
        x = x * rng.uniform(.88, 1.12, 3).astype(np.float32)
        gray = x.mean(axis=2, keepdims=True)
        x = gray + (x - gray) * rng.uniform(.6, 1.35)
    if rng.random() < .25:
        x = x + rng.normal(0, rng.uniform(1, 8), x.shape)
    crop = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < .5:
        crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])[1], cv2.IMREAD_COLOR)
    return crop


class Faces(Dataset):
    def __init__(self, rows, train, view="cnn"):
        self.rows, self.train, self.view = rows, train, view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cv2.setNumThreads(0)
        r = self.rows[i]
        image = cv2.imread(str(FOLDER / r["file"]))
        crop = augment(image, r["box"], np.random.default_rng(), self.view) if self.train else face_crop(image, r["box"], VIEWS[self.view])
        return torch.from_numpy(to_input(crop)), float(r["type"] == 0)


def groups(rows):
    """0 for live, otherwise attack type x 2, plus 1 for the 640x480 camera format, which is rare in training."""
    return np.array([0 if r["type"] == 0 else 2 * r["type"] + (sorted(r["size"]) == [480, 640]) for r in rows])


def weights(rows):
    """Half of every batch is live. The spoof half is shared equally by the ten attack types, and within a type by camera format."""
    group = groups(rows)
    n = np.bincount(group, minlength=22)
    formats = np.array([max(1, int(n[2 * (g // 2)] > 0) + int(n[2 * (g // 2) + 1] > 0)) for g in range(22)])
    types = sum(n[2 * k] + n[2 * k + 1] > 0 for k in range(1, 11))
    return np.array([.5 / n[0] if g == 0 else .5 / types / formats[g] / n[g] for g in group])


@torch.inference_mode()
def predict(net, rows, device, workers=6, view="cnn"):
    net.eval()
    return np.concatenate([net(x.to(device)).squeeze(1).float().cpu().numpy()
                           for x, _ in DataLoader(Faces(rows, False, view), 128, num_workers=workers)])


def train_cnn(fit, val, arch, view="cnn", seed=0, workers=6, log=print):
    epochs = EPOCHS[arch]
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = build_cnn(arch, pretrained=True).to(device)
    sampler = WeightedRandomSampler(weights(fit), min(PER_EPOCH, len(fit)) // BATCH * BATCH)
    loader = DataLoader(Faces(fit, True, view), BATCH, sampler=sampler, num_workers=workers, persistent_workers=True, drop_last=True)
    optimiser = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, RATE, total_steps=epochs * len(loader), pct_start=.15)
    start, history = time.monotonic(), []  # on macOS this clock stops while the computer sleeps
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for step, (x, y) in enumerate(loader):
            y = y.float().to(device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x.to(device)).squeeze(1), y * .9 + .05)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.detach()
            if step % 100 == 0:
                log(f"{time.strftime('%T')} epoch {epoch + 1} step {step}/{len(loader)} {time.monotonic() - start:.0f}s", flush=True)
        scores = predict(net, val, device, view=view)
        live = np.array([r["type"] == 0 for r in val])
        history.append({"loss": float(total) / len(loader), "eer": eer(scores, live), "minutes": (time.monotonic() - start) / 60})
        log(json.dumps(history[-1]), flush=True)
    return net, history, (time.monotonic() - start) / 3600


def eer(scores, live):
    cuts = np.unique(scores)
    fa = 1 - np.searchsorted(np.sort(scores[~live]), cuts) / (~live).sum()
    fr = np.searchsorted(np.sort(scores[live]), cuts) / live.sum()
    i = np.argmin(np.abs(fa - fr))
    return float((fa[i] + fr[i]) / 2)


def _pair(row):
    crop = face_crop(cv2.imread(str(FOLDER / row["file"])), row["box"])
    return lbp_features(crop), fft_features(crop)


def classic_features(rows):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as pool:
        pairs = list(pool.map(_pair, rows, chunksize=64))
    return {"lbp": np.stack([p[0] for p in pairs]), "fft": np.stack([p[1] for p in pairs])}


def train_classic(rows, limit=16000, seed=0):
    pick = np.random.default_rng(seed).choice(len(rows), min(limit, len(rows)), replace=False, p=weights(rows) / weights(rows).sum())
    rows = [rows[i] for i in pick]
    x, y = classic_features(rows), np.array([r["type"] == 0 for r in rows])
    return {
        "lbp": make_pipeline(Nystroem(gamma=2.0, n_components=1000, random_state=0), LinearSVC(C=1.0, max_iter=5000)).fit(x["lbp"], y),
        "fft": make_pipeline(StandardScaler(), Nystroem(gamma=.02, n_components=400, random_state=0), LinearSVC(C=1.0, max_iter=5000)).fit(x["fft"], y)}


def fit_fusion(cues, rows):
    """Score-level fusion (logistic regression) and one threshold, both from held-out training people."""
    x, y = np.stack(list(cues.values()), 1), np.array([r["type"] == 0 for r in rows])
    model = LogisticRegression(max_iter=1000).fit(x, y, sample_weight=weights(rows) * len(rows))
    score = model.predict_proba(x)[:, 1]
    kinds = groups(rows)
    # Balance security and convenience: the worst attack group and the live rejections should be equally rare.
    judged = [k for k in range(2, 22) if (kinds == k).sum() >= 30]
    worst = lambda t: max(max((score[kinds == k] >= t).mean() for k in judged), (score[y] < t).mean())
    cuts = np.unique(np.quantile(score, np.linspace(0, 1, 2001)))
    values = np.array([worst(t) for t in cuts])
    threshold = float(np.median(cuts[values <= values.min() + 1e-9]))
    return {"weights": dict(zip(cues, map(float, model.coef_[0]))), "bias": float(model.intercept_[0]),
            "threshold": threshold, "validation_worst_error": float(values.min())}


def main(what="all", view="cnn", arch="mobilenet_v3_small"):
    """classic, cnn (view cnn or wide) or fusion. "fusion" keeps the wide view only if it helps on held-out training people."""
    fit, val = split_people(load_rows("train"))
    assert not {r["subject"] for r in load_rows("train")} & {r["subject"] for r in load_rows("test")}
    print(f"fit {len(fit)} images, validation {len(val)} images, "
          f"{len({r['subject'] for r in fit})} + {len({r['subject'] for r in val})} people", flush=True)
    if what in ("all", "classic"):
        joblib.dump(train_classic(fit), SVM_FILE)
        print("classic cues trained", flush=True)
    for v in (VIEWS if what == "all" else [view] if what == "cnn" else []):
        net, history, hours = train_cnn(fit, val, arch, v)
        torch.save({"arch": arch, "weights": {k: x.cpu() for k, x in net.state_dict().items()}}, VIEW_FILES[v])
        (RESULTS / f"pad_training_{v}.json").write_text(json.dumps({"arch": arch, "view": v, "history": history, "gpu_hours": hours, "fit_images": len(fit),
            "val_images": len(val), "fit_people": len({r["subject"] for r in fit}), "val_people": len({r["subject"] for r in val}), "epochs": EPOCHS[arch]}, indent=1))
        print(f"cnn trained in {hours * 60:.1f} minutes", flush=True)
    if what in ("all", "fusion"):
        device = torch.device("mps")
        cues = {v: predict(load_cnn(device, f), val, device, view=v) for v, f in VIEW_FILES.items() if f.exists()}
        classic, x = joblib.load(SVM_FILE), classic_features(val)
        cues |= {k: classic[k].decision_function(x[k]) for k in ("lbp", "fft")}
        live, options = np.array([r["type"] == 0 for r in val]), {}
        for name, use in (("without the wide view", [k for k in cues if k != "wide"]), ("with the wide view", list(cues))):
            options[name] = fit_fusion({k: cues[k] for k in use}, val)
        # Decided on held-out training people only, never on a test set.
        best = min(reversed(options), key=lambda k: options[k]["validation_worst_error"])
        fusion = options[best] | {"validation_eer": {k: eer(v, live) for k, v in cues.items()}, "chosen": best,
                                  "options": {k: v["validation_worst_error"] for k, v in options.items()}}
        FUSION_FILE.write_text(json.dumps(fusion, indent=1))
        print(json.dumps(fusion, indent=1), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
