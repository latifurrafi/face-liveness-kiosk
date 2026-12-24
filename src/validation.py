"""Error rates of every cue and fusion on the held-out training people, for the ablation table."""
import json

import joblib
import numpy as np

from src.common import RESULTS
from src.eval_pad import fuse
from src.pad import FUSION_FILE, SVM_FILE, VIEW_FILES, load_cnn
from src.train_pad import classic_features, eer, load_rows, predict, split_people


def main():
    _, val = split_people(load_rows("train"))
    live = np.array([r["type"] == 0 for r in val])
    cues = {v: predict(load_cnn("mps", f), val, "mps", view=v) for v, f in VIEW_FILES.items()}
    x, svm = classic_features(val), joblib.load(SVM_FILE)
    cues |= {k: svm[k].decision_function(x[k]) for k in ("lbp", "fft")}
    fusions = {"attempt 2": RESULTS / "second_run" / "pad_fusion.json", "final": FUSION_FILE}
    out = {k: eer(v, live) for k, v in cues.items()} | {k: eer(fuse(cues, json.loads(f.read_text())), live) for k, f in fusions.items()}
    (RESULTS / "validation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
