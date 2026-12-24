"""Error analysis: which LFW pairs are judged wrongly, and what the accepted spoofs have in common. Uses saved scores only."""
import json
from collections import Counter

import numpy as np

from src.common import RESULTS
from src.eval_pad import LCC, fuse
from src.fetch_celeba_spoof import TYPES
from src.lfw import load_pairs, verification
from src.pad import FUSION_FILE
from src.train_pad import load_rows


def main():
    z = np.load(RESULTS / "lfw_scores.npz")
    _, decision = verification(z["scores"], z["same"], z["fold"])
    pairs, _, _ = load_pairs()
    out = {"lfw": [{"pair": list(pairs[i]), "same": bool(z["same"][i]), "score": float(z["scores"][i]), "fold": int(z["fold"][i])}
                   for i in np.flatnonzero(decision != z["same"])]}

    fusion, rows, c = json.loads(FUSION_FILE.read_text()), load_rows("test"), np.load(RESULTS / "pad_celeba_scores.npz")
    score, spoof = fuse(c, fusion), np.array([r["type"] > 0 for r in rows])
    kind, person = np.array([r["type"] for r in rows]), np.array([r["subject"] for r in rows])
    rare = np.array([sorted(r["size"]) == [480, 640] for r in rows])
    passed = spoof & (score >= fusion["threshold"])
    by_person = Counter(person[passed])
    worst = [n for _, n in by_person.most_common()]
    out["celeba"] = {
        "accepted": int(passed.sum()), "accepted_rare": int((passed & rare).sum()),
        "apcer_rare": float(passed[spoof & rare].mean()), "apcer_other": float(passed[spoof & ~rare].mean()),
        "per_type": {TYPES[k]: {"n_rare": int((rare & (kind == k)).sum()), "accepted_rare": int((passed & rare & (kind == k)).sum()),
                                "n_other": int((~rare & (kind == k)).sum()), "accepted_other": int((passed & ~rare & (kind == k)).sum())} for k in range(1, 11)},
        "people_with_spoofs": len(set(person[spoof])), "people_with_an_accepted_spoof": len(by_person),
        "people_for_half": int(np.searchsorted(np.cumsum(worst), passed.sum() / 2) + 1),
        "only_wide_rejects": int((passed & (c["wide"] < 0)).sum()), "only_face_rejects": int((passed & (c["cnn"] < 0)).sum()),
        "both_networks_say_live": int((passed & (c["wide"] > 0) & (c["cnn"] > 0)).sum()),
        "live_rejected": int((~spoof & (score < fusion["threshold"])).sum())}

    lcc, l = [json.loads(line) for line in open(LCC / "evaluation.jsonl")], np.load(RESULTS / "pad_lcc_scores.npz")
    score, live = fuse(l, fusion), np.array([r["live"] for r in lcc])
    out["lcc"] = {"spoofs_accepted": int((~live & (score >= fusion["threshold"])).sum()), "live_rejected": int((live & (score < fusion["threshold"])).sum()),
                  "no_face_found": int((~l["found"]).sum())}
    (RESULTS / "errors.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
