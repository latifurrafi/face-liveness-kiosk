"""Rehearse the viva change: enrol two LFW people on the spot, then show their other photos, strangers and unseen spoofs.

  python -m src.rehearse_viva          20 rounds with different people each time
"""
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.common import DATA, RESULTS
from src.kiosk import Kiosk
from src.lfw import images


def main(rounds=20):
    rng = np.random.default_rng(7)
    names = [n for n in np.load(DATA / "lfw" / "features.npz")["names"]]
    people = defaultdict(list)
    for n in names:
        people[n.rsplit("_", 1)[0]].append(n)
    several = [p for p in people if 3 <= len(people[p]) <= 30]
    alone = [p for p in people if len(people[p]) == 1]
    plan = [(rng.choice(several, 2, replace=False), rng.choice(alone, 5, replace=False)) for _ in range(rounds)]
    need = {n for pair, strangers in plan for p in [*pair, *strangers] for n in people[p][:4]}
    pictures = {n: image for n, image in images() if n in need}
    spoofs = [DATA / "lcc_fasd" / json.loads(l)["file"] for l in open(DATA / "lcc_fasd" / "evaluation.jsonl") if not json.loads(l)["live"]]
    masks = [DATA / "celeba_spoof" / "whole" / json.loads(l)["file"].split("/")[1] for l in open(DATA / "celeba_spoof" / "rows.jsonl")
             if '"whole_box"' in l and json.loads(l)["type"] > 0]
    tally = {k: Counter() for k in ("enrolled people, other photos", "people who are not enrolled", "LCC-FASD spoofs", "CelebA-Spoof test spoofs")}
    names_right = Counter()
    with tempfile.TemporaryDirectory() as folder:
        kiosk = Kiosk(Path(folder))
        for pair, strangers in plan:
            kiosk.people = {}
            for p in pair:
                kiosk.enrol(p, pictures[people[p][0]])
            for p in pair:
                for n in people[p][1:4]:
                    r = kiosk.check(pictures[n])
                    tally["enrolled people, other photos"][r["event"]] += 1
                    names_right[r["person"] == p] += 1
            for p in strangers:
                r = kiosk.check(pictures[people[p][0]])
                tally["people who are not enrolled"][r["event"]] += 1
                names_right["false match"] += r["person"] is not None
            for group, key in ((spoofs, "LCC-FASD spoofs"), (masks, "CelebA-Spoof test spoofs")):
                for path in rng.choice(group, 10, replace=False):
                    tally[key][kiosk.check(cv2.imread(str(path)))["event"]] += 1
    out = {"rounds": rounds, "events": {k: dict(v) for k, v in tally.items()},
           "right_person_found": names_right[True], "right_person_missed": names_right[False], "strangers_matched": names_right["false match"]}
    (RESULTS / "viva.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
