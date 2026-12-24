"""Checks of the kiosk's privacy and decision rules. Uses a temporary folder and made-up embeddings.

  python -m src.test_kiosk
"""
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np

import src.kiosk as K


class FakePad:
    threshold = .5


def make(folder):
    kiosk = K.Kiosk.__new__(K.Kiosk)  # skip loading the models: only the rules are tested here
    kiosk.pad, kiosk.vault, kiosk.log, kiosk.match_at = FakePad(), K.Vault(folder), K.Log(folder), .32
    kiosk.people = kiosk.vault.load()
    return kiosk


def main():
    rng = np.random.default_rng(0)
    unit = lambda v: (v / np.linalg.norm(v)).astype(np.float32)
    a, b, stranger = (unit(rng.normal(size=512)) for _ in range(3))
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        kiosk = make(folder)
        kiosk.people = {"ayesha": a, "tanvir": b}
        kiosk.vault.save(kiosk.people)

        raw = (folder / "embeddings.enc").read_bytes()
        assert b"ayesha" not in raw and json.dumps(a.tolist()[:3])[1:-1].encode() not in raw, "names or numbers are readable on disk"
        assert (folder / "secret.key").stat().st_mode & 0o077 == 0, "the key file is readable by other users"
        again = make(folder).people
        assert set(again) == {"ayesha", "tanvir"} and np.allclose(again["ayesha"], a), "embeddings do not survive a restart"

        near = unit(a + .5 * stranger)
        assert kiosk.identify(near)[0] == "ayesha" and kiosk.identify(stranger)[0] is None, "wrong identity decision"
        assert kiosk.decide(.4, "ayesha", .9)["event"] == "spoof", "a spoof must be rejected even with a perfect match"
        assert kiosk.decide(.9, None, .1)["event"] == "unknown" and kiosk.decide(.9, "ayesha", .9)["event"] == "accepted"

        kiosk.log.add("ayesha", "accepted", .97, .81), kiosk.log.add("-", "spoof", .02, .8), kiosk.log.add("tanvir", "accepted", .9, .7)
        assert list(kiosk.log.rows()[0]) == ["time", "id", "event", "liveness", "match"], "the log holds more than IDs, times and scores"
        table = list(csv.DictReader(io.StringIO(kiosk.log.attendance_csv())))
        assert [r["id"] for r in table] == ["ayesha", "tanvir"], "the attendance export is wrong"

        assert kiosk.delete("ayesha") == (True, 1)
        left = make(folder)
        assert set(left.people) == {"tanvir"} and all(r["id"] != "ayesha" for r in left.log.rows()), "deleted data is still on disk"
        assert sorted(p.name for p in folder.iterdir()) == ["attendance_log.csv", "embeddings.enc", "secret.key"], "unexpected files on disk"

        (folder / "secret.key").write_bytes(K.Fernet.generate_key())
        try:
            make(folder)
            raise AssertionError("embeddings opened with the wrong key")
        except RuntimeError:
            pass
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        kiosk = make(folder)
        kiosk.people = {"ayesha": a}
        kiosk.vault.save(kiosk.people), kiosk.log.add("ayesha", "accepted", .9, .8)
        old_key = (folder / "secret.key").read_bytes()
        kiosk.end_session()
        assert [p.name for p in folder.iterdir()] == ["secret.key"] and (folder / "secret.key").read_bytes() != old_key, "data left after the session"
        assert not kiosk.people and not kiosk.log.rows()
    print("all kiosk checks passed")


if __name__ == "__main__":
    main()
