"""Attendance kiosk engine: detection -> liveness -> identification, with privacy by design.

On disk there are only (1) encrypted embeddings and (2) a log of ID, time and scores. No pictures.
"""
import csv
import io
import json
import re
from collections import deque
from datetime import datetime

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

from src.common import DATA, RESULTS
from src.faces import ArcFace, YuNet, align, largest
from src.pad import Pad, face_crop

STORE = DATA / "kiosk"
FIELDS = ["time", "id", "event", "liveness", "match"]


class Vault:
    """Embeddings encrypted with AES (Fernet). The key sits in its own owner-only file, apart from the data."""

    def __init__(self, folder=STORE):
        folder.mkdir(parents=True, exist_ok=True)
        self.path, self.key_path = folder / "embeddings.enc", folder / "secret.key"
        if not self.key_path.exists():
            self.key_path.touch(mode=0o600)
            self.key_path.write_bytes(Fernet.generate_key())
        self.cipher = Fernet(self.key_path.read_bytes())

    def load(self):
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.cipher.decrypt(self.path.read_bytes()))
        except InvalidToken:
            raise RuntimeError("The stored embeddings do not match the key file.")
        return {k: np.array(v, np.float32) for k, v in data.items()}

    def save(self, people):
        blob = self.cipher.encrypt(json.dumps({k: v.tolist() for k, v in people.items()}).encode())
        temporary = self.path.with_suffix(".tmp")
        temporary.touch(mode=0o600)
        temporary.write_bytes(blob)
        temporary.replace(self.path)


class Log:
    """IDs, timestamps and scores only."""

    def __init__(self, folder=STORE):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "attendance_log.csv"

    def rows(self):
        if not self.path.exists():
            return []
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))

    def write(self, rows):
        with open(self.path, "w", newline="") as f:
            table = csv.DictWriter(f, FIELDS)
            table.writeheader(), table.writerows(rows)

    def add(self, person, event, live, match):
        row = {"time": datetime.now().isoformat(timespec="seconds"), "id": person, "event": event,
               "liveness": f"{live:.3f}", "match": "" if match is None else f"{match:.3f}"}
        self.write(self.rows() + [row])

    def attendance_csv(self):
        """First and last accepted time per person per day."""
        days = {}
        for r in self.rows():
            if r["event"] == "accepted":
                days.setdefault((r["time"][:10], r["id"]), []).append(r["time"][11:])
        out = io.StringIO()
        table = csv.writer(out)
        table.writerow(["date", "id", "first_seen", "last_seen", "check_ins"])
        table.writerows([d, i, min(t), max(t), len(t)] for (d, i), t in sorted(days.items()))
        return out.getvalue()


def match_threshold():
    """Open-set threshold measured on LFW: at most 1% of unknown people raise a false alarm."""
    return json.loads((RESULTS / "lfw.json").read_text())["open_set"]["arcface_aligned"]["threshold"]


class Kiosk:
    def __init__(self, folder=STORE, device="cpu", threads=0):
        self.detect, self.embed, self.pad = YuNet(), ArcFace(threads), Pad(device)
        self.vault, self.log = Vault(folder), Log(folder)
        self.people = self.vault.load()
        self.match_at = match_threshold()

    # --- enrolment and privacy ---------------------------------------------------------------
    def enrol(self, person, image):
        person = re.sub(r"[^\w .-]+", "", person).strip()
        if not person:
            raise ValueError("Enter an ID made of letters or numbers.")
        faces = self.detect(image)
        if not len(faces):
            raise ValueError("No face found in this picture.")
        self.people[person] = self.embed([align(image, largest(faces))])[0]
        self.vault.save(self.people)
        return person

    def delete(self, person):
        """'Delete my data': removes the embedding and every log line of this person."""
        found = self.people.pop(person, None) is not None
        self.vault.save(self.people)
        rows = self.log.rows()
        kept = [r for r in rows if r["id"] != person]
        if len(kept) != len(rows):
            self.log.write(kept)
        return found, len(rows) - len(kept)

    def end_session(self):
        """Erase every embedding, the log and the key, so nothing is left after a demo."""
        self.people = {}
        for path in (self.vault.path, self.log.path, self.vault.key_path):
            path.unlink(missing_ok=True)
        self.vault = Vault(self.vault.path.parent)

    # --- recognition --------------------------------------------------------------------------
    def identify(self, embedding):
        """Best enrolled person, or None when nobody is similar enough (unknown)."""
        if not self.people:
            return None, 0.0
        names = list(self.people)
        scores = np.stack([self.people[n] for n in names]) @ embedding
        best = int(np.argmax(scores))
        return (names[best] if scores[best] >= self.match_at else None), float(scores[best])

    def check(self, image):
        """One picture through the whole pipeline."""
        faces = self.detect(image)
        if not len(faces):
            return {"event": "no face", "live": None, "person": None, "match": None, "box": None}
        face = largest(faces)
        live, cues = self.pad.score(image, [face[:4]])
        person, match = self.identify(self.embed([align(image, face)])[0])
        return self.decide(float(live[0]), person, match) | {"box": face[:4], "cues": {k: float(v[0]) for k, v in cues.items()}}

    def decide(self, live, person, match):
        event = "spoof" if live < self.pad.threshold else "unknown" if person is None else "accepted"
        return {"event": event, "live": live, "person": person, "match": match}


class Session:
    """Smooths a webcam stream: a decision needs several agreeing frames, and each person is logged once a minute."""

    def __init__(self, kiosk, window=8, repeat_seconds=60):
        self.kiosk, self.window, self.repeat = kiosk, window, repeat_seconds
        self.recent, self.last = deque(maxlen=window), {}

    def step(self, image, log=True):
        result = self.kiosk.check(image)
        if result["event"] == "no face":
            self.recent.clear()
            return result | {"stable": False}
        self.recent.append(result)
        live = float(np.mean([r["live"] for r in self.recent]))
        names = [r["person"] for r in self.recent]
        person = max(set(names), key=names.count)
        agree = names.count(person) / len(names)
        match = float(np.mean([r["match"] for r in self.recent if r["person"] == person]))
        final = self.kiosk.decide(live, person, match) | {"box": result["box"], "stable": len(self.recent) == self.window and agree >= .75}
        if final["stable"] and log:
            key, now = (final["event"], person if final["event"] == "accepted" else ""), datetime.now()
            if key not in self.last or (now - self.last[key]).total_seconds() > self.repeat:
                self.last[key] = now
                self.kiosk.log.add(person if final["event"] == "accepted" else "-", final["event"], live, match)
        return final
