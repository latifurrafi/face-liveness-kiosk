"""Find training people whose spoofs were photographed at 640x480, a camera format that is rare in training.

Reads only the first few kilobytes of a few images per person, for people in the official training list.
"""
import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

from src.fetch_celeba_spoof import COPY, FOLDER, trusted_index
from src.train_pad import people_in_both_lists


def jpeg_size(data):
    p = 2
    while p + 9 < len(data):
        if data[p] != 0xFF:
            return None
        marker, length = data[p + 1], struct.unpack(">H", data[p + 2:p + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[p + 5:p + 9])
            return w, h
        p += 2 + length
    return None


def probe(entry):
    try:
        blob = COPY.read(entry[1], min(entry[2] + 100, 6000))
        n, x = struct.unpack("<HH", blob[26:30])
        raw = blob[30 + n + x:]
        return jpeg_size(raw if entry[3] == 0 else zlib.decompressobj(-15).decompress(raw))
    except (IOError, struct.error, zlib.error):
        return None


def main():
    """One spoof image per person for a first look, then two computer-screen images of everyone who has any."""
    shared = people_in_both_lists()
    kind = {n.removeprefix("CelebA_Spoof/"): v[40] for n, v in json.loads((FOLDER / "train_label.json").read_text()).items()}
    first, screen = {}, {}
    for e in sorted(trusted_index().values(), key=lambda e: e[1]):
        parts = e[0].split("/")
        if len(parts) == 6 and parts[2] == "train" and parts[4] == "spoof" and parts[5].endswith(("jpg", "png")) and parts[3] not in shared:
            first.setdefault(parts[3], []).append(e)
            if kind.get(e[0].removeprefix("CelebA_Spoof/")) == 7:
                screen.setdefault(parts[3], []).append(e)
    start = time.time()
    path = FOLDER / "formats.json"
    sizes = json.loads(path.read_text()) if path.exists() else {}
    jobs = [(s, v[len(v) // 2]) for s, v in first.items() if s not in sizes]
    jobs += [(f"PC/{s}/{i}", v[i]) for s, v in screen.items() for i in sorted({len(v) // 4, 3 * len(v) // 4}) if f"PC/{s}/{i}" not in sizes]
    with ThreadPoolExecutor(24) as pool:
        sizes |= dict(zip([k for k, _ in jobs], pool.map(lambda j: probe(j[1]), jobs)))
    path.write_text(json.dumps(sizes))
    rare = {k.split("/")[1] for k, v in sizes.items() if k.startswith("PC/") and v and sorted(v) == [480, 640]}
    print(f"{len(jobs)} images checked in {time.time() - start:.0f} s, unreadable {sum(v is None for v in sizes.values())}. "
          f"People with 640x480 computer-screen images: {len(rare)} of {len(screen)}, {sum(len(screen[s]) for s in rare)} images")


if __name__ == "__main__":
    main()
