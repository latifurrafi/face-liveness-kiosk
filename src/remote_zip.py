"""Read selected files out of the 73 GB CelebA-Spoof archive without downloading all of it.

The authors host the archive on Google Drive as 74 raw slices of one zip file. The zip's
index sits at the very end, so we read that first and then fetch only the byte ranges we need.
"""
import struct
import subprocess
import time
import zlib

from src.common import DATA

FOLDER = DATA / "celeba_spoof"
PART = 1000 * 1024 * 1024
LAST = 453369048


def part_ids():
    rows = [line.split() for line in open(FOLDER / "parts.txt")]
    return [i for _, i in sorted(rows)]


IDS = None


def _fetch(part, start, end, tries=8):
    """Bytes start..end (inclusive) of one slice."""
    global IDS
    IDS = IDS or part_ids()
    url = f"https://drive.usercontent.google.com/download?id={IDS[part]}&export=download&confirm=t"
    want = end - start + 1
    for attempt in range(tries):
        run = subprocess.run(["curl", "-sSL", "--fail", "-m", "600", "--speed-limit", "20000", "--speed-time", "30",
                              "-A", "Mozilla/5.0", "-r", f"{start}-{end}", url], capture_output=True)
        if run.returncode == 0 and len(run.stdout) == want:
            return run.stdout
        time.sleep(min(60, 3 * 2 ** attempt))
    raise IOError(f"part {part + 1} bytes {start}-{end}: got {len(run.stdout)} of {want}. {run.stderr.decode()[-200:]}")


def total_size():
    return PART * 73 + LAST


def read(start, length):
    """Read a byte range of the whole archive, crossing slices where needed."""
    out = []
    while length > 0:
        part, offset = divmod(start, PART)
        size = LAST if part == 73 else PART
        n = min(length, size - offset)
        out.append(_fetch(part, offset, offset + n - 1))
        start, length = start + n, length - n
    return b"".join(out)


def load_index():
    """List of (name, header offset, compressed size, method, real size), cached on disk."""
    import pickle
    cache = FOLDER / "index.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    total = total_size()
    tail = read(total - 4096, 4096)
    at = tail.rfind(b"PK\x06\x06")  # zip64 end record
    if at < 0:
        raise IOError("zip64 end record not found")
    size, offset = struct.unpack("<QQ", tail[at + 40:at + 56])
    print(f"index: {size / 1e6:.0f} MB at {offset}", flush=True)
    step = 16 * 1024 * 1024
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as pool:
        blob = b"".join(pool.map(lambda s: read(s, min(step, offset + size - s)), range(offset, offset + size, step)))
    entries, p = [], 0
    while blob[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", blob[p + 10:p + 12])[0]
        csize, usize, n, x, c = struct.unpack("<IIHHH", blob[p + 20:p + 34])
        header = struct.unpack("<I", blob[p + 42:p + 46])[0]
        name = blob[p + 46:p + 46 + n].decode("utf-8", "replace")
        extra, q = blob[p + 46 + n:p + 46 + n + x], 0
        while q + 4 <= len(extra):
            tag, length = struct.unpack("<HH", extra[q:q + 4])
            if tag == 1:
                values, v = extra[q + 4:q + 4 + length], 0
                if usize == 0xFFFFFFFF:
                    usize, v = struct.unpack("<Q", values[v:v + 8])[0], v + 8
                if csize == 0xFFFFFFFF:
                    csize, v = struct.unpack("<Q", values[v:v + 8])[0], v + 8
                if header == 0xFFFFFFFF:
                    header = struct.unpack("<Q", values[v:v + 8])[0]
            q += 4 + length
        entries.append((name, header, csize, method, usize))
        p += 46 + n + x + c
    cache.write_bytes(pickle.dumps(entries))
    return entries


def unpack(blob, base, entry):
    """Decode one file from a downloaded range that starts at archive offset `base`."""
    _, header, csize, method, usize = entry[:5]
    p = header - base
    if blob[p:p + 4] != b"PK\x03\x04":
        raise IOError("bad local header")
    n, x = struct.unpack("<HH", blob[p + 26:p + 30])
    raw = blob[p + 30 + n + x:p + 30 + n + x + csize]
    data = raw if method == 0 else zlib.decompress(raw, -15)
    if len(data) != usize:
        raise IOError("size mismatch")
    return data


def read_file(entry):
    """Download and decode a single file."""
    _, header, csize, _, _ = entry
    blob = read(header, min(csize + 4096, total_size() - header))
    return unpack(blob, header, entry)
