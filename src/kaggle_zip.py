"""Read byte ranges and the file index of a public Kaggle dataset zip without downloading all of it."""
import pickle
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


class KaggleZip:
    def __init__(self, ref, cache):
        self.url, self.cache = f"https://www.kaggle.com/api/v1/datasets/download/{ref}", cache
        self.link, self.lock, self.local = None, threading.Lock(), threading.local()

    def signed(self, old=None):
        with self.lock:
            if self.link in (None, old):
                self.link = requests.get(self.url, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=False, timeout=60).headers["Location"]
            return self.link

    def size(self):
        r = requests.get(self.signed(), headers={"Range": "bytes=0-0"}, timeout=60)
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def read(self, start, length):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        url, error = self.signed(), ""
        for attempt in range(6):
            try:
                r = self.local.session.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=90)
                if r.status_code == 206 and len(r.content) == length:
                    return r.content
                error = f"HTTP {r.status_code}"
                if r.status_code in (400, 401, 403):  # the signed link expired
                    url = self.signed(url)
            except requests.RequestException as problem:
                error = type(problem).__name__
            time.sleep(1.5 * 2 ** attempt)
        raise IOError(error)

    def index(self):
        """List of (name, header offset, compressed size, method, real size, crc32)."""
        if self.cache.exists():
            return pickle.loads(self.cache.read_bytes())
        total = self.size()
        tail = self.read(total - 65536, 65536)
        at = tail.rfind(b"PK\x05\x06")
        size, offset = struct.unpack("<II", tail[at + 12:at + 20])
        if offset == 0xFFFFFFFF or size == 0xFFFFFFFF:
            at = tail.rfind(b"PK\x06\x06")
            size, offset = struct.unpack("<QQ", tail[at + 40:at + 56])
        print(f"archive {total / 1e9:.1f} GB, index {size / 1e6:.0f} MB", flush=True)
        step = 8 * 1024 * 1024
        with ThreadPoolExecutor(4) as pool:
            blob = b"".join(pool.map(lambda s: self.read(s, min(step, offset + size - s)), range(offset, offset + size, step)))
        entries, p = [], 0
        while blob[p:p + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", blob[p + 10:p + 12])[0]
            crc, csize, usize, n, x, c = struct.unpack("<IIIHHH", blob[p + 16:p + 34])
            header = struct.unpack("<I", blob[p + 42:p + 46])[0]
            extra, q = blob[p + 46 + n:p + 46 + n + x], 0
            while q + 4 <= len(extra):
                tag, length = struct.unpack("<HH", extra[q:q + 4])
                if tag == 1:  # 64-bit values, only for the fields that overflowed, in this order
                    big = iter(struct.unpack(f"<{length // 8}Q", extra[q + 4:q + 4 + length // 8 * 8]))
                    usize = next(big) if usize == 0xFFFFFFFF else usize
                    csize = next(big) if csize == 0xFFFFFFFF else csize
                    header = next(big) if header == 0xFFFFFFFF else header
                q += 4 + length
            entries.append((blob[p + 46:p + 46 + n].decode("utf-8", "replace"), header, csize, method, usize, crc))
            p += 46 + n + x + c
        self.cache.write_bytes(pickle.dumps(entries))
        return entries
