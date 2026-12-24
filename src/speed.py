"""A6: frames per second of the full pipeline at 640x480 on the CPU only."""
import json
import platform
import subprocess
import time

import cv2
import numpy as np
import torch

from src.common import RESULTS
from src.detect_bench import spoof_items
from src.faces import align, largest
from src.kiosk import Kiosk
from src.pad import VIEWS, face_crop, fft_features, lbp_features, to_input


def frames(n=60):
    """Whole pictures placed in a 640x480 frame, like a webcam image. One face each."""
    out = []
    for image, _ in spoof_items():
        h, w = image.shape[:2]
        r = 480 / h
        image = cv2.resize(image, (min(640, round(w * r)), 480))
        frame = np.full((480, 640, 3), 110, np.uint8)
        x = (640 - image.shape[1]) // 2
        frame[:, x:x + image.shape[1]] = image
        out.append(frame)
        if len(out) == n:
            return out
    return out


def main():
    kiosk, pictures = Kiosk(folder=RESULTS / "speed-test", device="cpu"), frames()
    kiosk.people = {"someone": np.eye(512, dtype=np.float32)[0]}
    parts, total = {k: [] for k in ("detection", "networks", "LBP + FFT", "matching")}, []
    for round_ in range(4):
        for f in pictures:
            t0 = time.perf_counter()
            result = kiosk.check(f)
            if round_ and result["event"] != "no face":
                total.append(time.perf_counter() - t0)
        if round_ == 1:
            for f in pictures:
                t = [time.perf_counter()]
                faces = kiosk.detect(f); t.append(time.perf_counter())
                if not len(faces):
                    continue
                face = largest(faces); crop = face_crop(f, face[:4])
                with torch.inference_mode():
                    for k, net in kiosk.pad.nets.items():
                        net(torch.from_numpy(to_input(face_crop(f, face[:4], VIEWS[k])))[None])
                t.append(time.perf_counter())
                kiosk.pad.classic["lbp"].decision_function(lbp_features(crop)[None])
                kiosk.pad.classic["fft"].decision_function(fft_features(crop)[None]); t.append(time.perf_counter())
                kiosk.identify(kiosk.embed([align(f, face)])[0]); t.append(time.perf_counter())
                for k, d in zip(parts, np.diff(t)):
                    parts[k].append(d)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.processor()
    out = {"fps": 1 / float(np.mean(total)), "fps_slowest_5pct": 1 / float(np.percentile(total, 95)), "frames": len(total),
           "ms": {k: 1000 * float(np.median(v)) for k, v in parts.items()}, "computer": chip, "device": "cpu"}
    (RESULTS / "speed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import shutil
    try:
        main()
    finally:
        shutil.rmtree(RESULTS / "speed-test", ignore_errors=True)
