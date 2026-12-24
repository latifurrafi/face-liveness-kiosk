"""Live kiosk window: camera -> detection -> liveness -> identification -> attendance log. Press Q to stop.

  python -m src.live                 use the webcam
  python -m src.live --video a.mp4 --no-window     run on a file (used for testing and timing)
"""
import argparse
import sys
import time

import cv2
import numpy as np

from src.kiosk import Kiosk, Session

COLOURS = {"accepted": (80, 175, 76), "unknown": (0, 165, 255), "spoof": (60, 60, 220), "no face": (160, 160, 160)}


def draw(frame, result, fps):
    colour = COLOURS[result["event"]]
    if result["box"] is not None:
        x, y, w, h = map(int, result["box"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        text = "Checking" if not result["stable"] else result["person"] if result["event"] == "accepted" else result["event"].capitalize()
        cv2.putText(frame, text, (x, max(24, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, .8, colour, 2, cv2.LINE_AA)
        cv2.putText(frame, f"live {result['live']:.2f}  match {result['match']:.2f}", (x, min(frame.shape[0] - 8, y + h + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} FPS   Q to stop", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", help="a file instead of the webcam")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    session = Session(Kiosk())
    camera = cv2.VideoCapture(a.video or 0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640), camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        sys.exit("Could not open the camera. Allow it in System Settings > Privacy & Security > Camera, then try again.")
    times, events = [], {}
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        if frame.shape[1] > 640:
            frame = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])), interpolation=cv2.INTER_AREA)
        start = time.perf_counter()
        result = session.step(frame, log=not a.video)
        times.append(time.perf_counter() - start)
        if result["stable"]:
            events[result["event"]] = events.get(result["event"], 0) + 1
        if not a.no_window:
            cv2.imshow("Attendance kiosk", draw(frame, result, 1 / np.mean(times[-20:])))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    camera.release()
    cv2.destroyAllWindows()
    if not times:
        sys.exit("The camera returned no pictures.")
    print(f"Kiosk closed after {len(times)} frames, {1 / np.mean(times):.0f} FPS. {events}")


if __name__ == "__main__":
    main()
