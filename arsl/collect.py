"""Record training data with the webcam.

Keys:  n / p = next / previous sign   SPACE = record one take of the current sign
       x = delete the last take of this sign   q = quit
Tip: record 4+ takes per sign. Between takes move the hand, change the angle and distance a bit,
and let the other team member record too. More variety = better recognition at the discussion."""
import argparse
import time

import cv2

from . import dataset
from .arabic_text import draw_text
from .config import DATA_PATH, FEATURE_DIM, SAMPLES_PER_TAKE
from .features import build_features
from .hand_tracker import HandTracker
from .vocab import load_vocab


def open_camera(src):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera/video '{src}'. Try --camera 1")
    return cap


def run(camera=0, data=DATA_PATH, only=None):
    signs = load_vocab()
    if only:
        signs = [s for s in signs if s.id in only or s.kind == "neutral"]
    cap = open_camera(camera)
    idx, recording, buf, take_id, last_take = 1 if len(signs) > 1 else 0, False, [], 0, {}
    counts = dataset.counts(data)
    msg = ""
    with HandTracker() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            tracker.draw(frame, hands)
            sign = signs[idx]
            if recording and hands:
                buf.append((sign.id, take_id, build_features([(h.label, h.pts) for h in hands])))
                if len(buf) >= SAMPLES_PER_TAKE:
                    dataset.append_rows(buf, data)
                    counts[sign.id] += len(buf)
                    last_take[sign.id] = take_id
                    msg, recording, buf = f"saved take ({len(counts)} signs recorded)", False, []
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 110), (30, 30, 30), -1)
            draw_text(frame, sign.ar, (20, 60), 54, (0, 255, 255), anchor="ls")
            draw_text(frame, f"[{idx + 1}/{len(signs)}] {sign.id}   samples: {counts[sign.id]}", (20, 72), 24)
            draw_text(frame, sign.hint, (w - 20, 12), 24, (200, 200, 200), anchor="ra")
            state = f"REC {len(buf)}/{SAMPLES_PER_TAKE}" if recording else "SPACE=record  n/p=sign  x=undo  q=quit"
            col = (0, 0, 255) if recording else (255, 255, 255)
            draw_text(frame, state, (20, h - 40), 26, col)
            if msg:
                draw_text(frame, msg, (w - 20, h - 40), 22, (0, 255, 0), anchor="ra")
            if not hands:
                draw_text(frame, "لا توجد يد", (w // 2, h // 2), 36, (0, 0, 255), anchor="mm")
            cv2.imshow("ArSL - collect data", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("n") and not recording:
                idx = (idx + 1) % len(signs)
                msg = ""
            elif k == ord("p") and not recording:
                idx = (idx - 1) % len(signs)
                msg = ""
            elif k == ord(" ") and not recording:
                for i in (3, 2, 1):   # get the hand into position
                    f2 = frame.copy()
                    draw_text(f2, str(i), (w // 2, h // 2), 120, (0, 255, 255), anchor="mm")
                    cv2.imshow("ArSL - collect data", f2)
                    cv2.waitKey(1)
                    time.sleep(0.7)
                recording, buf, take_id = True, [], int(time.time() * 1000) % 10**9
            elif k == ord("x") and not recording and sign.id in last_take:
                n = dataset.delete_take(sign.id, last_take.pop(sign.id), data)
                counts[sign.id] -= n
                msg = f"deleted {n} samples"
    cap.release()
    cv2.destroyAllWindows()
    print("Dataset summary:", dict(dataset.counts(data)), "| takes:", dataset.takes_per_label(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Record training data")
    ap.add_argument("--camera", default=0)
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--only", nargs="*", help="record only these sign ids")
    a = ap.parse_args(argv)
    run(a.camera, a.data, a.only)


if __name__ == "__main__":
    main()
