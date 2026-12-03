"""Live translator: webcam -> hand landmarks -> sign -> Arabic text on screen + spoken Arabic.

Keys:  SPACE / ENTER = speak the whole sentence   s = speak last word   BACKSPACE = delete last
       c = clear sentence   m = mute / unmute   q = quit"""
import argparse

import cv2

from .arabic_text import draw_text
from .collect import open_camera
from .config import MODEL_PATH
from .features import build_features
from .hand_tracker import HandTracker
from .predictor import SignPredictor
from .smoothing import SentenceBuilder, SignSmoother
from .tts import Speaker
from .vocab import NEUTRAL_ID, by_id, load_vocab


def run(camera=0, model=MODEL_PATH, speak_each=True, mute=False, min_conf=None):
    vocab = by_id(load_vocab())
    predictor = SignPredictor(model)
    smoother = SignSmoother(**({"min_conf": min_conf} if min_conf else {}))
    sentence = SentenceBuilder()
    speaker = Speaker(enabled=not mute)
    if not mute:
        n = speaker.prerender([vocab[c].ar for c in predictor.classes if c in vocab and c != NEUTRAL_ID])
        print(f"TTS ready for {n} phrases" + (f" ({speaker.last_error})" if speaker.last_error else ""))
    cap = open_camera(camera)
    cur, conf = None, 0.0
    with HandTracker() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            tracker.draw(frame, hands)
            if hands:
                cur, conf = predictor.predict(build_features([(h.label, h.pts) for h in hands]))
            else:
                cur, conf = None, 0.0
            done = smoother.update(cur, conf)
            if done and done in vocab:
                s = vocab[done]
                sentence.add(s.ar, s.kind)
                if speak_each:
                    speaker.speak(s.ar)
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 110), (w, h), (30, 30, 30), -1)
            draw_text(frame, sentence.text or "...", (w - 20, h - 100), 44, (0, 255, 255), anchor="ra")
            name = vocab[cur].ar if cur in vocab and cur != NEUTRAL_ID else ""
            if name:
                draw_text(frame, f"{name}  {conf:.0%}", (20, 15), 40, (0, 255, 0) if conf >= smoother.min_conf else (0, 165, 255))
            cv2.rectangle(frame, (20, 70), (20 + int(200 * smoother.progress), 84), (0, 255, 0), -1)
            cv2.rectangle(frame, (20, 70), (220, 84), (255, 255, 255), 1)
            draw_text(frame, "SPACE=speak  s=last word  BKSP=undo  c=clear  m=mute  q=quit", (20, h - 30), 20, (200, 200, 200))
            cv2.imshow("ArSL translator", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k in (ord(" "), 13):
                speaker.speak(sentence.text)
            elif k == ord("s"):
                speaker.speak(sentence.last_word)
            elif k in (8, 127):
                sentence.undo()
            elif k == ord("c"):
                sentence.clear()
            elif k == ord("m"):
                speaker.enabled = not speaker.enabled
    cap.release()
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live Arabic sign-language translator")
    ap.add_argument("--camera", default=0, help="camera index or a video file path")
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--no-speak-each", action="store_true", help="speak only when you press SPACE")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--min-conf", type=float)
    a = ap.parse_args(argv)
    run(a.camera, a.model, not a.no_speak_each, a.mute, a.min_conf)


if __name__ == "__main__":
    main()
