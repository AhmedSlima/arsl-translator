"""Run the real live app on images from the public ArSL21L dataset (no webcam needed) and save frames.

Used to produce the screenshots in docs/RESULTS_AR.pdf. The app is the same arsl.live loop the
student runs with a camera; only the video source and the display backend are swapped.
"""
import sys, os
import numpy as np, cv2, pyarrow.parquet as pq
from PIL import Image
import io
sys.path.insert(0, ".")
import mediapipe as mp

SHOTS = "/downloads/arasl/shots"
WANT = ["seen", "laam", "al", "meem"]        # spells سلام if the model gets all four right
NAMES = ["ain","al","aleff","bb","dal","dha","dhad","fa","gaaf","ghain","ha","haa","jeem","kaaf",
         "khaa","la","laam","meem","nun","ra","saad","seen","sheen","ta","taa","thaa","thal","toot",
         "waw","ya","yaa","zay"]

def load_images(parquet, want):
    """First image per requested class, plus one wrong-class example for the error figure."""
    got = {}
    pf = pq.ParquetFile(parquet)
    for b in pf.iter_batches(batch_size=64, columns=["image", "label"]):
        for im, lab in zip(b.column("image").to_pylist(), b.column("label").to_pylist()):
            name = NAMES[lab]
            if name in want and name not in got:
                got[name] = np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        if len(got) == len(want):
            break
    return got

def main():
    os.makedirs(SHOTS, exist_ok=True)
    imgs = load_images("/downloads/arasl/arsl21l_1.parquet", WANT)
    order = [c for c in WANT if c in imgs]
    print("images:", order)
    vw = cv2.VideoWriter("/tmp/demo_letters.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20,
                         (imgs[order[0]].shape[1], imgs[order[0]].shape[0]))
    for c in order:
        f = cv2.cvtColor(imgs[c], cv2.COLOR_RGB2BGR)
        for _ in range(16):
            vw.write(f)
    vw.release()

    shots = []
    cv2.imshow = lambda name, frame: shots.append(frame.copy())
    cv2.destroyAllWindows = lambda: None
    from arsl import live
    live.run("/tmp/demo_letters.mp4", "models/dataset_model.joblib", "vocabulary_letters.json",
             speak_each=False, mute=True, min_conf=0.6)
    print("frames captured:", len(shots))
    cv2.imwrite(f"{SHOTS}/live_last.png", shots[-1])
    for k, f in enumerate([12, 28, 44, 60]):
        if f < len(shots):
            cv2.imwrite(f"{SHOTS}/live_{k+1}.png", shots[f])

    # figure: MediaPipe landmarks + predicted vs true label, 4 dataset images
    from arsl.features import build_features
    from arsl.predictor import SignPredictor
    pred = SignPredictor("models/dataset_model.joblib")
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1,
                                     min_detection_confidence=0.3)
    draw = mp.solutions.drawing_utils
    conns = mp.solutions.hands.HAND_CONNECTIONS
    tiles = []
    for c in order[:4]:
        rgb = imgs[c]; bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        res = hands.process(rgb)
        label, conf = "?", 0.0
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                draw.draw_landmarks(bgr, lm, conns)
            hs = [(hd.classification[0].label,
                   np.array([[q.x*bgr.shape[1], q.y*bgr.shape[0], q.z*bgr.shape[1]] for q in lm.landmark], np.float32))
                  for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness)]
            label, conf = pred.predict(build_features(hs))
        cv2.putText(bgr, f"true {c} / pred {label} {conf:.0%}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if label == c else (0, 0, 255), 2)
        tiles.append(bgr)
    grid = np.hstack(tiles)
    cv2.imwrite(f"{SHOTS}/landmarks.png", grid)
    print("wrote", SHOTS)

if __name__ == "__main__":
    main()
