"""Camera-free test: build a landmark dataset from real free-licensed hand photos (Wikimedia Commons),
augment them (mirror, rotation, scale, jitter) and run the real pipeline. NOT a substitute for recording."""
import glob, json, sys, numpy as np, cv2
sys.path.insert(0, ".")
from arsl.hand_tracker import HandTracker
from arsl.features import build_features
from arsl import dataset
P = "/tmp/photos/"
TRAIN = {"hello": ["Left_palm", "Soyuz_TMA", "Open_Palm_of_the_Left"],
         "love": ["ASL_ILY_Side_PalmForward_jpg", "Tanda_Demen", "Gili_Islands"],
         "peace": ["A_Peace_sign", "Manual_worker", "Fresh_strawberries_soaking", "Peace_sign_with"],
         "ok": ["US_Navy_090805"]}
rng = np.random.default_rng(1)
t = HandTracker(max_hands=2, detection=0.5)
rows, used = [], []
take = 0
for label, prefixes in TRAIN.items():
    for pre in prefixes:
        fs = glob.glob(P + pre + "*.jpg")
        if not fs: print("missing", pre); continue
        img = cv2.imread(fs[0]); hs = t.process(img)
        if not hs: print("nohand", pre); continue
        h = max(hs, key=lambda x: x.score); take += 1; used.append((label, fs[0].split("/")[-1]))
        for k in range(40):
            pts = h.pts.copy()[:, :2]; lab = h.label
            if k % 2:  # mirror, as the live app mirrors the frame
                pts[:, 0] = img.shape[1] - pts[:, 0]; lab = "Right" if lab == "Left" else "Left"
            a = np.deg2rad(rng.normal(0, 8)); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            c = pts.mean(0); pts = (pts - c) @ R.T * rng.uniform(0.8, 1.2) + c + rng.normal(0, 1.5, pts.shape)
            z = h.pts[:, 2:3]
            rows.append((label, take, build_features([(lab, np.hstack([pts, z]))])))
dataset.append_rows(rows, "data/photos.csv")
print(len(rows), "rows from", take, "photos"); print(used)
