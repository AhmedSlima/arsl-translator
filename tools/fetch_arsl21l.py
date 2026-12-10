"""Download the public ArSL21L (Arabic sign-language letters) dataset and extract MediaPipe features.

    python tools/fetch_arsl21l.py            # download (846 MB, once) + extract -> features_arsl21l.csv
    python tools/fetch_arsl21l.py --extract-only

Source: https://huggingface.co/datasets/arbml/ArSL21L  (CC BY 4.0), a mirror of the ArASL /
ArSL2018 database published on Mendeley Data (DOI 10.17632/y7pckrw6z2.1).

Rows where MediaPipe finds no hand are written with det=0 and are NOT used for training, so the
detection rate stays visible instead of being silently dropped.
"""
import argparse
import csv
import io
import os
import sys
import time
import urllib.request

import numpy as np

CLASSES = ["ain", "al", "aleff", "bb", "dal", "dha", "dhad", "fa", "gaaf", "ghain", "ha", "haa",
           "jeem", "kaaf", "khaa", "la", "laam", "meem", "nun", "ra", "saad", "seen", "sheen",
           "ta", "taa", "thaa", "thal", "toot", "waw", "ya", "yaa", "zay"]
BASE = "https://huggingface.co/datasets/arbml/ArSL21L/resolve/main/data/"
SHARDS = ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
RAW_DIR = "data/arsl21l"
OUT = "features_arsl21l.csv"


def download(raw_dir=RAW_DIR):
    os.makedirs(raw_dir, exist_ok=True)
    for s in SHARDS:
        dst = os.path.join(raw_dir, s)
        if os.path.exists(dst) and os.path.getsize(dst) > 10_000_000:
            print("have", dst)
            continue
        print("downloading", s)
        urllib.request.urlretrieve(BASE + s, dst)
    return [os.path.join(raw_dir, s) for s in SHARDS]


def extract(parquets, out=OUT):
    import pyarrow.parquet as pq
    from PIL import Image
    import mediapipe as mp
    from arsl.config import FEATURE_DIM
    from arsl.features import build_features

    have = set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            r = csv.reader(f); next(r, None)
            have = {int(row[0]) for row in r if row}
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1,
                                     min_detection_confidence=0.3)
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["idx", "label", "det"] + [f"f{i}" for i in range(FEATURE_DIM)])
    g = 0
    t0 = time.time()
    for p in parquets:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=32, columns=["image", "label"]):
            for b, lab in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                idx = g
                g += 1
                if idx in have:
                    continue
                im = np.array(Image.open(io.BytesIO(b["bytes"])).convert("RGB"))
                h, wd = im.shape[:2]
                res = hands.process(im)
                if res.multi_hand_landmarks:
                    hs = [(hd.classification[0].label,
                           np.array([[q.x * wd, q.y * h, q.z * wd] for q in lm.landmark], dtype=np.float32))
                          for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness)]
                    w.writerow([idx, CLASSES[lab], 1] + [f"{v:.6f}" for v in build_features(hs)])
                else:
                    w.writerow([idx, CLASSES[lab], 0] + [""] * FEATURE_DIM)
                if idx % 200 == 0:
                    f.flush()
                    print(f"{idx} images, {time.time() - t0:.0f}s", flush=True)
    f.flush(); f.close(); hands.close()
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    ps = [os.path.join(RAW_DIR, s) for s in SHARDS]
    if not a.extract_only:
        ps = download()
    extract(ps, a.out)
