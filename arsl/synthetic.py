"""Fake hand data, ONLY for smoke-testing the pipeline (train -> predict) without a camera.
It says nothing about real accuracy. The real dataset comes from `python -m arsl collect`."""
import numpy as np

from .config import NUM_LANDMARKS
from .features import build_features


def _prototype(rng):
    pts = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    pts[1:] = rng.normal(0, 1.0, (NUM_LANDMARKS - 1, 3))
    pts[9] = [0, -1.0, 0]
    return pts


def make_dataset(labels, takes_per_label=4, frames_per_take=30, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    protos = {l: _prototype(rng) for l in labels}
    rows = []
    for l in labels:
        for t in range(takes_per_label):
            take_id = hash((l, t)) % 10**9
            shift = rng.normal(0, 0.05, (NUM_LANDMARKS, 3))   # take-level variation
            for _ in range(frames_per_take):
                pts = protos[l] + shift + rng.normal(0, noise, (NUM_LANDMARKS, 3))
                pts = pts * 80 + np.array([300, 200, 0])
                rows.append((l, take_id, build_features([("Right", pts)])))
    return rows
