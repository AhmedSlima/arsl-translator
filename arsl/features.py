"""Turn MediaPipe hand landmarks into a fixed-length, position- and scale-free feature vector.

Per hand: 21 points (x, y, z) -> subtract the wrist -> divide by the wrist-to-middle-knuckle
distance. So the numbers describe the hand SHAPE, not where it is or how far from the camera.
Two slots (left-most hand, right-most hand; a single hand always fills slot 0). When both hands are visible we also add the
wrist-to-wrist offset, which separates two-hand signs.
"""
import numpy as np

from .config import FEATURE_DIM, HAND_DIM, NUM_LANDMARKS

WRIST, MIDDLE_MCP = 0, 9


def hand_scale(pts):
    return float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]))


def normalize_hand(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    scale = hand_scale(pts)
    if scale < 1e-6:
        return np.zeros(HAND_DIM, dtype=np.float32)
    return ((pts - pts[WRIST]) / scale).reshape(-1)


def build_features(hands):
    """hands: list of (label, pts[21,3]) with label 'Left' or 'Right'. Returns float32[FEATURE_DIM]."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    hands = list(hands)[:2]
    if not hands:
        return vec
    if len(hands) == 1:
        # One hand always goes in slot 0, whatever MediaPipe calls it. The live app mirrors the
        # webcam frame, which swaps the Left/Right label, while training photos are not mirrored;
        # ignoring the label keeps the two paths identical.
        vec[:HAND_DIM] = normalize_hand(hands[0][1])
        return vec
    # two hands: order by wrist x so the slots never depend on MediaPipe's label
    hands = sorted(hands, key=lambda h: float(np.asarray(h[1])[WRIST, 0]))
    a, b = np.asarray(hands[0][1], dtype=np.float32), np.asarray(hands[1][1], dtype=np.float32)
    vec[:HAND_DIM] = normalize_hand(a)
    vec[HAND_DIM:2 * HAND_DIM] = normalize_hand(b)
    s = (hand_scale(a) + hand_scale(b)) / 2
    if s > 1e-6:
        vec[2 * HAND_DIM:] = (b[WRIST] - a[WRIST]) / s
    return vec
