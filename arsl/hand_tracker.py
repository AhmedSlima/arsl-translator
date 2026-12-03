from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

_mp_hands = mp.solutions.hands
_mp_draw = mp.solutions.drawing_utils


@dataclass
class Hand:
    label: str          # 'Left' / 'Right' as the user sees it (frame is mirrored first)
    score: float
    pts: np.ndarray     # (21, 3) in pixel-proportional units
    mp_landmarks: object


class HandTracker:
    def __init__(self, max_hands=2, detection=0.6, tracking=0.5):
        self._hands = _mp_hands.Hands(
            static_image_mode=False, max_num_hands=max_hands, model_complexity=1,
            min_detection_confidence=detection, min_tracking_confidence=tracking)

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        res = self._hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        out = []
        if not res.multi_hand_landmarks:
            return out
        for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.landmark], dtype=np.float32)
            c = hd.classification[0]
            out.append(Hand(c.label, float(c.score), pts, lm))
        return out

    @staticmethod
    def draw(frame_bgr, hands):
        for h in hands:
            _mp_draw.draw_landmarks(frame_bgr, h.mp_landmarks, _mp_hands.HAND_CONNECTIONS)

    def close(self):
        self._hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
