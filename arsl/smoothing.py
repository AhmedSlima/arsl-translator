"""Turn noisy per-frame predictions into clean, one-shot words, and build the sentence."""
from collections import Counter, deque

from .config import HOLD_FRAMES, MIN_CONFIDENCE, SMOOTH_WINDOW
from .vocab import NEUTRAL_ID


class SignSmoother:
    """A sign is accepted when it wins at least `hold` of the last `window` confident frames.
    It is accepted once. To repeat the same sign, drop the hand (or show another sign) first."""

    RELEASE_FRAMES = 5   # consecutive "no sign" frames that re-arm the same sign

    def __init__(self, window=SMOOTH_WINDOW, hold=HOLD_FRAMES, min_conf=MIN_CONFIDENCE):
        self.window, self.hold, self.min_conf = window, hold, min_conf
        self.votes = deque(maxlen=window)
        self.last = None
        self.candidate = None
        self.gap = 0
        self.progress = 0.0   # 0..1, for the on-screen hold bar

    def update(self, label, conf):
        ok = label is not None and conf >= self.min_conf
        vote = label if ok else None
        self.votes.append(vote)
        self.gap = self.gap + 1 if vote in (None, NEUTRAL_ID) else 0
        if self.gap >= self.RELEASE_FRAMES:
            self.last = None
        counts = Counter(v for v in self.votes if v not in (None, NEUTRAL_ID))
        top, n = counts.most_common(1)[0] if counts else (None, 0)
        self.candidate = top
        self.progress = min(1.0, n / self.hold) if top else 0.0
        if top and n >= self.hold and top != self.last:
            self.last = top
            self.votes.clear()
            self.progress = 0.0
            return top
        return None

    def reset(self):
        self.votes.clear()
        self.last = self.candidate = None
        self.gap = 0
        self.progress = 0.0


class SentenceBuilder:
    """Words are separated by spaces. Letters stick together so a few letters can spell a word."""

    def __init__(self):
        self.tokens = []   # (text, kind)

    def add(self, text, kind="word"):
        self.tokens.append((text, kind))

    def undo(self):
        if self.tokens:
            self.tokens.pop()

    def clear(self):
        self.tokens.clear()

    @property
    def text(self):
        out = ""
        for i, (t, k) in enumerate(self.tokens):
            if i and not (k == "letter" and self.tokens[i - 1][1] == "letter"):
                out += " "
            out += t
        return out

    @property
    def last_word(self):
        if not self.tokens:
            return ""
        i = len(self.tokens) - 1
        while i > 0 and self.tokens[i][1] == "letter" and self.tokens[i - 1][1] == "letter":
            i -= 1
        return "".join(t for t, _ in self.tokens[i:]) if self.tokens[i][1] == "letter" else self.tokens[i][0]
