import json
from dataclasses import dataclass

from .config import VOCAB_PATH

NEUTRAL_ID = "_none"


@dataclass(frozen=True)
class Sign:
    id: str
    ar: str
    kind: str   # "word", "letter" or "neutral"
    hint: str = ""


def load_vocab(path=VOCAB_PATH):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    n = raw["neutral"]
    signs = [Sign(n["id"], n["ar"], "neutral", n.get("hint", ""))]
    signs += [Sign(s["id"], s["ar"], s["kind"], s.get("hint", "")) for s in raw["signs"]]
    return signs


def by_id(signs):
    return {s.id: s for s in signs}
