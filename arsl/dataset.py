"""CSV storage: label,take,f0..f128. One 'take' = one continuous recording of one sign."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import DATA_PATH, FEATURE_DIM

HEADER = ["label", "take"] + [f"f{i}" for i in range(FEATURE_DIM)]


def append_rows(rows, path=DATA_PATH):
    """rows: iterable of (label, take_id, feature_vector)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for label, take, vec in rows:
            w.writerow([label, take] + [f"{v:.6f}" for v in vec])


def load(path=DATA_PATH):
    """Returns X[n,FEATURE_DIM], labels[n], takes[n]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No dataset at {path}. Run: python -m arsl collect")
    X, labels, takes = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            labels.append(row[0])
            takes.append(int(row[1]))
            X.append([float(v) for v in row[2:]])
    return np.asarray(X, dtype=np.float32), np.asarray(labels), np.asarray(takes)


def counts(path=DATA_PATH):
    if not Path(path).exists():
        return Counter()
    _, labels, _ = load(path)
    return Counter(labels.tolist())


def takes_per_label(path=DATA_PATH):
    if not Path(path).exists():
        return {}
    _, labels, takes = load(path)
    d = defaultdict(set)
    for l, t in zip(labels, takes):
        d[l].add(int(t))
    return {k: len(v) for k, v in d.items()}


def delete_take(label, take, path=DATA_PATH):
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    kept = [rows[0]] + [r for r in rows[1:] if not (r[0] == label and int(r[1]) == take)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(kept)
    return len(rows) - len(kept)
