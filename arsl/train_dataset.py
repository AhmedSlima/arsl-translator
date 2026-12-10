"""Train the letter classifier on MediaPipe features extracted from a public Arabic
sign-language letters dataset (ArSL21L / ArASL), instead of signs recorded with a webcam.

Usage:
    python -m arsl.train_dataset --features features_arsl21l.csv

The split is stratified per class and held out from training. Images in this dataset come
from many different people, so a per-image split does not leak the way consecutive webcam
frames do; the metrics are still an estimate on one dataset, not a promise about a webcam.
"""
import argparse
import collections
import csv
import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .config import MODELS_DIR
from .train import plot_confusion


def dataset_candidates(seed=0, n_train=0):
    """Models that stay inside a laptop's budget on ~11k samples x 32 classes."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    c = {
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=400, random_state=seed)),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, n_jobs=-1)),
    }
    if n_train <= 4000:
        c["svm_rbf"] = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed))
    return c


def load_features(path):
    """Rows are: idx,label,det,f0..f128. Rows where MediaPipe found no hand are counted, not used."""
    labels, X, total = [], [], 0
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if not row:
                continue
            total += 1
            if row[2] != "1":
                continue
            labels.append(row[1])
            X.append([float(v) for v in row[3:]])
    return np.asarray(X, dtype=np.float32), np.asarray(labels), total


def run(features, out=None, test_size=0.2, seed=0, verbose=True):
    X, y, total = load_features(features)
    detected = len(y)
    if detected < 100:
        raise SystemExit("Too few detected samples to train on.")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    scores = {}
    for name, model in dataset_candidates(seed, len(Xtr)).items():
        model.fit(Xtr, ytr)
        scores[name] = float(accuracy_score(yte, model.predict(Xte)))
        if verbose:
            print(f"{name:14s} accuracy on held-out 20%: {scores[name]:.4f}")
    best = max(scores, key=scores.get)
    model = dataset_candidates(seed, len(Xtr))[best]
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    report = classification_report(yte, pred, output_dict=True, zero_division=0)
    classes = sorted(set(y.tolist()))
    cm = confusion_matrix(yte, pred, labels=classes)
    per_class = {c: {"precision": report[c]["precision"], "recall": report[c]["recall"],
                     "f1": report[c]["f1-score"], "support": int(report[c]["support"])}
                 for c in classes if c in report}
    worst = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])[:6]
    counts = collections.Counter(y.tolist())
    meta = {
        "source": "ArSL21L (arbml) / ArASL - Arabic sign language letters, CC BY 4.0",
        "best_model": best, "scores": scores,
        "accuracy_held_out": scores[best],
        "n_images_total": total, "n_detected": detected,
        "detection_rate": detected / total if total else 0.0,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "n_classes": len(classes), "per_class": per_class,
        "worst_classes": [{"class": c, **v} for c, v in worst],
        "samples_per_class": dict(counts),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = out or (MODELS_DIR / "dataset_model.joblib")
    joblib.dump({"model": model, "classes": classes, "meta": meta}, out)
    plot_confusion(cm, classes, MODELS_DIR / "dataset_confusion.png",
                   title="Confusion matrix - held-out images (ArSL21L)")
    (MODELS_DIR / "dataset_metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    if verbose:
        print(f"\nBest: {best}  accuracy {scores[best]:.4f} on {len(yte)} held-out images")
        print(f"MediaPipe detection: {detected}/{total} = {detected/total:.1%}")
        print("Worst classes by F1:", ", ".join(f"{c} ({v['f1']:.2f})" for c, v in worst))
        print(f"Saved -> {out}")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the letter model on ArSL21L features")
    ap.add_argument("--features", default="features_arsl21l.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args(argv)
    run(a.features, a.out, a.test_size)


if __name__ == "__main__":
    main()
