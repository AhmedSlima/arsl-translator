"""Train + compare 3 small classifiers on the collected landmarks, keep the best.

Frames inside one recording take are almost identical, so a random split would leak and give a
fake 100%. We hold out whole TAKES instead (the last ~25% of takes of every sign)."""
import argparse
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import dataset
from .config import DATA_PATH, MODEL_PATH, MODELS_DIR


def candidates(seed=0):
    return {
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed)),
        "random_forest": RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=600, random_state=seed)),
    }


def split_by_take(labels, takes, test_frac=0.25):
    test = np.zeros(len(labels), dtype=bool)
    for l in np.unique(labels):
        ts = list(dict.fromkeys(takes[labels == l].tolist()))   # takes in recording order
        if len(ts) < 2:
            continue
        n_test = max(1, int(round(len(ts) * test_frac)))
        test |= (labels == l) & np.isin(takes, ts[-n_test:])
    return ~test, test


def augment(X, y, copies=2, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(X + rng.normal(0, sigma, X.shape).astype(np.float32))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def plot_confusion(cm, classes, path, title="Confusion matrix (held-out takes)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(data=DATA_PATH, out=MODEL_PATH, verbose=True):
    X, y, takes = dataset.load(data)
    classes = sorted(np.unique(y).tolist())
    if len(classes) < 2:
        raise SystemExit("Need at least 2 signs in the dataset.")
    train_m, test_m = split_by_take(y, takes)
    held_out = bool(test_m.any())
    if not held_out:
        print("WARNING: every sign has only 1 take, so there is no honest test split. "
              "Record 3+ takes per sign (python -m arsl collect). Reporting train accuracy only.")
        train_m = test_m = np.ones(len(y), dtype=bool)
    Xtr, ytr = augment(X[train_m], y[train_m])
    results = {}
    for name, model in candidates().items():
        model.fit(Xtr, ytr)
        results[name] = accuracy_score(y[test_m], model.predict(X[test_m]))
        if verbose:
            print(f"{name:14s} accuracy on held-out takes: {results[name]:.3f}")
    best = max(results, key=results.get)
    model = candidates()[best]
    cm_model = candidates()[best].fit(Xtr, ytr)
    pred = cm_model.predict(X[test_m])
    report = classification_report(y[test_m], pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y[test_m], pred, labels=classes)
    Xall, yall = augment(X, y)
    model.fit(Xall, yall)                      # final model sees every take
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"best": best, "scores": results, "held_out": held_out, "n_samples": int(len(y)),
            "n_train": int(train_m.sum()), "n_test": int(test_m.sum())}
    joblib.dump({"model": model, "classes": classes, "meta": meta}, out)
    plot_confusion(cm, classes, MODELS_DIR / "confusion_matrix.png")
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps({**meta, "per_class": report}, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"\nBest: {best}. Saved model -> {out}")
        print(classification_report(y[test_m], pred, zero_division=0))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the sign classifier")
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--out", default=str(MODEL_PATH))
    a = ap.parse_args(argv)
    run(a.data, a.out)


if __name__ == "__main__":
    main()
