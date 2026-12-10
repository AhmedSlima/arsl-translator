import numpy as np

from arsl import dataset, train
from arsl.config import FEATURE_DIM
from arsl.features import build_features, normalize_hand
from arsl.smoothing import SentenceBuilder, SignSmoother
from arsl.synthetic import make_dataset
from arsl.vocab import load_vocab


def hand(seed=0):
    return np.random.default_rng(seed).normal(0, 1, (21, 3)).astype(np.float32)


def test_features_shape_and_empty():
    assert build_features([]).shape == (FEATURE_DIM,)
    assert not build_features([]).any()
    assert build_features([("Right", hand())]).shape == (FEATURE_DIM,)


def test_features_ignore_position_and_scale():
    p = hand()
    a = normalize_hand(p)
    b = normalize_hand(p * 3.7 + np.array([120, -40, 5]))
    assert np.allclose(a, b, atol=1e-5)


def test_two_hands_order_independent():
    a, b = hand(1), hand(2) + np.array([500, 0, 0])
    f1 = build_features([("Left", a), ("Right", b)])
    f2 = build_features([("Right", b), ("Left", a)])
    assert np.allclose(f1, f2)


def test_smoother_commits_once_then_rearms():
    s = SignSmoother(window=12, hold=9, min_conf=0.7)
    out = [s.update("hello", 0.95) for _ in range(30)]
    assert out.count("hello") == 1
    for _ in range(6):
        s.update(None, 0.0)
    out = [s.update("hello", 0.95) for _ in range(12)]
    assert out.count("hello") == 1


def test_smoother_ignores_low_confidence_and_neutral():
    s = SignSmoother()
    assert all(s.update("yes", 0.4) is None for _ in range(30))
    assert all(s.update("_none", 0.99) is None for _ in range(30))


def test_sentence_letters_join_words_separate():
    b = SentenceBuilder()
    b.add("مرحبا")
    b.add("م", "letter")
    b.add("ن", "letter")
    b.add("شكرا")
    assert b.text == "مرحبا من شكرا"
    b.undo()
    assert b.last_word == "من"


def test_vocab_loads():
    v = load_vocab()
    assert v[0].kind == "neutral" and len({s.id for s in v}) == len(v)


def test_train_pipeline_on_synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    labels = ["a", "b", "c"]
    data = tmp_path / "d.csv"
    dataset.append_rows(make_dataset(labels, takes_per_label=4, frames_per_take=15), data)
    X, y, t = dataset.load(data)
    assert X.shape[1] == FEATURE_DIM and set(y) == set(labels)
    meta = train.run(data, tmp_path / "m.joblib", verbose=False)
    assert meta["held_out"] and max(meta["scores"].values()) > 0.9
    from arsl.predictor import SignPredictor
    p = SignPredictor(tmp_path / "m.joblib")
    label, conf = p.predict(X[0])
    assert label == y[0] and conf > 0.5


def test_delete_take(tmp_path):
    data = tmp_path / "d.csv"
    dataset.append_rows(make_dataset(["a"], 2, 5), data)
    _, _, t = dataset.load(data)
    assert dataset.delete_take("a", int(t[0]), data) == 5


def test_single_hand_slot_ignores_left_right_label():
    p = hand(3)
    assert np.allclose(build_features([("Left", p)]), build_features([("Right", p)]))
