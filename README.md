# ArSL Translator | مترجم لغة الإشارة العربية

Real-time Arabic sign language translator for the Computer Vision course.
Webcam -> **MediaPipe Hands** (21 landmarks per hand) -> small classifier (scikit-learn) -> Arabic text on screen + **spoken Arabic** (gTTS).
Pure Python, free, runs on a normal laptop, no GPU, no model training from scratch.

الكاميرا تلتقط إيدك، MediaPipe بيطلّع نقاط اليد، موديل صغير يتعرف على الإشارة، والنظام يكتب الكلمة بالعربي ويقولها بصوت.

## What it does
- Ships a model trained on a public dataset that recognises the **32 letters** of the Arabic alphabet (`vocabulary_letters.json`). Letters are joined into words on screen, so the app spells what you sign.
- Also supports **recorded word signs**: 11 common words (مرحبا، شكرا، نعم، لا، من فضلك، أنا، أحبك، ساعدني، ماء، سلام، تمام) that you record yourself with `python -m arsl collect`. That is a separate model you train on your own hands.
- Supports one hand or two hands.
- Builds a sentence on screen, speaks each word when it is accepted, and speaks the full sentence on SPACE.
- Includes the data collection tool, training with an honest test split, a confusion matrix, and unit tests.

## Setup (Windows / macOS / Linux)
Python 3.9 to 3.12 (3.10 or 3.11 recommended; MediaPipe 0.10.14 does not support 3.13).

```bash
git clone https://github.com/AhmedSlima/arsl-translator.git
cd arsl-translator
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python -m pytest -q             # 10 tests should pass
```

## Use it
1. **Voice files, once, with internet:** `python -m arsl tts` (caches the Arabic audio, so the demo can run offline).
   The shipped dataset model is already trained, so you can go straight to step 4 and sign letters with the camera.
2. **Record your signs:** `python -m arsl collect`
   - `n` / `p` change the sign, `SPACE` records a take (120 frames, about 4 seconds), `x` deletes the last take, `q` quits.
   - Record the `لا إشارة` class too (hand relaxed or no hand): it teaches the model when nothing is being signed.
   - **Record at least 4 takes per sign**, changing the angle and distance a little each time. Let both team members record: it makes the model work for different hands.
   - Choose signs that look clearly different from each other. For the words, the hints in `vocabulary.json` are only suggestions; use the real signs from the Arabic Sign Language dictionary if you prefer. The model learns whatever you record.
3. **Train:** `python -m arsl train`. It compares SVM, Random Forest and a small neural net on held-out takes, keeps the best, and writes `models/sign_model.joblib`, `models/metrics.json` and `models/confusion_matrix.png`.
4. **Run:** `python -m arsl live` (uses the dataset letter model by default; add `--model models/sign_model.joblib` to run a word model you trained yourself)
   - `SPACE` speak the sentence, `s` last word, `BACKSPACE` undo, `c` clear, `m` mute, `q` quit.
   - Hold a sign steadily for about 0.3 seconds until the green bar fills.
   - Drop your hand between two identical words.

Use `--camera 1` if the wrong camera opens, `--min-conf 0.8` for stricter recognition, `--no-speak-each` to speak only on SPACE.

No camera yet? `python -m arsl synthetic` makes fake data so you can check the pipeline runs. It says nothing about real accuracy; do not use it in the demo.


## Dataset-trained letter model (the one that ships)

`models/dataset_model.joblib` is trained on a **public** Arabic sign-language letters dataset, not on
signs recorded with a webcam, so the numbers below are reproducible on any machine:

| | |
|---|---|
| Dataset | [ArSL21L](https://huggingface.co/datasets/arbml/ArSL21L) (CC BY 4.0), a mirror of the ArASL / ArSL2018 database (Mendeley, DOI 10.17632/y7pckrw6z2.1) |
| Images | 14,202 RGB, 416x416, 32 Arabic letters |
| MediaPipe found a hand in | 13,810 (97.2%) - the rest are recorded with `det=0` and not used |
| Train / held-out test | 11,048 / 2,762 images (stratified 80/20) |
| Models compared | MLP **96.16%**, LogisticRegression 91.42%, RandomForest 91.20% |
| Shipped model | MLP (128, 64) on the 129-number feature vector |

Reproduce it:

```bash
python tools/fetch_arsl21l.py                      # 846 MB download, then feature extraction (~5 min on 1 CPU)
python -m arsl.train_dataset --features features_arsl21l.csv
python tools/make_results_pdf.py                    # rebuilds docs/RESULTS_AR.pdf from the metrics
```

Worst classes by F1: `ya` 0.91, `toot` 0.92, `gaaf` 0.93, `fa` 0.93, `laam` 0.94, `zay` 0.94.
Per-class numbers and the confusion matrix are in `models/dataset_metrics.json` and
`models/dataset_confusion.png`. The Arabic report is `docs/RESULTS_AR.pdf`.

**This model recognises letters, not words.** The 11 word signs in `vocabulary.json` are a second,
separately recorded model (`python -m arsl collect` then `python -m arsl train`). The two are not the
same model and the report says so.

## Project layout
```
arsl/
  hand_tracker.py  MediaPipe Hands wrapper
  features.py      landmarks -> 129 numbers, independent of hand position and size
  collect.py       data collection UI
  dataset.py       CSV storage (label, take, features)
  train.py         3 models, take-based test split, report + confusion matrix
  predictor.py     loads the model, returns (sign, confidence)
  smoothing.py     voting window, accept-once logic, sentence builder
  tts.py           Arabic speech (gTTS + cache, pyttsx3 fallback)
  arabic_text.py   draws Arabic correctly on OpenCV frames (OpenCV cannot)
  live.py          the live app
vocabulary.json    signs, Arabic text, hints
docs/              discussion guide (Arabic) and design notes
tests/             unit tests
```

## Limits (be honest in the discussion)
- Static signs only. Signs that need motion (most of real ArSL) are a natural extension: feed a sequence of 30 frames to an LSTM or 1D-CNN.
- Works best with good light, one person, hand fully inside the frame.
- Accuracy depends on your recorded data. It is a course prototype, not a certified translator.
- Speech needs internet the first time a phrase is spoken (then it is cached).

## Credits
MediaPipe Hands (Google), OpenCV, scikit-learn, gTTS, Pillow, arabic-reshaper, python-bidi.
