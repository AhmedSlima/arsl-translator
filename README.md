# ArSL Translator | مترجم لغة الإشارة العربية

Real-time Arabic sign language translator for the Computer Vision course.
Webcam -> **MediaPipe Hands** (21 landmarks per hand) -> small classifier (scikit-learn) -> Arabic text on screen + **spoken Arabic** (gTTS).
Pure Python, free, runs on a normal laptop, no GPU, no model training from scratch.

الكاميرا تلتقط إيدك، MediaPipe بيطلّع نقاط اليد، موديل صغير يتعرف على الإشارة، والنظام يكتب الكلمة بالعربي ويقولها بصوت.

## What it does
- Recognises **static signs**: 11 common words (مرحبا، شكرا، نعم، لا، من فضلك، أنا، أحبك، ساعدني، ماء، سلام، تمام) and 4 letters (أ، ب، م، ن). You can change the list in `vocabulary.json`.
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
python -m pytest -q             # 9 tests should pass
```

## Use it (4 steps)
1. **Voice files, once, with internet:** `python -m arsl tts` (caches the Arabic audio, so the demo can run offline).
2. **Record your signs:** `python -m arsl collect`
   - `n` / `p` change the sign, `SPACE` records a take (120 frames, about 4 seconds), `x` deletes the last take, `q` quits.
   - Record the `لا إشارة` class too (hand relaxed or no hand): it teaches the model when nothing is being signed.
   - **Record at least 4 takes per sign**, changing the angle and distance a little each time. Let both team members record: it makes the model work for different hands.
   - Choose signs that look clearly different from each other. For the words, the hints in `vocabulary.json` are only suggestions; use the real signs from the Arabic Sign Language dictionary if you prefer. The model learns whatever you record.
3. **Train:** `python -m arsl train`. It compares SVM, Random Forest and a small neural net on held-out takes, keeps the best, and writes `models/sign_model.joblib`, `models/metrics.json` and `models/confusion_matrix.png`.
4. **Run:** `python -m arsl live`
   - `SPACE` speak the sentence, `s` last word, `BACKSPACE` undo, `c` clear, `m` mute, `q` quit.
   - Hold a sign steadily for about 0.3 seconds until the green bar fills.
   - Drop your hand between two identical words.

Use `--camera 1` if the wrong camera opens, `--min-conf 0.8` for stricter recognition, `--no-speak-each` to speak only on SPACE.

No camera yet? `python -m arsl synthetic` makes fake data so you can check the pipeline runs. It says nothing about real accuracy; do not use it in the demo.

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
