# Design notes

**Feature vector (129 floats).** Slot 0 = left-most hand, slot 1 = right-most hand (63 each: 21 points x,y,z, wrist-relative, divided by wrist-to-middle-knuckle distance), then 3 numbers for the wrist-to-wrist offset (zero if one hand). A single hand goes to the slot matching MediaPipe's Left/Right label. Frames are mirrored before tracking so the label matches what the signer sees.

**Why no rotation normalisation.** Palm orientation carries meaning in sign language (the same shape facing up or down can be a different sign), so it is kept.

**Evaluation.** Whole recording takes are held out (last ~25% per sign). Random frame-level splits leak because neighbouring frames are near-duplicates. Training adds Gaussian noise copies (sigma 0.02 in normalised units).

**Runtime decision logic.** Confidence >= 0.70 per frame, a sign must win 9 of the last 12 frames, is accepted once, and re-arms after 5 frames of no sign or after another sign.

**Speech.** gTTS renders mp3 per phrase into `cache/tts/` (hash of text); playback with pygame on a worker thread; queue capped at 3 so audio never lags the video.

**Arabic on screen.** OpenCV `putText` cannot render Arabic. Pillow draws it; if Pillow has the raqm engine it shapes RTL text itself, otherwise arabic-reshaper + python-bidi do it.
