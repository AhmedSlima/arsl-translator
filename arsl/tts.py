"""Arabic text-to-speech. Free: gTTS (needs internet once per phrase; the mp3 is cached, so a
pre-rendered demo works offline). Fallback: pyttsx3 with a locally installed Arabic voice."""
import hashlib
import queue
import threading
import time

from .config import CACHE_DIR


class Speaker:
    def __init__(self, lang="ar", cache_dir=CACHE_DIR / "tts", enabled=True):
        self.lang, self.dir, self.enabled = lang, cache_dir, enabled
        self.dir.mkdir(parents=True, exist_ok=True)
        self._q = queue.Queue(maxsize=3)
        self._mixer = None
        self.last_error = ""
        if enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def _path(self, text):
        return self.dir / (hashlib.sha1(f"{self.lang}:{text}".encode("utf-8")).hexdigest()[:16] + ".mp3")

    def render(self, text):
        """Make sure the mp3 for `text` exists. Returns its path or None if offline and uncached."""
        p = self._path(text)
        if p.exists():
            return p
        try:
            from gtts import gTTS
            gTTS(text=text, lang=self.lang).save(str(p))
            return p
        except Exception as e:  # no internet, blocked, etc.
            self.last_error = f"gTTS: {e}"
            return None

    def prerender(self, texts):
        ok = 0
        for t in texts:
            ok += self.render(t) is not None
        return ok

    def speak(self, text):
        if not (self.enabled and text.strip()):
            return
        try:
            self._q.put_nowait(text)
        except queue.Full:
            pass  # drop: never let speech lag behind the camera

    def _worker(self):
        while True:
            text = self._q.get()
            p = self.render(text)
            if p is not None and self._play(p):
                continue
            self._fallback(text)

    def _play(self, path):
        try:
            import pygame
            if self._mixer is None:
                pygame.mixer.init()
                self._mixer = pygame.mixer
            self._mixer.music.load(str(path))
            self._mixer.music.play()
            while self._mixer.music.get_busy():
                time.sleep(0.05)
            return True
        except Exception as e:
            self.last_error = f"pygame: {e}"
            return False

    def _fallback(self, text):
        try:
            import pyttsx3
            eng = pyttsx3.init()
            for v in eng.getProperty("voices"):
                if "arab" in (v.name + str(v.languages)).lower() or "ar-" in v.id.lower():
                    eng.setProperty("voice", v.id)
                    break
            eng.say(text)
            eng.runAndWait()
        except Exception as e:
            self.last_error = f"pyttsx3: {e}"
