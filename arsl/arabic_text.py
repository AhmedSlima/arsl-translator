"""OpenCV cannot draw Arabic. Shape + reorder the text, then draw it with Pillow and a real font."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:  # still works, but Arabic would look disconnected
    arabic_reshaper = None

FONT_CANDIDATES = [
    os.environ.get("ARSL_FONT", ""),
    str(Path(__file__).resolve().parent.parent / "fonts" / "arabic.ttf"),
    "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


HAS_RAQM = features.check("raqm")   # Pillow's own Arabic shaping engine (bundled in Windows wheels)


def shape(text):
    if HAS_RAQM:
        return text   # raqm shapes and orders RTL text itself; doing it twice scrambles the text
    if arabic_reshaper is None:
        return text
    return get_display(arabic_reshaper.reshape(text))


@lru_cache(maxsize=16)
def _font(size):
    for p in FONT_CANDIDATES:
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_text(frame_bgr, text, xy, size=32, color=(255, 255, 255), anchor="la"):
    """Draw (Arabic or any) text on a BGR frame in place. color is BGR. Returns the frame."""
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    ImageDraw.Draw(img).text(xy, shape(text), font=_font(size), fill=color[::-1], anchor=anchor,
                                **({"direction": "rtl", "language": "ar"} if HAS_RAQM else {}))
    frame_bgr[:] = np.asarray(img)[:, :, ::-1]
    return frame_bgr
