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

HAS_RAQM = features.check("raqm")   # Pillow's own Arabic shaping engine

ARABIC_FONTS = [
    os.environ.get("ARSL_FONT", ""),
    str(Path(__file__).resolve().parent.parent / "fonts" / "arabic.ttf"),
    "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

LATIN_FONTS = [
    os.environ.get("ARSL_LATIN_FONT", ""),
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
]

ARABIC_RANGE = (0x0600, 0x06FF)


def is_arabic(text):
    return any(ARABIC_RANGE[0] <= ord(ch) <= ARABIC_RANGE[1] for ch in text)


def shape(text):
    if HAS_RAQM:
        return text   # raqm shapes and orders RTL text itself; doing it twice scrambles the text
    if arabic_reshaper is None:
        return text
    return get_display(arabic_reshaper.reshape(text))


@lru_cache(maxsize=64)
def _font(size, arabic=True):
    """Arabic needs a font that has the glyphs; the Latin UI text needs one that has ASCII.
    Mixing them in one string is what turns half the line into empty boxes."""
    for p in (ARABIC_FONTS if arabic else LATIN_FONTS):
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_text(frame_bgr, text, xy, size=32, color=(255, 255, 255), anchor="la"):
    """Draw (Arabic or any) text on a BGR frame in place. color is BGR. Returns the frame."""
    ar = is_arabic(text)
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    ImageDraw.Draw(img).text(xy, shape(text) if ar else text, font=_font(size, ar),
                             fill=color[::-1], anchor=anchor,
                             **({"direction": "rtl", "language": "ar"} if (HAS_RAQM and ar) else {}))
    frame_bgr[:] = np.asarray(img)[:, :, ::-1]
    return frame_bgr
