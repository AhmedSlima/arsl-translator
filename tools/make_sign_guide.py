"""Draws a simple picture of every sign in vocabulary.json (stylised hand) and builds docs/signs/*.png + SIGNS_GUIDE.pdf."""
import json, sys, glob, os
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, ".")
from arsl.arabic_text import _font  # noqa
FONT = os.environ.get("ARSL_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
SKIN, EDGE = (236, 190, 150), (120, 80, 55)
def F(s): return ImageFont.truetype(FONT, s)
def ar(d, xy, t, size, fill=(20, 20, 20), anchor="ma"):
    d.text(xy, t, font=F(size), fill=fill, anchor=anchor, direction="rtl", language="ar")

def hand(fingers, ok=False, size=300, flat_thumb=False):
    """fingers = [thumb,index,middle,ring,pinky], 1=extended 0=folded. Palm facing viewer, pointing up."""
    S = size; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    pw, ph = S * 0.40, S * 0.34; px, py = S / 2 - pw / 2, S * 0.60 - ph / 2 + S*0.08
    xs = [px + pw * f for f in (0.12, 0.37, 0.62, 0.87)]; lens = [0.34, 0.40, 0.37, 0.28]; fw = pw * 0.2
    for i in range(4):
        e = fingers[i + 1]; L = S * lens[i] if e else S * 0.12
        if ok and i == 0: L = S * 0.20
        x = xs[i]
        d.rounded_rectangle([x - fw / 2, py - L, x + fw / 2, py + ph * 0.3], fw / 2, SKIN, EDGE, 3)
    d.rounded_rectangle([px, py, px + pw, py + ph], 30, SKIN, EDGE, 3)
    # thumb on the left side of the picture
    if fingers[0]:
        if ok: d.line([px + 5, py + ph * 0.5, px - S*0.02, py - S*0.12, xs[0] , py - S*0.18], fill=EDGE, width=int(fw*1.0)+6); d.line([px + 5, py + ph * 0.5, px - S*0.02, py - S*0.12, xs[0], py - S*0.18], fill=SKIN, width=int(fw*1.0))
        else: d.line([px + 8, py + ph * 0.75, px - S * 0.12, py + ph * 0.25, px - S * 0.15, py - S * 0.08], fill=EDGE, width=int(fw)+6); d.line([px + 8, py + ph * 0.75, px - S * 0.12, py + ph * 0.25, px - S * 0.15, py - S * 0.08], fill=SKIN, width=int(fw))
    else:
        d.rounded_rectangle([px + pw*0.1, py + ph*0.35, px + pw*0.7, py + ph*0.6], 14, SKIN, EDGE, 3)
    if ok:
        d.ellipse([xs[0] - S*0.07, py - S*0.28, xs[0] + S*0.07, py - S*0.12], outline=(220, 40, 40), width=5)
    return im

def thumbs_up(size=300):
    S = size; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([S*.25, S*.42, S*.75, S*.85], 40, SKIN, EDGE, 3)
    for k in range(4): d.rounded_rectangle([S*.25 + k*S*.125, S*.42, S*.25 + (k+1)*S*.125, S*.58], 14, SKIN, EDGE, 3)
    d.rounded_rectangle([S*.30, S*.10, S*.42, S*.50], 20, SKIN, EDGE, 3)
    return im

def paste(canvas, im, cx, cy, angle=0, flip=False):
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if angle: im = im.rotate(angle, expand=True, resample=Image.BICUBIC)
    canvas.paste(im, (int(cx - im.width / 2), int(cy - im.height / 2)), im)

def figure(sign):
    W = H = 340; c = Image.new("RGBA", (W, H), (255, 255, 255, 255)); d = ImageDraw.Draw(c); i = sign["id"]
    A = [1,1,1,1,1]
    if i == "hello": paste(c, hand(A), 170, 175)
    elif i == "thanks": paste(c, hand(A), 170, 175, angle=-25); d.text((170, 320), "tilt hand forward / away from chin", font=F(12), fill=(90,90,90), anchor="mm")
    elif i == "yes": paste(c, thumbs_up(), 170, 175)
    elif i == "no": paste(c, hand([0,1,0,0,0]), 170, 175)
    elif i == "please": paste(c, hand(A, size=240), 95, 175, angle=-12, flip=True); paste(c, hand(A, size=240), 245, 175, angle=12)
    elif i == "me":
        paste(c, hand([0,1,0,0,0], size=240), 110, 150, angle=-50); d.ellipse([230, 190, 330, 290], fill=(200, 220, 255), outline=(60,90,160), width=3); d.text((280, 240), "chest", font=F(14), fill=(40,60,120), anchor="mm")
    elif i == "love": paste(c, hand([1,1,0,0,1]), 170, 175)
    elif i == "help":
        d.rounded_rectangle([60, 215, 290, 275], 24, SKIN, EDGE, 3); d.text((175, 295), "flat palm (below)", font=F(12), fill=(90,90,90), anchor="mm")
        paste(c, hand([0,0,0,0,0], size=170), 175, 160)
    elif i == "water": paste(c, hand([0,1,1,1,0]), 170, 175)
    elif i == "peace": paste(c, hand([0,1,1,0,0]), 170, 175)
    elif i == "ok": paste(c, hand([1,0,1,1,1], ok=True), 170, 175)
    else:
        d.rounded_rectangle([40, 70, 300, 270], 20, (245, 245, 245), (180,180,180), 2)
        ar(d, (170, 90), sign["ar"], 90, (150, 150, 150)); d.text((170, 235), "see official ArSL alphabet chart", font=F(13), fill=(100,100,100), anchor="mm")
    return c.convert("RGB")

def card(sign, real=None):
    W, H = 760, 500; c = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(c)
    d.rectangle([0, 0, W - 1, H - 1], outline=(190, 190, 190), width=2)
    c.paste(figure(sign), (15 if real is not None else (W-340)//2, 85))
    if real is not None:
        r = real.copy(); r.thumbnail((330, 300)); c.paste(r, (405, 90)); d.text((575, 400), "real photo + detected points", font=F(13), fill=(90, 90, 90), anchor="mm")
    ar(d, (W - 20, 18), sign["ar"], 54, (10, 60, 120), anchor="ra")
    d.text((W//2, 478), 'schematic drawing - the real ArSL dictionary sign wins if different', font=F(12), fill=(130,130,130), anchor='mm'); d.text((20, 22), f"{sign['id']}   [{sign['kind']}]", font=F(22), fill=(80, 80, 80))
    ar(d, (W // 2, 440), sign["hint"], 22, (30, 30, 30))
    return c

if __name__ == "__main__":
    import cv2
    from arsl.hand_tracker import HandTracker
    t = HandTracker(max_hands=1, detection=0.5)
    real = {"hello": "Right_Hand_Palm", "love": "I_love_you_gesture", "peace": "Peace_Sign_jpg", "ok": "US_Navy_100504"}
    vocab = json.load(open("vocabulary.json"))["signs"]; cards = []
    for s in vocab:
        r = None
        if s["id"] in real:
            img = cv2.imread(glob.glob("/tmp/photos/" + real[s["id"]] + "*.jpg")[0]); t.draw(img, t.process(img))
            r = Image.fromarray(img[:, :, ::-1])
        cd = card(s, r); cd.save(f"docs/signs/{s['id']}.png"); cards.append(cd)
    pages = []
    for k in range(0, len(cards), 4):
        p = Image.new("RGB", (1600, 1000), "white")
        for j, cd in enumerate(cards[k:k + 4]): p.paste(cd, (30 + (j % 2) * 780, 0 + (j // 2) * 500))
        pages.append(p)
    pages[0].save("docs/SIGNS_GUIDE.pdf", save_all=True, append_images=pages[1:], resolution=130)
    pages[0].save("/tmp/guide_p1.png"); print(len(cards), "cards")
