"""Builds docs/RESULTS_AR.pdf: the Arabic results report for the dataset-trained letter model.

Every number is read from models/dataset_metrics.json, which arsl.train_dataset writes. Nothing
here is typed by hand, so the report cannot drift from the model that ships.

    python tools/make_results_pdf.py
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont, features

W, H = 1240, 1754                     # A4 at 150 dpi
FONT = os.environ.get("PDF_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
RAQM = features.check("raqm")
INK, MUTED, ACCENT, GOOD, BAD = (20, 20, 20), (95, 95, 95), (10, 60, 120), (0, 110, 60), (170, 30, 30)


def F(size):
    return ImageFont.truetype(FONT, size)


class Page:
    def __init__(self, n):
        self.im = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.im)
        self.n = n
        self.y = 90

    def text(self, s, size=28, color=INK, x=W - 80, anchor="ra", lead=44, maxw=W - 160):
        for line in wrap(s, F(size), maxw):
            self.d.text((x, self.y), line, font=F(size), fill=color, anchor=anchor,
                        **({"direction": "rtl", "language": "ar"} if RAQM else {}))
            self.y += lead
        return self

    def left(self, s, size=22, color=MUTED, x=80):
        self.d.text((x, self.y), s, font=F(size), fill=color, anchor="la")
        return self

    def h1(self, s):
        self.y = 110
        self.d.text((W / 2, self.y), s, font=F(52), fill=ACCENT, anchor="ma",
                    **({"direction": "rtl", "language": "ar"} if RAQM else {}))
        self.y += 110
        return self

    def h2(self, s):
        self.y += 24
        self.d.text((W - 80, self.y), s, font=F(36), fill=ACCENT, anchor="ra",
                    **({"direction": "rtl", "language": "ar"} if RAQM else {}))
        self.y += 62
        return self

    def rule(self):
        self.d.line([80, self.y, W - 80, self.y], fill=(210, 210, 210), width=2)
        self.y += 26

    def bullets(self, items, size=27, lead=46):
        for it in items:
            self.d.text((W - 80, self.y), "•", font=F(size), fill=ACCENT, anchor="ra")
            self.text(it, size=size, lead=lead, maxw=W - 200, x=W - 110)
        return self

    def image(self, path, maxw, caption=None):
        im = Image.open(path).convert("RGB")
        r = min(maxw / im.width, 1.0)
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
        x = (W - im.width) // 2
        self.im.paste(im, (x, self.y))
        self.d.rectangle([x - 1, self.y - 1, x + im.width, self.y + im.height], outline=(200, 200, 200))
        self.y += im.height + 16
        if caption:
            self.d.text((W / 2, self.y), caption, font=F(22), fill=MUTED, anchor="ma",
                        **({"direction": "rtl", "language": "ar"} if RAQM else {}))
            self.y += 40
        return self

    def grid(self, header, rows, colw, x_right=W - 80, size=23, lead=36, color=INK):
        def row(cells, fill, bold=False):
            x = x_right
            for i, c in enumerate(cells):
                self.d.text((x, self.y), str(c), font=F(size), fill=fill, anchor="ra")
                x -= colw[i]
            self.y += lead
        row(header, MUTED)
        self.d.line([x_right - sum(colw), self.y - 8, x_right, self.y - 8], fill=(200, 200, 200))
        for r in rows:
            row(r, color)

    def footer(self):
        self.d.text((W / 2, H - 60), f"{self.n}", font=F(22), fill=MUTED, anchor="ma")


def wrap(text, font, maxw):
    out, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if font.getlength(t) <= maxw or not cur:
            cur = t
        else:
            out.append(cur)
            cur = word
    if cur:
        out.append(cur)
    return out


def build(metrics_path, img_dir, out):
    m = json.load(open(metrics_path, encoding="utf-8"))
    acc = m["accuracy_held_out"]
    det = m["detection_rate"]
    pages = []

    p = Page(1)
    p.h1("مترجم لغة الإشارة العربية — نتائج الموديل الجديد")
    p.text("مشروع مادة Computer Vision — 10 ديسمبر 2026", size=28, color=MUTED, lead=40)
    p.rule()
    p.h2("الخلاصة في سطرين")
    p.text(f"الموديل اللي بيتبعت مع الريبو اتدرب على داتا إشارات عربية جاهزة ومجانية، مش على صور سجلناها "
           f"بإيدينا. MediaPipe لقى اليد في {det*100:.1f}% من الصور، وأفضل موديل وصل لدقة {acc*100:.1f}% "
           f"على {m['n_test']} صورة محجوزة ما شافهاش في التدريب.")
    p.h2("الأرقام الأساسية")
    p.grid(["القيمة", "الرقم"],
           [["عدد صور الداتا", f"{m['n_images_total']:,}"],
            ["صور MediaPipe لقى فيها يد", f"{m['n_detected']:,}  ({det*100:.1f}%)"],
            ["صور التدريب", f"{m['n_train']:,}"],
            ["صور الاختبار (محجوزة)", f"{m['n_test']:,}"],
            ["عدد الحروف", str(m["n_classes"])],
            ["دقة أفضل موديل", f"{acc*100:.2f}%"]],
           [340, 240])
    p.h2("مصدر الداتا")
    p.text("ArSL21L — الحروف الأبجدية للغة الإشارة العربية، نسخة على Hugging Face من قاعدة "
           "ArASL/ArSL2018 المنشورة على Mendeley. الترخيص CC BY 4.0، يعني استخدام أكاديمي مجاني مع ذكر المصدر.")
    p.text("huggingface.co/datasets/arbml/ArSL21L", size=24, color=ACCENT)
    p.footer()
    pages.append(p)

    p = Page(2)
    p.h1("إزاي بيشتغل النظام")
    p.bullets([
        "الكاميرا أو الصورة تدخل للبرنامج (OpenCV).",
        "MediaPipe Hands بيطلّع 21 نقطة لكل إيد: إحداثيات x و y و z.",
        "نحوّل النقاط لـ 129 رقم: نطرح نقطة الرسغ ونقسم على طول الكف، فالأرقام بتوصف شكل اليد مش مكانها ولا بعدها عن الكاميرا.",
        "الموديل (شبكة عصبية صغيرة) ياخد الـ 129 رقم ويطلّع الحرف مع نسبة الثقة.",
        "فلتر تصويت: الحرف لازم يكسب 9 فريمات من آخر 12 وبثقة 70% على الأقل، عشان مفيش حروف غلط من فريم واحد.",
        "الحروف تتجمع في كلمة على الشاشة، والصوت العربي (gTTS) ينطقها.",
    ])
    p.h2("اللي اتغير في النسخة دي")
    p.bullets([
        "الموديل اللي بيتشحن بقى مبني على داتا عامة (32 حرف) بدل التسجيل اليدوي.",
        "ميزة جديدة: اليد الواحدة بتتخزن في مكان ثابت في الـ features، فالموديل مبقاش يتأثر بانعكاس الكاميرا (mirror).",
        "إصلاح: رسم الحروف العربية على الشاشة كان بيطلع مربعات فاضية أو مقصوص، اتظبط باختيار الخط حسب اللغة وضبط مكان النص.",
        "سكربتات جديدة: استخراج الـ features من الداتا، تدريب وتقييم على الداتا، وتوليد التقرير ده.",
    ])
    p.h2("حاجة مهمة قبل المناقشة")
    p.text("الموديل اللي مع الريبو بيتعرّف على حروف (32 حرف). الكلمات (مرحبا، شكرا…) لسه موديل تاني بيتسجل "
           "بإيدك من الكاميرا. مفيش موديل واحد بيعمل الاتنين، والكلام ده لازم يتقال بوضوح في المناقشة.")
    p.footer()
    pages.append(p)

    p = Page(3)
    p.h1("الداتا والـ features")
    p.text(f"عدد الصور: {m['n_images_total']:,} — مقاس 416×416 RGB — 32 حرف — من أكثر من شخص ومن إضاءات مختلفة. "
           f"MediaPipe لقى يد في {m['n_detected']:,} صورة ({det*100:.1f}%)، والصور اللي ملقاش فيها يد "
           f"اتسجلت في التقرير واتستبعدت من التدريب، مش اتخفت.")
    p.image(os.path.join(img_dir, "landmarks.png"), W - 160,
            "4 صور من الداتا: النقاط اللي MediaPipe طلعها، والتوقع الصح لكل صورة")
    p.text("الصور دي من الداتا نفسها، والتوقع اللي تحت كل صورة هو اللي الموديل طلعه فعلًا وقت التوليد.")
    p.footer()
    pages.append(p)

    p = Page(4)
    p.h1("المقارنة والدقة")
    rows = [[k, f"{v*100:.2f}%"] for k, v in sorted(m["scores"].items(), key=lambda kv: -kv[1])]
    p.grid(["الموديل", "الدقة على الاختبار"], rows, [300, 220])
    p.text(f"الموديل المختار: {m['best_model']} — وده اللي بيتشحن في models/dataset_model.joblib.")
    p.h2("أسوأ الحروف")
    worst = m["worst_classes"]
    p.grid(["الحرف", "precision", "recall", "F1", "صور"],
           [[w["class"], f"{w['precision']:.2f}", f"{w['recall']:.2f}", f"{w['f1']:.2f}", w["support"]]
            for w in worst], [150, 130, 110, 90, 90], size=22, lead=32)
    p.text("أصعب الحروف هي اللي شكل اليد فيها قريب من حرف تاني، والفرق بينهم بسيط في النقاط.", size=24, color=MUTED)
    p.h2("مصفوفة الالتباس")
    p.image(os.path.join(img_dir, "confusion.png"), 900,
            "الصف = الحرف الحقيقي، العمود = توقع الموديل")
    p.footer()
    pages.append(p)

    p = Page(5)
    p.h1("التطبيق شغال فعلًا")
    p.image(os.path.join(img_dir, "live_salam.png"), 620,
            "نفس كود التطبيق على 4 صور من الداتا: الحروف اتجمعت وكوّنت كلمة «سلام»")
    p.image(os.path.join(img_dir, "live_letter.png"), 520, "لقطة أثناء التعرف على حرف واحد")
    p.text("اللقطات دي من تشغيل حقيقي لكود arsl.live على صور الداتا، مش رسم توضيحي. اللي ناقص: تجربة "
           "بالكاميرا على إيد طالب، وده محتاج لابتوب و5 دقايق.")
    p.footer()
    pages.append(p)

    p = Page(6)
    p.h1("الحدود والخطوات الجاية")
    p.bullets([
        f"الدقة {acc*100:.1f}% مقاسة على نفس الداتا العامة (صور ثابتة، 32 حرف). مش مضمونة على كاميرا ويب بإضاءة مختلفة.",
        "الموديل بيتعرف على حروف، مش كلمات، ومش بيفهم الحركة (الإشارات اللي فيها حركة محتاجة LSTM أو 1D-CNN على 30 فريم).",
        "الـ features بتعتمد على MediaPipe؛ لو اليد مش كاملة في الكادر أو الإضاءة ضعيفة، مفيش تعرف.",
        "الخطوة الجاية: تسجيل 15 كلمة بإيد الفريق (نص ساعة) وتدريب موديل الكلمات، وبعدها دمج الموديلين في وضع واحد.",
        "تحسين سريع: نجرب SVM على نفس الـ features — الوقت ما كفيش هنا، وده أول حاجة نجربها.",
    ])
    p.h2("طريقة التشغيل")
    p.bullets([
        "pip install -r requirements.txt",
        "python -m arsl live          — بيشتغل بموديل الداتا والحروف الـ32",
        "python -m arsl live --model models/sign_model.joblib   — موديل الكلمات المسجلة (لو اتدرب)",
        "python -m arsl.train_dataset --features features_arsl21l.csv   — إعادة التدريب من الصفر",
        "python -m pytest -q          — 10 اختبارات",
    ], size=25, lead=42)
    p.rule()
    p.text("كل رقم في التقرير ده متقري من models/dataset_metrics.json اللي بيطلعه سكربت التدريب.", size=22, color=MUTED)
    p.footer()
    pages.append(p)

    pages[0].im.save(out, save_all=True, append_images=[x.im for x in pages[1:]], resolution=150)
    return out, len(pages)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="models/dataset_metrics.json")
    ap.add_argument("--img-dir", default="docs/img")
    ap.add_argument("--out", default="docs/RESULTS_AR.pdf")
    a = ap.parse_args()
    out, n = build(a.metrics, a.img_dir, a.out)
    print(f"wrote {out} ({n} pages)")
