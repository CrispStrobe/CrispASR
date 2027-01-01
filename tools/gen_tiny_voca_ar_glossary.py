#!/usr/bin/env python3
"""Build the Arabic vowel glossary that models/convert-tiny-voca-to-gguf.py bakes
into the Tiny-Voca GGUF (`tiny_voca.ar_glossary`).

The reference Tiny-Voca front end diacritises Arabic with the neural CATT model
(catt-tashkeel, Apache-2.0). The C++ runtime has no neural diacritizer, so it
looks bare words up in this glossary instead (see docs/tts.md "What is
approximated").

Sources
  * Word list: hermitdave/FrequencyWords, content/2018/ar/ar_full.txt
    (MIT; counts from OpenSubtitles). Only Arabic-script words of length >= 2.
  * Vowelization: catt-tashkeel==1.0.2 (Apache-2.0, abjadai/catt ed_model v2).

Output: UTF-8 TSV "bare<TAB>vowelled" lines; only rows whose marks-stripped
output equals the bare word are kept (the model never changes letters).

Usage:
    python tools/gen_tiny_voca_ar_glossary.py \
        --wordlist /path/to/ar_full.txt --limit 20000 \
        --output tools/tiny_voca_ar_glossary.tsv
"""
from __future__ import annotations

import argparse
import re
import sys

EXTRA = [
    "اجتماع", "فريق", "سيكون", "غدا", "مراجعة", "أرسلت", "رابط", "بريد", "ميل", "شريحة", "عرض", "مشروع",
    "مكتب", "هاتف", "رسالة", "موعد", "خطة", "تقرير", "ملف", "صورة", "فيديو", "تطبيق", "موقع", "حساب", "كلمة",
    "سر", "بحث", "نتيجة", "سؤال", "جواب", "مشكلة", "حل", "فكرة", "رأي", "خبر", "مقال", "كتاب", "درس", "جامعة",
    "مدرسة", "طالب", "أستاذ", "طبيب", "مهندس", "مبرمج", "شركة", "مدير", "عميل", "سعر", "وقت", "يوم", "أسبوع",
    "شهر", "سنة", "ساعة", "دقيقة", "صباح", "مساء", "ليل", "نهار", "اليوم", "أمس", "الآن", "هنا", "هناك",
    "جيد", "جديدة", "كبيرة", "صغيرة", "سريع", "بطيء", "سهل", "صعب", "مهم", "عادي", "ممكن", "مستحيل",
    "طبعا", "أكيد", "ربما", "لأن", "لكن", "حتى", "إذا", "عندما", "بعد", "قبل", "بين", "خلال", "حول", "ضد",
    "بدون", "مع", "على", "في", "من", "إلى", "عن", "أن", "إن", "كان", "يكون", "ليس", "لدينا", "عندي", "عندك",
    "نحن", "هم", "هي", "هو", "أنت", "أنا", "الذي", "التي", "الذين", "هذا", "هذه", "هؤلاء", "تلك", "ذلك",
    "كل", "بعض", "أي", "كيف", "ماذا", "لماذا", "متى", "أين", "هل", "نعم", "لا", "فلا", "تنس",
    "التسجيل", "الاجتماع", "الفريق", "المشروع", "الخطة", "الصورة", "الملف", "الرسالة", "المكتب",
    "الشركة",
]
MARKS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670"


def strip_marks(s: str) -> str:
    return "".join(c for c in s if c not in MARKS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wordlist", required=True, help="FrequencyWords ar_full.txt (word count per line)")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    words, seen = [], set()
    for w in EXTRA:
        if w not in seen:
            seen.add(w)
            words.append(w)
    with open(args.wordlist, encoding="utf-8") as f:
        for line in f:
            w = line.split(" ")[0]
            if re.fullmatch(r"[\u0621-\u064A\u0671]+", w) and len(w) >= 2 and w not in seen:
                seen.add(w)
                words.append(w)
            if len(words) >= args.limit:
                break

    try:
        from catt_tashkeel import CATTEncoderDecoder
    except ImportError:
        sys.exit("pip install catt-tashkeel==1.0.2 (pulls onnxruntime; --no-deps works with onnxruntime-cpu)")
    model = CATTEncoderDecoder()
    out = model.do_tashkeel_batch(words, batch_size=32, verbose=False)
    kept = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for w, o in zip(words, out):
            if o and strip_marks(o) == w:
                f.write(f"{w}\t{o}\n")
                kept += 1
    print(f"wrote {kept} of {len(words)} words to {args.output}")


if __name__ == "__main__":
    main()
