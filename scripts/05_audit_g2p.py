#!/usr/bin/env python3
"""Audit Tamil phones against Kokoro's 178-id phoneme vocabulary -- ROUTE C ONLY.

    python scripts/05_audit_g2p.py                       # static audit
    python scripts/05_audit_g2p.py --words words.txt \
        --g2p espeak --out g2p_report.json               # real espeak-ta output

The key finding: Kokoro's vocab (inherited by Paradee AND Mithi) has `ɻ`, `ɳ`,
`ʈ`, `ɾ`, `ʋ`, `ː`, but NOT `ɭ` (ள). Mithi therefore aliases ɭ -> l, merging
ள with ல. A Route-C student must extend its embedding table instead.

Routes A (Indic Tiny TTS / Matcha) and B (Kuyil / PiVo) avoid this entirely:
their input is Tamil characters or a dedicated 74-phone Tamil set, so ள is a
first-class token and no eSpeak is involved. Prefer those routes.

Static mode has no dependencies. G2P mode needs misaki + espeak-ng (GPL-3.0,
dev only -- do not ship it at inference).
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

# Kokoro-82M vocab, as shipped in Mithi Tiny's config.json.
KOKORO_VOCAB = set(
    ";:,.!?—…\"()“”"                      # punctuation
    " ̃ʣʥʦʨᵝꭧ"                            # space, diacritics, affricates
    "AIOQSTWYᵊ"                           # uppercase + schwa
    "abcdefhijklmnopqrstuvwxyz"             # lowercase (note: no plain 'g')
    "ɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔ"
    "ˈˌːʰʲ↓→↗↘ᵻ"                          # suprasegmentals + tones
)
KOKORO_VOCAB.discard(" ")

# Tamil contrasts a front end must preserve. "required" = a meaning-bearing
# phoneme of standard Tamil; add every MISSING one to the student's vocab.
TAMIL_PHONES = {
    "ɭ": ("ள", "retroflex lateral approximant", "required"),
    "ɻ": ("ழ", "retroflex approximant", "required"),
    "ɳ": ("ண", "retroflex nasal", "required"),
    "ʈ": ("ட", "retroflex stop", "required"),
    "ɖ": ("ட (voiced)", "voiced retroflex stop", "recommended"),
    "ɽ": ("ற (intervocalic)", "retroflex flap", "recommended"),
    "ɾ": ("ர", "alveolar tap", "required"),
    "ʋ": ("வ", "labiodental approximant", "required"),
    "ɲ": ("ஞ", "palatal nasal", "required"),
    "ŋ": ("ங", "velar nasal", "required"),
    "ː": ("ஆ/ஈ/ஊ ...", "vowel length", "required"),
    "ɨ": ("இ/ஈ variant", "central high vowel", "recommended"),
    "ʉ": ("உ/ஊ variant", "central rounded vowel", "recommended"),
}

# Mithi Tiny's own alias table (run.py / frontend.py). These are lossy.
MITHI_ALIASES = {"ɭ": "l", "ʉ": "u", "\u0329": "", "+": ""}

EXTRA_NOTES = [
    "Consonant gemination (ற்ற, ண்ண, ல்ல, ட்ட) changes closure duration; give "
    "geminates their own token or a length mark, not a doubled phone.",
    "Vowel length is phonemic in Tamil (அ/ஆ, இ/ஈ, எ/ஏ, ஒ/ஓ); never let the G2P drop ː.",
    "Grantha letters ஜ ஸ ஷ ஹ க்ஷ and ஸ்ரீ need lexicon + G2P coverage.",
    "ெ / ே / ை / ௌ and ஃ (aaytham) need normaliser rules.",
]


def static_audit():
    rows = []
    for ph, (letter, desc, need) in TAMIL_PHONES.items():
        present = all(c in KOKORO_VOCAB for c in ph)
        rows.append({"phone": ph, "tamil": letter, "description": desc,
                     "importance": need, "in_kokoro_vocab": present,
                     "mithi_alias": MITHI_ALIASES.get(ph)})
    return {
        "kokoro_vocab_size": len(KOKORO_VOCAB),
        "phones": rows,
        "missing_required": [r["phone"] for r in rows
                             if not r["in_kokoro_vocab"] and r["importance"] == "required"],
        "missing_recommended": [r["phone"] for r in rows
                               if not r["in_kokoro_vocab"] and r["importance"] == "recommended"],
        "lossy_aliases": {k: v for k, v in MITHI_ALIASES.items()
                          if k not in KOKORO_VOCAB and v is not None},
        "extra_notes": EXTRA_NOTES,
        "recommendation": "Extend the student phoneme embedding table with the "
                          "missing phones (at minimum ɭ). Train a learned Tamil G2P "
                          "(Paradee-style, <=1M params, ONNX) so espeak-ng is not "
                          "shipped at inference.",
    }


def g2p_audit(words_file: str, lang: str = "ta"):
    from misaki import espeak
    g = espeak.EspeakG2P(language=lang)
    words = [unicodedata.normalize("NFC", w.strip())
             for w in Path(words_file).read_text(encoding="utf-8").splitlines() if w.strip()]
    oov, counts, affected = Counter(), Counter(), []
    for w in words:
        ps = g(w)[0]
        for c in ps:
            counts[c] += 1
            if c not in KOKORO_VOCAB:
                oov[c] += 1
        if "ɭ" in ps or "ள" in w:
            affected.append({"word": w, "phonemes": ps})
    return {
        "words": len(words),
        "phoneme_chars": sum(counts.values()),
        "oov_rate": round(sum(oov.values()) / max(sum(counts.values()), 1), 4),
        "oov_chars": dict(oov.most_common()),
        "top_phones": dict(counts.most_common(25)),
        "ள_words": len(affected),
        "ள_examples": affected[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words", help="one Tamil word per line")
    ap.add_argument("--g2p", choices=["espeak"], default=None)
    ap.add_argument("--lang", default="ta")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = static_audit()
    if args.g2p == "espeak":
        if not args.words:
            ap.error("--g2p espeak needs --words")
        report["espeak_audit"] = g2p_audit(args.words, args.lang)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
