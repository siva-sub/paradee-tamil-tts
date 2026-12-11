#!/usr/bin/env python3
"""Tamil-aware ASR scoring: CER, fold WER/CER, merger-aware PER, confusion matrix.

WER alone is a bad metric for agglutinative Tamil: Kuyil's TTS card reports
2.7% CER but 17.2% WER on the *real recordings*. WER punishes a whole word for
one case-suffix character. So this scorer reports:

  * CER (primary)      -- NFC, punctuation/space normalisation, spaces removed
  * fold WER / CER     -- also folds case, punctuation, Tamil numerals, and
                          (optionally) Latin <-> Tamil-script loanword spellings
  * PER                -- weighted Tamil phoneme/akshara edit distance where
                          sounds speakers merge (ல/ள/ழ, ண/ந/ன, ர/ற, vowel
                          length) cost 0.25 instead of 1. Kili's insight:
                          separate "misheard" from "misspelled".
  * confusion matrix  -- which Tamil letters are actually substituted
  * per-bucket + paired bootstrap 95% CI between two systems

    python scripts/08_asr_eval.py --manifest eval.jsonl \
        --system student=out/student.jsonl \
        --system teacher=out/teacher.jsonl --out asr_report.json

Manifest rows: {id, text|spoken, bucket?}. System rows: {id, text|hyp}.
Stdlib only. Compare systems on the SAME clips with the SAME scorer.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ZW = re.compile(r"[\u200B-\u200F\uFEFF\u00AD]")
PUNCT = re.compile(r"[.,!?;:\u2014\u2026\"\u201C\u201D()\[\]{}\u0964\u0965]")
TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")

# Tamil akshara classes. Substitution cost inside a group = 0.25.
MERGER_GROUPS = [
    set("லளழ"), set("ணநன"), set("ரற"),
    set("அஆஇஈஉஊஎஏஐஒஓஔ"),     # vowel length / quality
    set("கஙசஞடதபம"), set("யவ"),
]
TAMIL_BASE = set("அஆஇஈஉஊஎஏஐஒஓஔகஙசஜஞடணதநனபமயரறலளழவஶஷஸஹ")
TAMIL_SIGNS = set("ாிீுூெேைொோௌ்ஃ") | {"\u0BD7"}
TAMIL = TAMIL_BASE | TAMIL_SIGNS


def norm(text: str, fold: bool = False, loanwords: dict | None = None) -> str:
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = ZW.sub("", s)
    s = PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if fold:
        s = s.translate(TAMIL_DIGITS)
        if loanwords:
            for ta, la in loanwords.items():
                s = re.sub(rf"(?<!\w){re.escape(ta)}(?!\w)", la, s)
    return s


def letters(text: str):
    """Split into Tamil akshara (base + vowel signs + pulli), Latin words,
    digit runs, and other single symbols. Mirrors uraikal.text.letters()."""
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            out.append(" ")
            i += 1
        elif c in TAMIL_BASE or c in TAMIL_SIGNS:
            j = i + 1
            while j < len(text) and text[j] in TAMIL_SIGNS:
                j += 1
            out.append(text[i:j])
            i = j
        elif c.isascii() and c.isalpha():
            j = i
            while j < len(text) and text[j].isascii() and text[j].isalpha():
                j += 1
            out.append(text[i:j].lower())
            i = j
        elif c.isdigit() or c in "௦௧௨௩௪௫௬௭௮௯":
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] in "௦௧௨௩௪௫௬௭௮௯"):
                j += 1
            out.append(text[i:j].translate(TAMIL_DIGITS))
            i = j
        else:
            out.append(c)
            i += 1
    return out


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    for g in MERGER_GROUPS:
        if a and b and a[0] in g and b[0] in g:
            return 0.25
    if a and b and (a[0] in TAMIL) and (b[0] in TAMIL):
        return 0.5
    return 1.0


def weighted_edit(a, b, cost):
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + cost(ca, cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str, fold: bool = False, loanwords=None) -> float:
    r = norm(ref, fold, loanwords).replace(" ", "")
    h = norm(hyp, fold, loanwords).replace(" ", "")
    return weighted_edit(r, h, lambda a, b: 0.0 if a == b else 1.0) / max(len(r), 1)


def wer(ref: str, hyp: str, fold: bool = False, loanwords=None) -> float:
    r = norm(ref, fold, loanwords).split()
    h = norm(hyp, fold, loanwords).split()
    return weighted_edit(r, h, lambda a, b: 0.0 if a == b else 1.0) / max(len(r), 1)


def per(ref: str, hyp: str) -> float:
    r = [x for x in letters(norm(ref)) if x != " "]
    h = [x for x in letters(norm(hyp)) if x != " "]
    return weighted_edit(r, h, sub_cost) / max(len(r), 1)


def substitutions(ref: str, hyp: str):
    """Backtrace a plain Levenshtein alignment to collect letter substitutions."""
    r = [x for x in letters(norm(ref)) if x != " "]
    h = [x for x in letters(norm(hyp)) if x != " "]
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if r[i - 1] == h[j - 1]:
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            pairs.append((r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def paired_bootstrap(a, b, n=10000, ci=0.95, seed=0):
    assert len(a) == len(b) and a
    d = [x - y for x, y in zip(a, b)]
    k, rnd = len(d), random.Random(seed)
    means = sorted(sum(d[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo = means[int((1 - ci) / 2 * n)]
    hi = means[min(n - 1, int((1 + ci) / 2 * n))]
    delta = sum(d) / k
    result = "A better" if hi < 0 else ("B better" if lo > 0 else "no significant difference")
    return round(delta, 4), round(lo, 4), round(hi, 4), result


def summarise(rows, loanwords=None):
    n = len(rows)
    buckets = defaultdict(list)
    conf = Counter()
    for x in rows:
        buckets[x["bucket"]].append(x["cer"])
        conf.update(substitutions(x["ref"], x["hyp"]))
    return {
        "n": n,
        "cer": round(sum(x["cer"] for x in rows) / max(n, 1), 4),
        "wer": round(sum(x["wer"] for x in rows) / max(n, 1), 4),
        "fold_cer": round(sum(x["fold_cer"] for x in rows) / max(n, 1), 4),
        "fold_wer": round(sum(x["fold_wer"] for x in rows) / max(n, 1), 4),
        "per": round(sum(x["per"] for x in rows) / max(n, 1), 4),
        "cer_by_bucket": {k: round(sum(v) / len(v), 4) for k, v in sorted(buckets.items())},
        "worst_bucket_cer": round(max((sum(v) / len(v) for v in buckets.values()), default=0), 4),
        "top_confusions": [[a, b, c] for (a, b), c in conf.most_common(20)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--system", action="append", required=True, help="name=predictions.jsonl (repeat)")
    ap.add_argument("--loanword-lexicon", help="TSV: tamil_script<TAB>latin, for fold metrics")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--out", default="asr_report.json")
    args = ap.parse_args()

    loanwords = None
    if args.loanword_lexicon:
        loanwords = {}
        for l in Path(args.loanword_lexicon).read_text(encoding="utf-8").splitlines():
            if "\t" in l and not l.startswith("#"):
                ta, la = l.split("\t", 1)
                loanwords[ta.strip()] = la.strip().lower()

    ref = {r["id"]: r for r in load_jsonl(args.manifest)}
    report = {"manifest": args.manifest, "fold_loanwords": bool(loanwords), "systems": {}}
    cer_lists = {}
    for spec in args.system:
        name, path = spec.split("=", 1)
        rows = []
        for p in load_jsonl(path):
            if p["id"] not in ref:
                continue
            r = ref[p["id"]]
            reference = r.get("spoken") or r.get("text", "")
            hyp = p.get("hyp") or p.get("text", "")
            rows.append({"id": p["id"], "bucket": r.get("bucket", "plain"),
                         "ref": reference, "hyp": hyp,
                         "cer": cer(reference, hyp),
                         "wer": wer(reference, hyp),
                         "fold_cer": cer(reference, hyp, True, loanwords),
                         "fold_wer": wer(reference, hyp, True, loanwords),
                         "per": per(reference, hyp)})
        report["systems"][name] = summarise(rows, loanwords)
        cer_lists[name] = [x["cer"] for x in rows]
        print(f"{name}: {len(rows)} clips  CER={report['systems'][name]['cer']}  "
              f"PER={report['systems'][name]['per']}", flush=True)

    names = list(cer_lists)
    if len(names) >= 2:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if len(cer_lists[a]) == len(cer_lists[b]):
                    d, lo, hi, res = paired_bootstrap(cer_lists[a], cer_lists[b], args.bootstrap)
                    report.setdefault("paired_bootstrap", {})[f"{a} minus {b}"] = {
                        "delta_cer": d, "ci95": [lo, hi], "result": res}

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "systems"}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
