#!/usr/bin/env python3
"""Tamil-aware evaluation: CER/WER, per-bucket breakdown, paired bootstrap.

Follows the protocol published with Indic Tiny TTS: Tamil / Kuyil:

  * ASR judge: ai4bharat/indic-conformer-600m-multilingual (or a whisper judge)
  * scoring normalisation: NFC, drop zero-width / soft hyphens, punctuation
    and symbols -> spaces, collapse whitespace, CER = edit distance / ref len
  * a paired bootstrap 95% CI over the per-sentence CER difference decides
    "better" / "same" / "worse" -- a single point estimate is not enough

    python scripts/04_eval.py --manifest data/teacher/heldout.manifest.jsonl \
        --audio-dir out/student --out report.json

    # compare against Maya 2 (teacher) or any baseline, on the SAME sentences
    python scripts/04_eval.py --manifest ... --audio-dir out/student \
        --compare-audio-dir out/maya2 --compare-label maya2 --out report.json

NEVER compare a published CER from one model card against another model's
published CER: Maya 2 uses bench6k with in-house ASRs, Indic Tiny TTS uses
FLORES-200/100 + 299 held-out with IndicConformer, Kuyil uses 168 literary
IndicTTS sentences. Different texts, different judges, different normalisers.
Re-run every system on the same set with the same ASR.

UTMOS/NISQA were trained mostly on English and are NOT valid absolute Tamil
metrics; run a human listening test before shipping.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

DEFAULT_ASR = "ai4bharat/indic-conformer-600m-multilingual"
ZERO_WIDTH = re.compile(r"[\u200B-\u200F\uFEFF\u00AD]")
PUNCT = re.compile(r"[.,!?;:\u2014\u2026\"\u201C\u201D()\[\]{}\u0964\u0965]")


def norm_ta(s: str) -> str:
    """Identical normalisation for every system being compared."""
    s = unicodedata.normalize("NFC", s).lower()
    s = ZERO_WIDTH.sub("", s)
    s = PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(ref: str, hyp: str, ignore_spaces: bool = True):
    r, h = norm_ta(ref), norm_ta(hyp)
    if ignore_spaces:
        r, h = r.replace(" ", ""), h.replace(" ", "")
    cer = edit_distance(r, h) / max(len(r), 1)
    wer = edit_distance(r.split(), h.split()) / max(len(r.split()), 1)
    return cer, wer


def transcribe(paths, asr_model, device):
    """Lazy-load one ASR pipeline; returns transcripts in the same order."""
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=asr_model, device=device)
    outs = []
    for p in paths:
        # IndicConformer is a CTC model and rejects language/task kwargs;
        # Whisper-style models accept them. Try both.
        try:
            r = asr(str(p), generate_kwargs={"language": "tamil", "task": "transcribe"})
        except Exception:
            r = asr(str(p))
        outs.append(r["text"] if isinstance(r, dict) else r)
    return outs


def paired_bootstrap(a, b, n: int = 10000, ci: float = 0.95, seed: int = 0):
    """Bootstrap the mean of (a - b) over paired sentences. Returns delta,
    low, high. Negative delta means system A is better (lower CER)."""
    assert len(a) == len(b) and a
    rnd = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    k = len(diffs)
    means = []
    for _ in range(n):
        means.append(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int((1 - ci) / 2 * n)]
    hi = means[min(n - 1, int((1 + ci) / 2 * n))]
    delta = sum(diffs) / k
    result = "better" if hi < 0 else ("worse" if lo > 0 else "same")
    return round(delta, 4), round(lo, 4), round(hi, 4), result


def evaluate(manifest, audio_dir, asr_model, device, ignore_spaces):
    rows = [json.loads(l) for l in Path(manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    paths = [Path(audio_dir) / f"{r['id']}.wav" for r in rows]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} audio files missing, e.g. {missing[:3]}")
    hyps = transcribe(paths, asr_model, device)
    per = []
    for r, h in zip(rows, hyps):
        ref = r.get("spoken") or r["text"]
        c, w = score(ref, h, ignore_spaces)
        per.append({"id": r["id"], "bucket": r.get("bucket", "plain"),
                    "ref": ref, "hyp": h, "cer": c, "wer": w,
                    "seconds": r.get("seconds", 0)})
    return per


def summary(per):
    n = len(per)
    buckets = defaultdict(list)
    for x in per:
        buckets[x["bucket"]].append(x["cer"])
    return {
        "n": n,
        "cer": round(sum(x["cer"] for x in per) / max(n, 1), 4),
        "wer": round(sum(x["wer"] for x in per) / max(n, 1), 4),
        "cer_by_bucket": {k: round(sum(v) / len(v), 4) for k, v in sorted(buckets.items())},
        "worst_bucket_cer": round(max((sum(v) / len(v) for v in buckets.values()), default=0), 4),
        "clips_cer_gt_20pct": sum(x["cer"] > 0.20 for x in per),
        "audio_hours": round(sum(x["seconds"] for x in per) / 3600, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="holdout manifest with 'spoken' references")
    ap.add_argument("--audio-dir", required=True, help="system A WAVs named <id>.wav")
    ap.add_argument("--compare-audio-dir", help="system B WAVs (teacher or baseline), same ids")
    ap.add_argument("--teacher-audio-dir", help="alias for --compare-audio-dir")
    ap.add_argument("--compare-label", default="comparison")
    ap.add_argument("--asr-model", default=DEFAULT_ASR)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cer-keep-spaces", action="store_true", help="count spaces in CER")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--max-cer-delta", type=float, default=0.015)
    ap.add_argument("--out", default="report.json")
    args = ap.parse_args()
    ignore_spaces = not args.cer_keep_spaces
    compare_dir = args.compare_audio_dir or args.teacher_audio_dir

    student = evaluate(args.manifest, args.audio_dir, args.asr_model, args.device, ignore_spaces)
    report = {"system_a": summary(student), "asr_model": args.asr_model,
              "manifest": args.manifest, "cer_ignore_spaces": ignore_spaces,
              "per_clip": student}
    if compare_dir:
        other = evaluate(args.manifest, compare_dir, args.asr_model, args.device, ignore_spaces)
        report["system_b"] = summary(other)
        report["system_b_label"] = args.compare_label
        delta, lo, hi, result = paired_bootstrap(
            [x["cer"] for x in student], [x["cer"] for x in other], args.bootstrap)
        report["cer_delta_a_minus_b"] = delta
        report["bootstrap_ci95"] = [lo, hi]
        report["bootstrap_result"] = result
        report["pass"] = delta <= args.max_cer_delta
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_clip"}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
