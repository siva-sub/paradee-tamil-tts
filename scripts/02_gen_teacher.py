#!/usr/bin/env python3
"""Deterministic, resumable Maya 2 Native teacher-corpus generation.

    python scripts/02_gen_teacher.py --prompts data/prompts/train.jsonl \
        --out-dir data/teacher --voice Kayal --lang ta

Writes PCM_16 24 kHz WAVs in shards plus a manifest.jsonl containing the
original text, the *spoken-form* reference (needed for CER), the seed, the
duration and the engine's stop reason.

CRITICAL: keep max_seats=1 and generate sequentially. Maya 2's sampling seed is
reproducible only when a request runs alone; continuous batching changes the
random stream (see the model card's Limitations).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def audio_check(wav, sr: int, args, info: dict) -> str | None:
    import numpy as np
    secs = len(wav) / sr
    reason = str(info.get("reason") or "ok").lower()
    if any(bad in reason for bad in ("loop", "truncat", "max_frames", "length")):
        return f"engine reason: {reason}"
    if not (args.min_seconds <= secs <= args.max_seconds):
        return f"duration {secs:.2f}s"
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak < 0.02 or peak > 0.995:
        return f"peak {peak:.3f}"
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0
    if rms < 0.005:
        return f"rms {rms:.4f}"
    # leading / trailing silence, measured in 10 ms windows
    win = max(1, int(0.010 * sr))
    n = len(wav) // win
    env = np.max(np.abs(wav[: n * win].reshape(n, win)), axis=1)
    loud = np.where(env > 0.01)[0]
    if len(loud):
        if loud[0] * win / sr > args.max_edge_silence:
            return "leading silence"
        if (n - loud[-1] - 1) * win / sr > args.max_edge_silence:
            return "trailing silence"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-dir", default="data/teacher")
    ap.add_argument("--model", default="maya-research/maya2-native")
    ap.add_argument("--lang", default="ta")
    ap.add_argument("--voice", default="Kayal", help="built-in Maya 2 voice with Tamil training data")
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--max-seats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-seconds", type=float, default=0.8)
    ap.add_argument("--max-seconds", type=float, default=25.0)
    ap.add_argument("--max-edge-silence", type=float, default=0.4)
    ap.add_argument("--retries", type=int, default=1)
    args = ap.parse_args()

    if args.max_seats != 1:
        print("WARNING: --max-seats > 1 breaks seed reproducibility; forcing 1", file=sys.stderr)
        args.max_seats = 1

    import numpy as np
    import soundfile as sf
    from maya3 import Maya3TTS
    from maya3.text import normalise_text

    rows = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    existing = {}
    if manifest_path.exists():
        for l in manifest_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                existing[r["id"]] = r

    t0 = time.time()
    total_secs = sum(r.get("seconds", 0) for r in existing.values())
    print(f"{len(rows)} prompts, {len(existing)} already done ({total_secs/3600:.2f} h)", flush=True)
    tts = Maya3TTS.from_pretrained(args.model, max_seats=args.max_seats)
    try:
        with manifest_path.open("a", encoding="utf-8") as mf:
            for i, row in enumerate(rows):
                if row["id"] in existing:
                    continue
                shard = out / f"shard_{i // args.shard_size:04d}"
                shard.mkdir(exist_ok=True)
                wav_path = shard / f"{row['id']}.wav"
                spoken = normalise_text(row["text"], args.lang)
                last_err, wav, info, used_seed = "no attempt", None, {}, None
                for attempt in range(args.retries + 1):
                    seed = args.seed_base + i + attempt * 1_000_000
                    wav, info = tts.generate(
                        row["text"], lang=args.lang, voice=args.voice,
                        normalize=True, seed=seed, temperature=args.temperature,
                        top_p=args.top_p, return_info=True,
                    )
                    wav = np.asarray(wav, dtype=np.float32)
                    used_seed = seed
                    last_err = audio_check(wav, 24000, args, info)
                    if last_err is None:
                        break
                if last_err is not None:
                    print(f"REJECT {row['id']}: {last_err}", flush=True)
                    continue
                sf.write(str(wav_path), wav, 24000, subtype="PCM_16")
                rec = {**row, "spoken": spoken, "voice": args.voice,
                       "seed": used_seed, "seconds": len(wav) / 24000,
                       "reason": info.get("reason"), "frames": info.get("frames"),
                       "wav": str(wav_path)}
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                existing[row["id"]] = rec
                total_secs += rec["seconds"]
                if (i + 1) % 25 == 0:
                    print(f"{i+1}/{len(rows)}  {total_secs/3600:.2f} h audio  "
                          f"{(time.time()-t0)/60:.1f} min elapsed", flush=True)
    finally:
        tts.close()
    print(f"done: {len(existing)} clips, {total_secs/3600:.2f} h, {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
