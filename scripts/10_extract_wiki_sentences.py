#!/usr/bin/env python3
"""Extract single Tamil sentences from wickkiey/tamil-wikipedia-chunked parquet.

    uv run --with pyarrow python scripts/10_extract_wiki_sentences.py \
        --input /tmp/tawiki/train-00000.parquet /tmp/tawiki/train-00001.parquet \
        --out /tmp/ta_sentences.txt

Chunks are paragraphs with markdown headers/lists. We strip markdown markers,
split on sentence terminators (. ? ! danda) and newlines, and write one
candidate sentence per line. scripts/01_build_prompts.py then does NFC
normalisation, length/script-ratio filtering, dedupe and bucket quotas.

Download source (310 MB total):
  https://huggingface.co/datasets/wickkiey/tamil-wikipedia-chunked
  data/train-00000-of-00002.parquet, data/train-00001-of-00002.parquet
Licence: CC-BY-SA-4.0 (Wikipedia).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from pathlib import Path

TAMIL = re.compile(r"[\u0B80-\u0BFF]")
SPLIT = re.compile(r"(?<=[.!?\u0964])\s+|\n+")
MD = re.compile(r"[#*_`>|]")
LIST = re.compile(r"^\s*[-•]\s*")


def sentences_from(text: str):
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.splitlines():
        line = LIST.sub("", line.strip())
        if not line or line.startswith("#"):
            continue
        line = MD.sub(" ", line)
        for piece in SPLIT.split(line):
            piece = " ".join(piece.split())
            if piece:
                lines.append(piece)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="parquet file(s)")
    ap.add_argument("--out", default="/tmp/ta_sentences.txt")
    ap.add_argument("--min-tamil-chars", type=int, default=10)
    ap.add_argument("--max-tamil-chars", type=int, default=300)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    seen: set[str] = set()
    kept = total = 0
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for path in args.input:
            pf = pq.ParquetFile(path)
            print(f"{path}: {pf.metadata.num_rows} rows", flush=True)
            for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
                for row in batch.to_pylist():
                    total += 1
                    for s in sentences_from(str(row.get("text") or "")):
                        n = len(TAMIL.findall(s))
                        if not (args.min_tamil_chars <= n <= args.max_tamil_chars):
                            continue
                        letters = [c for c in s if c.isalpha()]
                        if not letters or sum(bool(TAMIL.match(c)) for c in letters) / len(letters) < 0.5:
                            continue
                        h = hashlib.sha1(s.encode("utf-8")).hexdigest()
                        if h in seen:
                            continue
                        seen.add(h)
                        f.write(s + "\n")
                        kept += 1
            print(f"  kept so far: {kept} (chunks scanned: {total})", flush=True)
    print(f"DONE rows={total} sentences={kept} -> {out}")
    if kept < 12000:
        print("WARNING: fewer than 12,000 sentences extracted", file=sys.stderr)


if __name__ == "__main__":
    main()
