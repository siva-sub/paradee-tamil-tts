#!/usr/bin/env python3
"""Build a stratified Tamil prompt corpus for teacher generation.

    python scripts/01_build_prompts.py --input ta_wiki.txt --out-dir data/prompts \
        --n 25000 --holdout 500

Input: a .txt file (one sentence per line), a .jsonl file (with a text field),
or --hf-dataset <repo> with --text-field. Output: train.jsonl + heldout.jsonl,
each row {id, text, bucket, source}.

No third-party dependencies unless --hf-dataset is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

TAMIL = re.compile(r"[\u0B80-\u0BFF]")
LATIN_RUN = re.compile(r"[A-Za-z]{2,}")
GRANTHA = re.compile(r"[ஜஸஷஹ]")
RETROFLEX = re.compile(r"[ளழணடற]")
DIGIT = re.compile(r"[0-9௦-௯₹%]")
ZW = re.compile(r"[\u200B-\u200F\uFEFF\u00AD]")
CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
REPEATED = re.compile(r"(.)\1{6,}")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = ZW.sub("", text)
    text = CONTROL.sub(" ", text)
    return " ".join(text.split())


def tamil_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(bool(TAMIL.match(c)) for c in letters) / len(letters)


def tamil_chars(text: str) -> int:
    return len(TAMIL.findall(text))


def longest_word(text: str) -> int:
    words = re.findall(r"[\u0B80-\u0BFF]+", text)
    return max((len(w) for w in words), default=0)


def bucket_of(text: str, names: set[str] | None = None, min_long: int = 15) -> str:
    """Order matters: the rare/hard buckets claim a sentence first. If the
    common ones (long words, retroflex) went first, every Tamil sentence with a
    compound would be swallowed by 'long_words' and the number/code-mix quotas
    would never fill."""
    if names and any(n in text for n in names):
        return "names"
    if GRANTHA.search(text):
        return "grantha"
    if DIGIT.search(text):
        return "numbers"
    if LATIN_RUN.search(text):
        return "code_mix"
    if tamil_chars(text) < 25 and "?" in text:
        return "short_turns"
    if len(RETROFLEX.findall(text)) >= 3:
        return "retroflex"
    if longest_word(text) >= min_long:
        return "long_words"
    return "plain"


def read_rows(args) -> list[dict]:
    rows = []
    if args.hf_dataset:
        from datasets import load_dataset  # lazy, optional
        ds = load_dataset(args.hf_dataset, split=args.hf_split)
        for r in ds:
            rows.append({"text": str(r[args.text_field]), "source": args.hf_dataset})
    else:
        p = Path(args.input)
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows.append({"text": str(r[args.text_field]), "source": str(p)})
        else:
            for line in p.read_text(encoding="utf-8").splitlines():
                rows.append({"text": line, "source": str(p)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="local .txt or .jsonl")
    ap.add_argument("--hf-dataset", help="Hugging Face dataset repo id")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--names-file", help="optional list of Tamil names/places, one per line")
    ap.add_argument("--out-dir", default="data/prompts")
    ap.add_argument("--n", type=int, default=25000)
    ap.add_argument("--holdout", type=int, default=500)
    ap.add_argument("--min-chars", type=int, default=12)
    ap.add_argument("--max-chars", type=int, default=220)
    ap.add_argument("--min-script-ratio", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.input and not args.hf_dataset:
        ap.error("give --input or --hf-dataset")

    names = set()
    if args.names_file:
        names = {clean(w) for w in Path(args.names_file).read_text(encoding="utf-8").splitlines() if w.strip()}

    raw = read_rows(args)
    seen, pools = set(), defaultdict(list)
    for r in raw:
        t = clean(r["text"])
        n = tamil_chars(t)
        if not (args.min_chars <= n <= args.max_chars):
            continue
        if tamil_ratio(t) < args.min_script_ratio:
            continue
        if "http" in t or "@" in t or REPEATED.search(t):
            continue
        h = hashlib.sha1(t.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        b = bucket_of(t, names)
        pools[b].append({"id": f"ta_{len(seen):06d}", "text": t,
                         "bucket": b, "source": r["source"]})

    # Quotas from configs/tamil.yaml (duplicated here so the script runs alone).
    quotas = {"plain": 0.45, "long_words": 0.10, "retroflex": 0.10, "grantha": 0.05,
              "numbers": 0.10, "code_mix": 0.10, "names": 0.05, "short_turns": 0.05}
    rnd = random.Random(args.seed)
    for k in pools:
        rnd.shuffle(pools[k])

    wanted = {k: int(v * args.n) for k, v in quotas.items()}
    chosen = []
    for k, want in wanted.items():
        chosen.extend(pools.get(k, [])[:want])
    # Fill any shortfall from the pools, then trim.
    if len(chosen) < args.n:
        rest = [r for k, v in pools.items() for r in v[wanted.get(k, 0):]]
        rnd.shuffle(rest)
        chosen.extend(rest[: args.n - len(chosen)])
    chosen = chosen[: args.n]
    rnd.shuffle(chosen)

    held = chosen[: args.holdout]
    train = chosen[args.holdout:]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", held)):
        with (out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"input rows      : {len(raw)}")
    print(f"pool sizes      : {dict(Counter({k: len(v) for k, v in pools.items()}))}")
    print(f"train / heldout : {len(train)} / {len(held)}")
    print(f"train buckets   : {dict(Counter(r['bucket'] for r in train))}")
    print(f"wrote           : {out/'train.jsonl'}, {out/'heldout.jsonl'}")


if __name__ == "__main__":
    main()
