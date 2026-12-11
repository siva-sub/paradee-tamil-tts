#!/usr/bin/env python3
"""Build and tally a BLIND AB / MOS listening test -- the primary metric.

Naturalness is what you actually care about (Paradee/Mithi sound nice, Kuyil
does not). CER and UTMOS do not measure it: Paradee 1.0 and 1.1 had identical
WER and UTMOS but very different buzz. So run a listening test.

Build a sheet (WAVs are copied to blind filenames so listeners cannot see
which system is which):

    python scripts/06_listening_test.py build \
        --system student=out/student --system maya2=out/maya2 \
        --system indic_tiny=out/indic_tiny --system mithi=out/mithi \
        --system kuyil=out/kuyil \
        --manifest data/teacher/heldout.manifest.jsonl \
        --out listening --n 40 --pairs-per-sentence 1

Open listening/sheet.html, collect answers in listening/answers.csv
(item_id,answer -- A/B/tie for AB items, 1..5 for MOS items). The private
mapping is in listening/key.json; do not share it with listeners.

Then tally:

    python scripts/06_listening_test.py tally --out listening

Reports per-pair preference counts with Wilson 95% CIs and mean MOS with CIs.
Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean_ci(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(values) / n
    if n < 2:
        return m, m, m
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return m, m - half, m + half


def parse_systems(pairs):
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--system must be name=directory, got {p!r}")
        name, d = p.split("=", 1)
        if not Path(d).is_dir():
            raise SystemExit(f"not a directory: {d}")
        out[name] = Path(d)
    if len(out) < 2:
        raise SystemExit("need at least two systems")
    return out


def build(args):
    systems = parse_systems(args.system)
    manifest = {}
    if args.manifest:
        for l in Path(args.manifest).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                manifest[r["id"]] = r.get("spoken") or r.get("text", "")
    common = None
    for name, d in systems.items():
        ids = {p.stem for p in d.glob("*.wav")}
        common = ids if common is None else (common & ids)
    common = sorted(common or set())
    if not common:
        raise SystemExit("no common <id>.wav files across all systems")
    rnd = random.Random(args.seed)
    chosen = rnd.sample(common, min(args.n, len(common)))

    out = Path(args.out)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.wav"):
        old.unlink()

    blind, blind_map, items = {}, {}, []
    counter = [0]

    def blind_id(system, sentence_id):
        key = (system, sentence_id)
        if key in blind:
            return blind[key]
        counter[0] += 1
        fn = f"b{counter[0]:04d}.wav"
        src = systems[system] / f"{sentence_id}.wav"
        shutil.copyfile(src, audio_dir / fn)
        blind[key] = fn
        blind_map[fn] = {"system": system, "sentence_id": sentence_id}
        return fn

    names = list(systems)
    for sid in chosen:
        text = manifest.get(sid, sid)
        # ---- AB preference items: random pairs, random A/B order
        pairs = []
        if len(names) >= 2:
            all_pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
            rnd.shuffle(all_pairs)
            pairs = all_pairs[: min(args.pairs_per_sentence, len(all_pairs))]
        for a, b in pairs:
            if rnd.random() < 0.5:
                a, b = b, a
            aa, bb = blind_id(a, sid), blind_id(b, sid)
            items.append({"item_id": f"ab_{len(items)+1:04d}", "task": "ab",
                          "sentence_id": sid, "text": text,
                          "audio_a": aa, "audio_b": bb,
                          "a_system": a, "b_system": b})
        # ---- MOS items: one randomly chosen system per sentence
        for _ in range(args.mos_per_sentence):
            s = rnd.choice(names)
            items.append({"item_id": f"mos_{len(items)+1:04d}", "task": "mos",
                          "sentence_id": sid, "text": text,
                          "audio": blind_id(s, sid), "system": s})

    key = {"seed": args.seed, "systems": {k: str(v) for k, v in systems.items()},
           "items": items, "blind_map": blind_map}
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

    # Public sheet (no system names, no mapping).
    with (out / "sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "task", "text", "audio_a", "audio_b", "audio"])
        for it in items:
            w.writerow([it["item_id"], it["task"], it["text"],
                        it.get("audio_a", ""), it.get("audio_b", ""), it.get("audio", "")])
    with (out / "answers.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "answer"])
        for it in items:
            w.writerow([it["item_id"], ""])

    rows = []
    for it in items:
        t = html.escape(it["text"])
        if it["task"] == "ab":
            rows.append(
                f'<tr data-item="{it["item_id"]}" data-task="ab"><td>{it["item_id"]}</td>'
                f'<td>{t}</td>'
                f'<td><audio controls preload="none" src="audio/{it["audio_a"]}"></audio><br>'
                f'<label><input type="radio" name="{it["item_id"]}" value="A"> A</label> '
                f'<label><input type="radio" name="{it["item_id"]}" value="B"> B</label> '
                f'<label><input type="radio" name="{it["item_id"]}" value="tie"> tie</label></td>'
                f'<td><audio controls preload="none" src="audio/{it["audio_b"]}"></audio></td></tr>')
        else:
            radios = " ".join(
                f'<label><input type="radio" name="{it["item_id"]}" value="{v}"> {v}</label>'
                for v in range(1, 6))
            rows.append(
                f'<tr data-item="{it["item_id"]}" data-task="mos"><td>{it["item_id"]}</td>'
                f'<td>{t}</td><td><audio controls preload="none" src="audio/{it["audio"]}"></audio></td>'
                f'<td>{radios}<br><small>1 = very unnatural, 5 = very natural</small></td></tr>')
    page = """<!doctype html><meta charset="utf-8"><title>Blind Tamil TTS listening test</title>
<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:.5rem;vertical-align:top}
audio{width:190px;height:32px}tr:nth-child(even){background:#fafafa}
textarea{width:100%;height:180px;margin-top:1rem;font-family:monospace}</style>
<h1>Blind listening test</h1>
<p>Listen with headphones. For <b>AB</b> items choose which clip sounds more natural (or tie).
For <b>MOS</b> items rate naturalness 1–5. Do not look at file names; they are anonymised.</p>
<table><thead><tr><th>Item</th><th>Sentence</th><th>A / clip</th><th>B / rating</th></tr></thead><tbody>
""" + "\n".join(rows) + """</tbody></table>
<h2>Answers (copy this into answers.csv)</h2>
<textarea id="out" readonly></textarea>
<script>
const rows=[...document.querySelectorAll('tr[data-item]')];
function update(){
  const lines=['item_id,answer'];
  for(const r of rows){
    const id=r.dataset.item;
    const c=r.querySelector('input:checked');
    lines.push(id+','+(c?c.value:''));
  }
  document.getElementById('out').value=lines.join('\\n');
}
document.addEventListener('change',update);update();
</script>"""
    (out / "sheet.html").write_text(page, encoding="utf-8")
    print(f"built {len(items)} items from {len(chosen)} sentences, {len(blind_map)} blind clips")
    print(f"  {out/'sheet.html'}  (open this)")
    print(f"  {out/'answers.csv'} (fill this in)")
    print(f"  {out/'key.json'}    (PRIVATE -- do not share)")


def tally(args):
    out = Path(args.out)
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    items = {it["item_id"]: it for it in key["items"]}
    answers = {}
    with (out / "answers.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get("answer") or "").strip()
            if v:
                answers[row["item_id"]] = v
    missing = [i for i in items if i not in answers]
    wins, ties, mos = defaultdict(int), defaultdict(int), defaultdict(list)
    for iid, ans in answers.items():
        it = items.get(iid)
        if not it:
            continue
        if it["task"] == "ab":
            if ans in ("A", "B"):
                win = it["a_system"] if ans == "A" else it["b_system"]
                lose = it["b_system"] if ans == "A" else it["a_system"]
                wins[(win, lose)] += 1
            elif ans == "tie":
                ties[tuple(sorted((it["a_system"], it["b_system"])))] += 1
        elif it["task"] == "mos" and ans.isdigit() and 1 <= int(ans) <= 5:
            mos[it["system"]].append(int(ans))

    pair_reports = []
    by_pair = defaultdict(lambda: [0, 0, 0])  # wins_a, wins_b, ties
    for (w, l), n in wins.items():
        a, b = sorted((w, l))
        if w == a:
            by_pair[(a, b)][0] += n
        else:
            by_pair[(a, b)][1] += n
    for pair, n in ties.items():
        by_pair[pair][2] += n
    for (a, b), (wa, wb, t) in sorted(by_pair.items()):
        n = wa + wb
        if n == 0:
            rate, lo, hi, result = 0.0, 0.0, 1.0, "no non-tie comparisons"
        else:
            lo, hi = wilson(wa, n)
            rate = wa / n
            result = (f"{a} preferred" if lo > 0.5 else
                      f"{b} preferred" if hi < 0.5 else "no significant preference")
        pair_reports.append({"system_a": a, "system_b": b,
                             f"wins_{a}": wa, f"wins_{b}": wb, "ties": t,
                             "a_win_rate": round(rate, 3), "ci95": [round(lo, 3), round(hi, 3)],
                             "result": result})

    mos_report = {}
    for s, vals in sorted(mos.items()):
        m, lo, hi = mean_ci(vals)
        mos_report[s] = {"n": len(vals), "mos": round(m, 3),
                          "ci95": [round(lo, 3), round(hi, 3)]}

    report = {"answered": len(answers), "total_items": len(items),
              "missing": len(missing), "ab_pairs": pair_reports, "mos": mos_report}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {out/'report.json'}")
    if missing:
        print(f"NOTE: {len(missing)} items unanswered")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a blind AB/MOS sheet")
    b.add_argument("--system", action="append", required=True, help="name=directory (repeat)")
    b.add_argument("--manifest", help="jsonl with id + text/spoken for sentence labels")
    b.add_argument("--out", default="listening")
    b.add_argument("--n", type=int, default=40, help="sentences")
    b.add_argument("--pairs-per-sentence", type=int, default=1)
    b.add_argument("--mos-per-sentence", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=build)
    t = sub.add_parser("tally", help="tally answers.csv")
    t.add_argument("--out", default="listening")
    t.set_defaults(func=tally)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
