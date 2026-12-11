#!/usr/bin/env python3
"""Render an Indic-Tiny-TTS-style benchmark chart + table from bench results.

Mirrors sulabhkatiyar/indic-tiny-tts-tamil's card design:
  * horizontal CER bars, own model pinned on top in blue/bold, other models
    grey sorted by CER, teacher in a hatched section below a rule
  * "· same" suffix when the paired-bootstrap 95% CI of the CER difference
    vs ours includes zero (their appendix rule)
  * footer credits the ASR judge; sizes = parameters

Inputs: comparison/results_indicconformer.json (primary, CTC judge) and
comparison/results_whisper.json (secondary table). Outputs:
  comparison/bench_flores_ours.png
  comparison/bench_table.md

Sentence set and judges are printed in the chart footer/table so absolute
values are never silently compared against his card (different subset:
FLEURS ta_in test first 100 vs his 100 FLORES-200 sentences; decoding: CTC).

    uv run --with matplotlib --with numpy python scripts/12_bench_chart.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "comparison"

DISPLAY = {
    "ours": ("Paradee Tamil", "7.9M"),
    "indic_tiny": ("sulabhkatiyar/indic-tiny-tts-tamil", "22.5M"),
    "mms": ("facebook/mms-tts-tam", "29.1M"),
    "teacher": ("Kokoro-82M-Tamil (teacher)", "82M"),
}


def bootstrap_ci(a, b, n: int = 10000, ci: float = 0.95, seed: int = 0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rnd = np.random.default_rng(seed)
    idx = rnd.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, (1 + ci) / 2])
    return float(d.mean()), float(lo), float(hi)


def compare_block(data, ref="ours"):
    sysd = data["systems"]
    ref_cer = np.asarray(sysd[ref]["cer"])
    rows = []
    for name, s in sysd.items():
        cer_pct = 100 * float(np.mean(s["cer"]))
        if name == ref:
            rows.append((name, cer_pct, None, None, None, ""))
            continue
        delta, lo, hi = bootstrap_ci(np.asarray(s["cer"]), ref_cer)
        d_pts, lo_pts, hi_pts = 100 * delta, 100 * lo, 100 * hi
        if lo_pts > 0:
            res = "ours better"
        elif hi_pts < 0:
            res = "worse"
        else:
            res = "same"
        rows.append((name, cer_pct, d_pts, lo_pts, hi_pts, res))
    return rows


def main() -> None:
    primary = json.loads((COMP / "results_indicconformer.json").read_text(encoding="utf-8"))
    secondary = json.loads((COMP / "results_whisper.json").read_text(encoding="utf-8"))
    n = len(primary["sentences"])
    rows = compare_block(primary)
    by_name = {r[0]: r for r in rows}

    grey_sorted = sorted((r for r in rows if r[0] not in ("ours", "teacher")), key=lambda r: r[1])
    ordered = [by_name["ours"]] + grey_sorted                    # main section
    teacher = by_name["teacher"]                                  # hatched section
    seq = ordered + [teacher]                                     # top -> bottom rows

    labels, values, colors, hatches, results = [], [], [], [], []
    for name, cer_pct, d, lo, hi, res in seq:
        disp, size = DISPLAY[name]
        if name == "ours":
            labels.append(f"{disp} (ours) · {size}")
        else:
            labels.append(f"{disp} · {size}")
        values.append(cer_pct)
        colors.append("#1f77d4" if name == "ours" else "#8c8c8c")
        hatches.append("////" if name == "teacher" else "")
        results.append(res)
    values = np.array(values, float)

    # --- layout modelled on his PNG: title top-left, subtitle below it,
    #     label gutter on the left 40%, footer bottom-left. Manual axes
    #     position (no tight_layout) so text placement is deterministic.
    fig_h = 0.72 * len(seq) + 2.0
    fig = plt.figure(figsize=(17.2, fig_h), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.405, 0.10, 0.575, 0.78])
    ax.set_facecolor("white")

    y = np.arange(len(seq))[::-1].astype(float)  # first row on top
    bars = ax.barh(y, values, height=0.58, color=colors, hatch=hatches,
                   edgecolor="#6f6f6f", linewidth=0.0)
    for bar, h in zip(bars, hatches):
        bar.set_linewidth(0.7 if h else 0.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=13.5)
    for lab, (name, *_rest) in zip(ax.get_yticklabels(), seq):
        if name == "ours":
            lab.set_fontweight("bold")
    for yi, v, (name, *_rest), res in zip(y, values, seq, results):
        txt = f"{v:.1f}%"
        if name != "ours" and res == "same":
            txt += " · same"
        ax.text(v + values.max() * 0.015, yi, txt, va="center", ha="left",
                fontsize=13.5, fontweight="bold" if name == "ours" else "normal")

    # rule + section label above the teacher (last) bar, in the gutter gap
    y_teacher = y[-1]
    ax.axhline(y_teacher + 0.62, color="#cccccc", linewidth=1.0)
    blended = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(-0.012, y_teacher + 0.60, "Teacher this model was\ndistilled from",
            transform=blended, fontsize=12, fontweight="bold", color="#555555",
            ha="right", va="top", clip_on=False)

    ax.set_xlim(0, values.max() * 1.20)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False)

    fig.text(0.01, 0.965, f"Tamil: FLEURS test sentences (first {n})",
             fontsize=21, fontweight="bold", ha="left", va="top")
    fig.text(0.01, 0.882,
             "Character error rate (CER) of a speech recogniser on each model's speech · lower is better",
             fontsize=13.5, color="#666666", ha="left", va="top")
    fig.text(0.01, 0.015,
             "ASR: IndicConformer-600M (CTC) · the same 100 sentences for every model · sizes = parameters",
             fontsize=11.5, color="#888888", ha="left", va="bottom")
    out_png = COMP / "bench_flores_ours.png"
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_png}")

    # --- table (his format: extra errors vs reference model, 95% CI, result)
    lines = [
        "# Tamil TTS comparison — ours vs Indic Tiny TTS, teacher, MMS",
        "",
        f"Sentences: first {n} of google/fleurs `ta_in` test split (FLORES devtest).",
        "Every system spoke the same text. CER = edit distance / reference length,",
        "spaces removed, after NFC + punctuation normalisation (scripts/08_asr_eval.py).",
        "Absolute values are **not** comparable to Indic Tiny TTS's card numbers",
        "(different sentence subset; his judge settings may use RNNT decoding).",
        "",
        f"## Primary judge: {primary['judge']}",
        "",
        "| Model | Size | CER, % | Extra errors vs Paradee Tamil (ours), points (95% CI) | Result |",
        "|---|---:|---:|---:|---|",
    ]
    for name, *_rest in seq:
        _, cer_pct, d, lo, hi, res = by_name[name]
        disp, size = DISPLAY[name]
        bold = name == "ours"
        extra = "" if name == "ours" else f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        cer_s = f"**{cer_pct:.2f}**" if bold else f"{cer_pct:.2f}"
        label = f"**{disp} (ours)**" if bold else disp
        lines.append(f"| {label} | {size} | {cer_s} | {extra} | {res} |")
    lines += [
        "",
        f"## Secondary judge: {secondary['judge']}",
        "",
        "| Model | CER, % |",
        "|---|---:|",
    ]
    for name, s in secondary["systems"].items():
        lines.append(f"| {DISPLAY[name][0]} | {s['mean_cer_pct']:.2f} |")
    lines += [
        "",
        "Paired bootstrap (10,000 resamples, seed 0) over per-sentence CER differences.",
        "Result: `ours better` when the whole 95% CI is above zero (other model makes",
        "more errors), `same` when it includes zero, `worse` when entirely below zero.",
        "",
        "Method mirrors sulabhkatiyar/indic-tiny-tts-tamil's appendix, with two",
        "documented differences: (1) sentence subset is FLEURS ta_in test first 100,",
        "(2) IndicConformer decoding is CTC greedy via AutoModel (his card does not",
        "state CTC vs RNNT).",
    ]
    out_md = COMP / "bench_table.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_md}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
