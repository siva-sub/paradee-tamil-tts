# A very good Tamil TTS distillation, based on Paradee

> Goal: a Tamil-only, 1–2 voice, 24 kHz TTS in **≤ 10 MB**, running
> **≥ 20× real time on one CPU thread**, that **sounds as good as Paradee /
> Mithi and keeps Maya 2's conversational Tamil voice**. CER is a guardrail,
> not the target.

This is **sequence-level distillation**: a large teacher generates a perfectly
labelled speech corpus offline; a small non-autoregressive student learns to
reproduce it from text. It is not logit/knowledge distillation.

> **⚠️ Update (10 Dec 2026) — this plan's main premise has been superseded.**
> [ragunath-ravi/Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil)
> is a full Tamil fine-tune of Kokoro-82M with the identical config, 178-token
> vocab and Kokoro voicepacks. Paradee's `gen_teacher.py` can now run almost
> verbatim and dump real teacher intermediates — no forced aligner, no learned
> G2P for the corpus, no student architecture changes.
> **See [PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md) for the new primary plan.**
> This document remains valuable for: the renderer research in §2b (iSTFTNet vs
> Vocos vs harmonic head), the Tamil quality checklist, the Maya 2 teacher-audio
> pipeline, and the evaluation/listening-test protocol.

---

## 0. Your ear is the spec: the renderer is what sounds nice

You said Paradee (English) sounds nice, Mithi somewhat, Kuyil not. That is the
single most important constraint, and it is **not** explained by parameter
count or CER:

| Model | Audio renderer | Adversarial / statistic training | Your rating |
|---|---|---|---|
| [Paradee 1.1](https://github.com/sahilmahendrakar/paradee) | **v1.1 harmonic head**: 80 fps, clean sine waves from F0 + shaped real noise, no learned vocoder | spectrogram losses → **2 GAN stages** → `--harm-weight 2` / `--mod-weight 5` statistic losses | ✅ nice |
| [Mithi](https://huggingface.co/Oomni/mithi-tiny) | **Kokoro's 53.31M iSTFTNet decoder**, kept unchanged (the same decoder Paradee distills) | an autoregressive prosody writer, GRPO-tuned; decoder fine-tuned 62k steps | ✅ somewhat |
| [Indic Tiny TTS Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil) | pretrained [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) neural vocoder, frozen | flow matching (no GAN) | ❓ untested by you |
| [Kuyil 1.4M](https://huggingface.co/zhagaramlabs/kuyil-1.4m) | **FARGAN** parametric vocoder, 1.4M params *including* it | **"PiVo's adversarial refinement wasn't done"** (its own card) | ❌ not nice |

Paradee's own paper quantifies why the head matters: it measures how much
energy sits on pitch harmonics vs halfway between them (2–4 kHz). Kokoro 3.1 dB,
**Paradee 1.0 1.3 dB (buzzy)**, **Paradee 1.1 3.9 dB (clean)**. UTMOS did not
catch this; listening did. Version 1.0 needed an extra phase-locking filter;
1.1 removed it entirely. Mithi inherits the same high-quality iSTFTNet lineage.
Kuyil has a tiny parametric vocoder, **no GAN refinement**, and was trained on
literary studio reading — its card admits "naturalness hasn't been rated by
native listeners yet" and "conversational speech will sound read".

**Conclusion:** keep the **Paradee/Mithi renderer lineage and adversarial +
harmonic/modulation statistic losses**. Use Kuyil only as (a) a size/speed floor
to beat, (b) a CER baseline, (c) a source of Tamil front-end rules
(74-phone set, stop allophony, doubled consonants, MFA recipe). Do **not** use
FARGAN as the renderer if naturalness matters.

Three linked facts complete the picture:

1. **Paradee distills [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M),
   which has no Tamil.** Its `gen_teacher.py` dumps the *teacher's own*
   durations / F0 / energy / phoneme features. You cannot rerun it unchanged.
2. **[Maya 2 Native](https://huggingface.co/maya-research/maya2-native)** — your
   favourite Tamil voice — is a 2.5B autoregressive Qwen3 backbone predicting
   32 Mimi codebooks at 12.5 fps. It has **no explicit prosody tensors**, so
   the corpus must be generated as audio and the student must learn from that.
3. **[Indic Tiny TTS Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil)**
   (22.5M: 8.9M Matcha acoustic + 13.5M Vocos) reads **Tamil characters
   directly**, learns durations with monotonic alignment search, and hits
   2.05% CER on 100 FLORES-200 news sentences / 4.88% on 299 held-out. That
   removes the G2P, the forced aligner, and the GPL eSpeak dependency from the
   student — a much better front end than Paradee's IPA pipeline.

### ⚠️ Two evaluation traps

**Published CERs are not comparable.** Maya 2 reports 4.42–4.55% Tamil CER on
its private **bench6k** (500 texts, 3 in-house ASR judges). Indic Tiny TTS
reports 2.05% on **100 FLORES-200 news** and 4.88% on **299 studio held-out**
with **IndicConformer-600M**. Kuyil reports 2.4% on **168 literary IndicTTS
sentences**. Different texts, judges, normalisers. Re-run teacher, baselines
and student **on the same sentences with the same ASR** and report paired
bootstrap confidence intervals.

**CER ≠ naturalness.** Paradee 1.0 and 1.1 had identical WER (5.9%) and nearly
identical UTMOS (4.41 / 4.39) but 1.1 was obviously cleaner by ear. Your
preference for Maya 2 is about prosody and timbre. So **human listening is the
primary metric**, with CER as a regression guardrail.

---

## 1. Baselines

| | Paradee 1.3 | Mithi Tiny | Indic Tiny TTS Tamil | Kuyil 1.4M |
|---|---|---|---|---|
| Params | 7.88M | 13.2M | 22.5M | 1.4M (incl. vocoder) |
| Weights | 8.5 MB int8 | 9.9 MB int8/int4 | ~90 MB fp32 (3 ONNX graphs) | ~5.6 MB fp32 |
| Input | IPA phonemes | IPA phonemes | **Tamil characters** | **Tamil phones** |
| G2P / align | learned G2P / teacher dur. | espeak-ng / teacher dur. | **none / MAS** | rules / MFA |
| Renderer | harmonic sine + noise | Kokoro iSTFTNet | Vocos | FARGAN |
| Tamil eval | ❌ | ❌ (no published eval) | 2.05% / 4.88% CER | 2.4% CER |
| Speed (1 thread) | 62× | ~1× | 38× M1 / 7× x86 | 18–22× |
| Sounds nice? | ✅ | ✅ (somewhat) | ❓ | ❌ (your ear) |
| Licence | Apache-2.0 | Apache-2.0 | weights CC-BY-4.0, code MIT | weights CC-BY-4.0, code Apache-2.0 |

Sources: [Paradee](https://github.com/sahilmahendrakar/paradee),
[Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny),
[Indic Tiny TTS Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil),
[Kuyil 1.4M](https://huggingface.co/zhagaramlabs/kuyil-1.4m),
[SnackOnAI's Mithi teardown](https://www.snackonai.com/p/mithi-v1-flash-shrinks-indian-speech-by-moving-autoregression-from-audio-to-phonemes).

---

## 2. Recommended design: the hybrid

**Teacher:** Maya 2 Native, `lang="ta"`, voice **`Kayal`** — the only "natural
conversational" voice with explicit `en ta` training data. `Ahana`, `Vaidehi`,
`Malini`, `Charvi`, `Anirban`, `Nakul`, `Siddhant`, `Satvik` also list `ta`.
Avoid `Abhay` (en+hi only; the Tamil sample on the card is cross-lingual)
— see the [voice table](https://huggingface.co/maya-research/maya2-native#voices).

**Student = Route D (hybrid), the one to build:**

| Piece | Choice | Why |
|---|---|---|
| Text front end | **Tamil characters** (74-symbol vocab from Indic Tiny TTS) or Kuyil's 74-phone set; `latin-read-v1.4` normaliser | No G2P, no eSpeak GPL, no `ɭ` merge, handles Grantha / numbers / ₹ / code-mix |
| Durations | **monotonic alignment search** (Matcha) or Kuyil's MFA Tamil phone set | No external forced aligner needed |
| Acoustic model | small Matcha-style flow predictor, or Paradee's 4.23M text-side student at reduced widths | ~9M params, non-autoregressive |
| **Renderer (keep this)** | **Paradee v1.1 harmonic head** (80 fps sines from F0 + shaped noise), or **Kokoro iSTFTNet** (Mithi's), or **frozen Vocos** — **A/B all three by ear** | This is the part you said sounds nice; it is the quality bottleneck |
| **Training (keep this)** | Paradee's schedule: spectrogram losses → **2 GAN stages** → `--harm-weight 2` / `--mod-weight 5` statistic losses | The buzz fix. Kuyil skipped adversarial refinement |
| Export | one int8 ONNX graph, phoneme/char ids → 24 kHz waveform | 8.5 MB, 62× RT proven by Paradee |

**Why not just Route A (Indic Tiny TTS + Vocos)?** It is the lowest-engineering
route and has a published CER, but you have not heard it, and Vocos is a learned
vocoder — it may or may not beat Paradee's head for *your* voice. Build the
front end from Route A, then render with all three candidates and **pick by
listening test**.

**Why not Route B (Kuyil)?** Demoted. Use it only for its Tamil phone rules,
its MFA recipe, and as the size/CER floor (1.4M, 2.4% CER).

**Why not pure Route C (Paradee fork)?** Its IPA text side needs a learned Tamil
G2P and a forced aligner (the hardest two engineering tasks), and Kokoro's vocab
lacks `ɭ`. Keep only its **renderer, losses, int8 export and one-thread speed**.

**Hybrid data trick:** real studio audio gives natural timbre; Maya 2 audio gives
conversational coverage. Pretrain on
[`sulabhkatiyar/indic-tts-mini-24k`](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-mini-24k)
`ta_F` (14.48 h) + `ta_M` (17.78 h) from [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)
(CC-BY-4.0, 24 kHz FLAC, deterministic splits, ready ASR QA overlays), then
fine-tune on 25–40 h of Maya 2 `Kayal` audio, with a speaker-consistency loss.
This mirrors the published
[Interspeech 2026 Indic adaptation recipe](https://www.isca-archive.org/interspeech_2026/kumar26e_interspeech.pdf)
(synthetic speech → 4-stage QC → fine-tune a non-AR model + cosine consistency loss).

---

## 2b. Renderer evidence: is iSTFTNet right for Tamil?

**Short answer:** iSTFTNet *has* been built and measured for Tamil, but the
literature says it is the **fastest/lightest** renderer, not the best-sounding
one, and **nobody has published a controlled Tamil A/B of renderers**. Keep it in
the A/B; do not assume it.

### Tamil-specific iSTFTNet work that exists

1. **[Vachik Bhava Indic 82M](https://huggingface.co/viswamaicoe/vachik-bhava-indic-82M)**
   — Kokoro-82M (StyleTTS2 + **iSTFTNet**) adapted to Tamil + 6 Indic languages
   + Indian English, 42.1 MB at 4-bit, 21 voices, 24 kHz, CC-BY-SA-4.0. Its
   front end uses an own phone set with **Tamil sandhi** rules and no neural G2P.
   Tamil voices `itts_ta_f` / `itts_ta_m` come from IIT Madras IndicTTS.
   On held-out recordings: model CER **2.63% / 2.31%** vs real recordings
   **2.68% / 3.19%** — intelligibility matches the human speaker. But
   UTMOS22 naturalness is **3.64 / 3.35** vs **3.96 / 3.83** for the real
   recordings (0.3–0.5 below), and the card says naturalness is below the best
   large models (3.5–3.8 vs 3.9–4.3). Decisive detail: **"the decoder takes
   about 88 % of the time"**, RTF 0.36 on 8 threads. That is exactly why
   Paradee replaced Kokoro's decoder with a harmonic head and got 62× on one
   thread. Limitations: no number normalisation, no code-mixing.
2. **[Ninada v5.1.2](https://huggingface.co/gnumanth/ninada)**
   ([paper](https://arxiv.org/html/2611.10035v2), CC-BY-4.0 weights, MIT code):
   12 languages incl. Tamil, dual tier — Studio **HiFi-GAN v1** (27.93 MiB) for
   desktop/WebGPU and **distilled `c8c8_384` iSTFTNet** (21.68 MiB) for mobile
   WASM. Tamil-specific: mobile MCD **1.467 dB (M) / 1.125 dB (F)**, 8–12 kHz
   HF error **1.375 / 1.266 dB**, 100% voiced. Vocoder config: `[8,8]`
   upsampling, `384→192→96` channels, `n_fft=16`, `hop=4`, `total_hop=256`,
   trained 30,000 adversarial MPD + MSD + MR-STFT + sub-band steps.
   **This is a published recipe for distilling an iSTFTNet vocoder on Tamil** —
   the Paradee idea applied to the renderer itself.
3. **What does not exist:** no study analyses iSTFTNet specifically for Tamil
   *phonetics* (retroflexes ள/ழ/ண, gemination, vowel length) at the vocoder
   level. The closest are Vachik's Tamil sandhi front-end rules and the
   [VarDial 2026 Tamil phonetic transcription tool](https://aclanthology.org/2026.vardial-1.19/).
   Vachik's UTMOS numbers are also only a rough guide — its own card warns
   UTMOS22 is trained on English.

### What the general vocoder literature says

| Finding | Source |
|---|---|
| Retrained on the same LibriTTS subset: UTMOS **3.669 / 3.564 / 3.734**, PESQ **3.093 / 2.942 / 3.70**, V/UV F1 **0.9457 / 0.9372 / 0.9582**, periodicity **0.129 / 0.141 / 0.101** for HiFi-GAN / **iSTFTNet** / Vocos. iSTFTNet is weakest on every metric. | [Vocos paper](https://arxiv.org/html/2306.00814) |
| iSTFTNet quality is very config-sensitive: `C8C8_14` MOS **4.12 ± 0.10** (RTF 0.029, 0.89M params) but `C8C11_32` **3.71**. Kokoro uses `n_fft=20, hop=5`; Ninada `n_fft=16, hop=4`. A wrong FFT/hop choice costs ~0.4 MOS. | [iSTFTNet2, Interspeech 2023](https://www.isca-archive.org/interspeech_2023/kaneko23_interspeech.pdf) |
| "iSTFT-based upsampling used in iSTFTNet ... does not work as expected": estimated magnitude/phase do not behave as intended; replacing the iSTFT layer with a trainable linear layer improves quality. | [WaveNeXt, ASRU 2023](https://ast-astrec.nict.go.jp/release/preprints/preprint_asru_2023_okamoto.pdf) |
| Vocos is effective at magnitude but less so at phase; 1D conv layers hinder accurate phase-difference prediction. Phase is the shared weak point of Fourier vocoders. | [Revisiting Vocos, IWAENC 2026](https://audiolabs-erlangen.de/content/resources/NLUI/00_2026-IWAENC-vocoder/main.pdf) |
| Paradee v1.0's failure *was* phase — it needed a phase-locking filter for voiced sound 2–8 kHz; v1.1 generates sines from F0, so phase is right by construction. Harmonic-to-noise energy 2–4 kHz: 1.3 dB → 3.9 dB. | [Paradee README](https://github.com/sahilmahendrakar/paradee) |
| BigVGAN MOS 4.29 ± 0.07 vs HiFi-GAN 4.18 on LibriTTS (heavier, higher quality). | [BigVGAN](https://gwern.net/doc/www/arxiv.org/121bdadeba13864be24668618b142f935230fa39.pdf) |

### "Otherwise": renderer ranking for this project

1. **Paradee v1.1 harmonic head** — no phase reconstruction at all, analytic,
   8.5 MB int8, 62× RT, and you already like its sound. Default.
2. **Vocos, frozen** — best objective quality of the Fourier/GAN trio, MIT,
   ~14 MB int8; still phase-weak per IWAENC 2026.
3. **HiFi-GAN v1 / BigVGAN** — Ninada's studio tier; higher quality, ~28 MiB+.
4. **iSTFTNet** — proven for Tamil (Vachik, Ninada), lightest, but lowest
   objective quality and it is the compute bottleneck (88% of Vachik's time).
   Choose only if size/speed outranks naturalness. If you do, use Ninada's
   `c8c8_384` config + 30k adversarial steps, not an arbitrary one.
5. **FARGAN (Kuyil)** — rejected (§0).

⚠️ All those objective comparisons are on **English** LibriTTS/LJSpeech and
UTMOS is English-trained. No one has published a controlled Tamil A/B of these
renderers. That is why `scripts/06_listening_test.py` (blind AB preference) and
`scripts/07_renderer_probe.py` (Paradee's harmonic-to-noise statistic) exist:
run both, on Tamil, with your Maya 2 voice, and decide from your own data.

---

## 3. Target specification

| Decision | Value |
|---|---|
| Language | `ta` only + Latin code-mix |
| Voices | 1 (`Kayal`) first; add a second later with replay |
| Sample rate | 24 kHz mono |
| Input | Tamil characters / 74-phone set, ≤ 400 tokens per chunk |
| Size | ≤ 10 MB int8 ONNX (stretch ≤ 3 MB) |
| Speed | ≥ 20× RT on 1 CPU thread (Paradee proves 62×) |
| **Primary metric** | **blind AB preference vs Maya 2, Indic Tiny TTS, Mithi, Kuyil; ≥ 20 Tamil listeners** |
| Guardrails | CER ≤ best baseline + 0.5 pt (paired bootstrap), ECAPA ≥ 0.75, no buzz in 2–4 kHz harmonic ratio |

---

## 4. Stage-by-stage recipe

### Stage 0 — Environment

```bash
# Teacher: Linux, Python 3.10–3.12, CUDA 12.8 driver, >= 8–12 GB VRAM
git clone https://github.com/MayaResearch/maya2-native maya3 && cd maya3
pip install -e ".[server]" --extra-index-url https://download.pytorch.org/whl/cu128

# Front-end / Route A skeleton (MIT code, CC-BY-4.0 weights)
hf download sulabhkatiyar/indic-tiny-tts-tamil --local-dir indic-tiny-tts-tamil

# Tamil phone rules + MFA recipe (Apache-2.0 code)
git clone https://github.com/zhagaramlabs/kuyil

# Renderer, losses, GAN stages, int8 export (Apache-2.0)
git clone https://github.com/sahilmahendrakar/paradee
cd paradee/training && uv sync

# Optional real studio data
hf download sulabhkatiyar/indic-tts-mini-24k --repo-type dataset --local-dir indic-tts-mini-24k \
   --include "index/*" "qa/ta_*" "ipa/*" "shards/ta/*"
```

### Stage 1 — Prompt corpus

Paradee used 12,000 sentences / 23.9 h. For Tamil use **15–30k sentences /
25–50 h**. Sources: [Tamil Wikipedia chunks](https://huggingface.co/datasets/wickkiey/tamil-wikipedia-chunked),
[mozhi-ai Tamil Corpus](https://huggingface.co/datasets/mozhi-ai/tamil-corpus),
[IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2),
[Common Voice `ta`](https://commonvoice.mozilla.org/),
[FLORES-200](https://huggingface.co/datasets/facebook/flores) (**reserve 100
sentences for eval**).

`scripts/01_build_prompts.py` does NFC, dedupe, Tamil-script ratio checks and
stratified quotas: plain 45%, long agglutinative words 10%, retroflex/geminate
10%, Grantha 5%, numbers/₹/dates 10%, English code-mix 10%, names 5%, short
turns 5%. Hold out **500 sentences forever**, plus the 100 FLORES-200.

```bash
python scripts/01_build_prompts.py --input ta_wiki.txt --out-dir data/prompts \
    --n 25000 --holdout 500
```

### Stage 2 — Teacher audio

```bash
python scripts/02_gen_teacher.py --prompts data/prompts/train.jsonl \
    --out-dir data/teacher --voice Kayal --lang ta --shard-size 500 --seed 0
```

From the [Maya 2 API](https://github.com/MayaResearch/maya2-native/blob/main/maya3/api.py):
`normalize=True` (store `normalise_text(text, "ta")` as the spoken-form CER
reference), `seed = BASE + index`, **`max_seats=1`, strictly sequential** — a
seed is reproducible *only when the request runs alone*, continuous batching
changes the RNG stream. `return_info=True` yields `reason` / `frames` / `stops`
to reject loops and truncations. 24 kHz float32 → PCM_16. Cost: RTF ≈ 0.13 on
one H100 stream → 25 h ≈ 3.3 GPU-hours.

### Stage 3 — Quality gate

Copy the `indic-tts-mini-24k` rule (already computed with IndicConformer): drop
rows with **ASR CER > 25% or ASR/reference length ratio outside [0.8, 1.25]**,
long edge silence, clipping, or a Maya 2 loop/truncation reason. Add a second
ASR judge for consensus and ECAPA cosine ≥ 0.7 vs the `Kayal` centroid.
Regenerate rejects once. Maya 2 itself used DPO on candidates ranked by ASR
agreement and speaker similarity — this is the cheap version. A student learns
every teacher mistake, so do not skip this.

### Stage 4 — Front end

Route D needs **no G2P**: 74 Tamil characters (all vowels, consonants incl.
Grantha ஜ ஸ ஷ ஹ, vowel signs, pulli, punctuation) + `latin-read-v1.4`
(numbers, ₹, dates, units, English → Tamil script, acronyms, URLs). Kuyil's
74-phone front end is the alternative (stop allophony, doubled consonants).
Verify: NFC, zero-width removal, `ஃ`, Tamil numerals, vowel length (அ/ஆ …),
gemination (ற்ற, ண்ண, ல்ல, ட்ட), code-mix transliteration, chunking of long
compounds, dialect choice. See the dialect-aware
[VarDial 2026 Tamil IPA tool](https://aclanthology.org/2026.vardial-1.19/)
(94.54% on 7,830 Jaffna-Tamil words, better than eSpeak NG) and
[bhashini-ai/g2p](https://github.com/bhashini-ai/g2p).

`scripts/05_audit_g2p.py` is only needed if you take the pure Route C IPA path —
it confirms Kokoro's 178-id vocab has `ɻ ɳ ʈ ɾ ʋ ː` but **not `ɭ` (ள)**, which
is why Mithi aliases `ɭ → l` and merges ள/ல.

### Stage 5 — Training targets

Paradee dumps teacher durations / F0 / energy / features; Maya 2 has none.
With a **character-based flow-matching student you need none of them** — MAS
learns durations from audio and the model predicts mel directly. Skip
`scripts/03_build_features.py` (it is only for Route C: F0/energy/mel + a
`align()` hook for an MMS-CTC or MFA aligner).

For the Paradee renderer port, the teacher-derived targets you *do* need are
the two statistic losses computed from teacher audio: harmonic-to-noise energy
per band and pitch-synchronised upper-band modulation. Also read the
[*Teacher-in-the-Loop*](https://zenodo.org/records/23400040) follow-up, which
re-renders each training crop with the frozen teacher and the same excitation
to make the decoder stage-one target deterministic and supervises the
inverse-STFT head.

### Stage 6 — Training schedule (the quality-critical part)

Follow [Paradee's training README](https://github.com/sahilmahendrakar/paradee/blob/main/training/README.md),
with the Tamil character front end swapped in:

```bash
# text side (~4.23M): durations / F0 / energy / features
uv run python scripts/train_text.py s+mlp --steps 8000 --bs 32 --through-decoder

# decoder: spectrogram losses, then two GAN stages
uv run python scripts/train_decoder.py A                       # 50k steps, bs 16
uv run python scripts/train_decoder.py A --gan --mel-weight 10 \
   --init-from checkpoints/dec_A/last.pt --steps 5000 --bs 8 --tag _gan10
uv run python scripts/train_decoder.py A --gan --mel-weight 3 \
   --init-from checkpoints/dec_A_gan10/last.pt --steps 5000 --bs 8 --shards 8 --tag _gan3

# v1.1 head: 80 fps harmonic sines + shaped noise; the two statistic losses
X=(--head v2 --fine-stft --harm-weight 2 --mod-weight 5 --shards 999 --utmos)
uv run python scripts/train_vhead.py $X --steps 40000 --eval-every 10000 --tag 2_full
uv run python scripts/train_vhead.py $X --gan --mel-weight 3 --bs 8 \
   --init-from checkpoints/vh2_full/last.pt --steps 15000 --tag 2_fullgan

# assembly + int8 export
uv run python scripts/export_paradee_v1_1.py checkpoints/vh2_fullgan/last.pt
```

**Do not use the v1.0 head.** The buzz is the difference between "sounds nice"
and not: 1.0 measured 1.3 dB harmonic-to-noise energy vs Kokoro's 3.1 dB; 1.1
measured 3.9 dB and needed no phase filter. `--harm-weight` and
`--mod-weight` are what enforce that. The GAN stages are what Kuyil skipped.

**Renderer A/B:** train the same text side four times, decoding with
(1) Paradee v1.1 head, (2) frozen Kokoro iSTFTNet (Mithi's / Vachik's decoder),
(3) frozen Vocos (Indic Tiny TTS), (4) a distilled `c8c8_384` iSTFTNet using
[Ninada's Tamil config](https://huggingface.co/gnumanth/ninada) (`n_fft=16`,
`hop=4`, 30k adversarial steps). Same data, same steps. Then pick by blind
listening — `scripts/06_listening_test.py` builds the sheet — and cross-check
with `scripts/07_renderer_probe.py`. See §2b for why iSTFTNet is the fourth arm,
not the default. Route A's acoustic recipe
(125k steps, batch 32, ~10 h on one T4, `n_feats=100`, 4-step Euler,
`temperature=0.667`, EMA weights,
[config](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil/raw/main/config.json))
is the fallback if the Paradee port stalls.

### Stage 7 — Voices

Ship one voice (`Kayal`). Add a second later with a learned voice-vector table
and a third ONNX `voice` input, fine-tuning from the single-voice checkpoint
with replay of voice-1 audio (Paradee 1.2/1.3). Both tiny baselines report
their male voice as weaker; don't spend quality budget on it early.

### Stage 8 — Export

One int8 ONNX graph, character/phone ids → 24 kHz waveform. Expose
`/Clip_output_0` durations for word timestamps. Use Paradee's `ConvSTFT`
(Kokoro's `CustomSTFT` costs ~0.5 UTMOS and doesn't match `torch.stft`).
Verify ONNX vs PyTorch numerically for every voice before quantising; pin the
torch version — Paradee's int8 file is byte-identical only with a pinned torch.
Route D with the harmonic head: ~8.5 MB, 62× RT. With Vocos: ~23 MB int8
(acoustic int8 ≈ 9 MB + Vocos int8 ≈ 14 MB).

### Stage 9 — Evaluation (naturalness first)

| Priority | Metric | Tool / set | Target |
|---|---|---|---|
| **1** | **Blind AB preference** | ≥ 20 Tamil listeners, student vs Maya 2 / Indic Tiny TTS / Mithi / Kuyil / **Vachik Bhava (Tamil iSTFTNet)** / Ninada, on 40 sentences | no significant loss vs Paradee/Mithi; win vs Kuyil |
| **1** | **Buzz / renderer probe** | `scripts/07_renderer_probe.py`: harmonic-to-noise energy 2–4 kHz, periodicity, HF energy, spectral flatness. Reference: Kokoro 3.1 dB, Paradee 1.0 1.3 dB, 1.1 3.9 dB | ≥ 3 dB, no phase filter needed |
| 2 | CER | [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), NFC + punctuation→space, on **100 FLORES-200 Tamil** + **299 held-out** + your 500 | ≤ best baseline + 0.5 pt |
| 2 | Paired bootstrap | 10,000 resamples of per-sentence CER diff, 95% CI | report CI, "better" only if the whole interval is negative |
| 2 | Teacher-relative CER | **re-run Maya 2 on the same sentences with the same ASR** | ≤ teacher + 1.5 pt |
| 3 | Speaker similarity | SpeechBrain ECAPA cosine vs centroid | ≥ 0.75 |
| 3 | Speed / size | 1 CPU thread, int8 ONNX | ≥ 20× RT, ≤ 10 MB |
| 3 | Per-bucket CER | the 8 Stage-1 buckets | worst ≤ 2× overall |

`scripts/04_eval.py` implements CER, buckets, teacher/baseline deltas and paired
bootstrap; `scripts/06_listening_test.py` builds and tallies the blind AB test.
**UTMOS/NISQA are English-trained** — Paradee itself says non-English scores
only mean something relative to the teacher. Paradee 1.0 vs 1.1 had the same
UTMOS but very different sound — do not optimise it.

---

## 5. Tamil-specific quality checklist

| Issue | Why it hurts | Fix |
|---|---|---|
| Renderer / buzz | The difference you heard between Paradee and Kuyil | Paradee v1.1 head + GAN + `--harm-weight` / `--mod-weight`; never the v1.0 head |
| `ɭ` (ள) missing from Kokoro's IPA vocab | Mithi aliases `ɭ → l`, merging ள/ல | Character/phone front end (Route D); if Route C, extend the embedding table |
| `ɻ ɳ ʈ ɾ ʋ`, gemination, vowel length | Meaning-bearing contrasts | 74-char/phone vocab; dense training bucket; Kuyil's doubled-consonant rules |
| Grantha ஜ ஸ ஷ ஹ க்ஷ, ஸ்ரீ, `ஃ` | Sanskrit/English loans | Ensure vocab coverage (Indic Tiny TTS's does) |
| Agglutinative long words | Token-cap truncation | Chunk + long-word bucket |
| No lexical stress, phrase-level sandhi | eSpeak inserts English-like stress | Learn prosody from Maya 2 audio; no hand-written stress rules |
| English code-mix / Tanglish | Maya 2's hardest CER category | Transliteration lookup + code-mix bucket; Kuyil never *heard* Tanglish |
| ₹ / கோடி / லட்சம் / dates / URLs | Hardest normalisation | Reuse `latin-read-v1.4` or Maya's normaliser, verify by ear |
| Dialect / register | Studio models sound "read"; Maya 2 is conversational | Decide explicitly; conversational is the point of this project |
| Prosody flattening | Mithi's stated limitation | GAN stages + autoregressive prosody writer idea; train on full sentences |

---

## 6. Budget

| Phase | Compute | Wall time |
|---|---|---|
| 25–40 h Maya 2 corpus | 1× H100/4090 (≥12 GB, CUDA 12.8), sequential | ~4–8 h |
| ASR quality gate (2 judges) | 1 GPU | ~2–4 h |
| Real-data prep (Rasa, 32 h, QA overlays ready) | CPU | ~2 h |
| Text side + decoder + head (Paradee schedule) | M4 Pro 24 GB or 1 GPU | ~3–7 days |
| Renderer A/B (3 decoders) | 1 GPU | ~2–3 days |
| Export, quantise, eval, listening test | CPU | ~2 days |
| **MVP** (2k sentences, fine-tune Indic Tiny TTS acoustic, AB test) | 1 GPU + laptop | **2–3 days** |

Disk: ~6 GB WAV + ~7 GB intermediates; budget 40 GB.

---

## 7. Decision tree

```
Naturalness is the spec (Paradee/Mithi nice, Kuyil not)
└─ Keep: Maya 2 teacher audio + Paradee v1.1 head + GAN + harm/mod losses
   Front end: Tamil characters (no G2P, no aligner) <- Indic Tiny TTS / Kuyil
   Renderer A/B by blind listening:
     ├─ harmonic head wins  -> ~8.5 MB int8, ~62x RT   (best fit)
     ├─ iSTFTNet wins       -> Mithi-like, larger
     └─ Vocos wins           -> ~23 MB int8, Route A fallback
   Kuyil: size/CER floor + Tamil phone rules ONLY, never the final renderer
```

---

## 8. Pitfalls and licensing

- **Never batch teacher requests** — Maya 2 seeds are reproducible only for
  isolated requests ([limitations](https://github.com/MayaResearch/maya2-native#limitations)).
- **Do not compare published CERs across benchmarks** (§0).
- **Do not optimise UTMOS** — it missed Paradee's buzz entirely.
- **Licences:** Maya 2 weights/engine **Apache-2.0**, Mimi **CC-BY-4.0**
  (attribution; you don't redistribute it since you learn from waveforms).
  Indic Tiny TTS acoustic weights **CC-BY-4.0**, code **MIT**, Vocos **MIT**,
  some romanisation tables **CC-BY-SA-4.0** (avoid if you need permissive).
  Kuyil weights **CC-BY-4.0**, code **Apache-2.0**, FARGAN Apache-2.0/BSD.
  Rasa Tamil `ta_F`/`ta_M` **CC-BY-4.0**; the English IndicTTS voices in that
  dataset have a separate IIT Madras "ALL RIGHTS RESERVED" licence — don't use
  those. `SPRINGLab/IndicTTS_Tamil` carries an IIT Madras notice; check terms
  before commercial use. Paradee, Mithi, Kokoro: **Apache-2.0**. eSpeak NG is
  **GPL-3.0** — Route D doesn't need it.
- **Teacher ceiling:** a student cannot exceed its teacher on the teacher's
  strengths. Aim to match Maya 2's naturalness at 1/200th the size, and prove it
  with a listening test.
- **Voice cloning:** use built-in synthetic personas; Rasa/Kuyil voices are
  real people — do not impersonate.
- **Pin torch for ONNX export.**

---

## 9. Sources

- [Paradee](https://github.com/sahilmahendrakar/paradee) ·
  [training README](https://github.com/sahilmahendrakar/paradee/blob/main/training/README.md) ·
  [paper arXiv:2610.06817](https://arxiv.org/abs/2610.06817) ·
  [Teacher-in-the-Loop follow-up](https://zenodo.org/records/23400040)
- [Maya 2 Native card](https://huggingface.co/maya-research/maya2-native) ·
  [engine](https://github.com/MayaResearch/maya2-native) ·
  [Python API](https://github.com/MayaResearch/maya2-native/blob/main/maya3/api.py)
- [Indic Tiny TTS: Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil) ·
  [config.json](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil/raw/main/config.json) ·
  [indic-tts-mini-24k](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-mini-24k) ·
  [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)
- [Kuyil 1.4M](https://huggingface.co/zhagaramlabs/kuyil-1.4m) ·
  [Kuyil code](https://github.com/zhagaramlabs/kuyil) ·
  [IndicTTS Tamil](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Tamil)
- [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny) ·
  [v1 Edge](https://huggingface.co/Oomni/mithi-v1-edge) ·
  [v1 Flash](https://huggingface.co/Oomni/mithi-v1-flash) ·
  [SnackOnAI teardown](https://www.snackonai.com/p/mithi-v1-flash-shrinks-indian-speech-by-moving-autoregression-from-audio-to-phonemes)
- [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) ·
  [FLORES-200](https://huggingface.co/datasets/facebook/flores) ·
  [Vocos](https://huggingface.co/charactr/vocos-mel-24khz)
- **Renderer research:** [Vachik Bhava Indic 82M](https://huggingface.co/viswamaicoe/vachik-bhava-indic-82M) ·
  [Ninada card](https://huggingface.co/gnumanth/ninada) ·
  [Ninada paper](https://arxiv.org/html/2611.10035v2) ·
  [iSTFTNet (ICASSP 2022)](https://arxiv.org/abs/2203.02395) ·
  [iSTFTNet2 (Interspeech 2023)](https://www.isca-archive.org/interspeech_2023/kaneko23_interspeech.pdf) ·
  [Vocos paper comparison](https://arxiv.org/html/2306.00814) ·
  [WaveNeXt (ASRU 2023)](https://ast-astrec.nict.go.jp/release/preprints/preprint_asru_2023_okamoto.pdf) ·
  [Revisiting Vocos (IWAENC 2026)](https://audiolabs-erlangen.de/content/resources/NLUI/00_2026-IWAENC-vocoder/main.pdf) ·
  [BigVGAN](https://gwern.net/doc/www/arxiv.org/121bdadeba13864be24668618b142f935230fa39.pdf)
- [VarDial 2026 Tamil IPA tool](https://aclanthology.org/2026.vardial-1.19/) ·
  [bhashini-ai/g2p](https://github.com/bhashini-ai/g2p)
- [Interspeech 2026 Indic speaker adaptation](https://www.isca-archive.org/interspeech_2026/kumar26e_interspeech.pdf) ·
  [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)

---

## 10. Files in this workspace

| File | Purpose |
|---|---|
| [configs/tamil.yaml](configs/tamil.yaml) | Single source of truth for every setting |
| [scripts/01_build_prompts.py](scripts/01_build_prompts.py) | Tamil corpus builder, stratification, holdout |
| [scripts/02_gen_teacher.py](scripts/02_gen_teacher.py) | Deterministic, resumable Maya 2 audio generation + QC |
| [scripts/03_build_features.py](scripts/03_build_features.py) | F0/energy/mel + aligner hook — **Route C only** |
| [scripts/04_eval.py](scripts/04_eval.py) | IndicConformer CER, buckets, paired bootstrap, teacher delta |
| [scripts/05_audit_g2p.py](scripts/05_audit_g2p.py) | Kokoro IPA vocab audit — **Route C only** |
| [scripts/06_listening_test.py](scripts/06_listening_test.py) | **Blind AB/MOS sheet + tally** — the primary metric |
| [scripts/07_renderer_probe.py](scripts/07_renderer_probe.py) | Paradee's harmonic-to-noise / periodicity "buzz" probe for renderer A/B |

Stages 1, 2 and 9 run end-to-end. Stage 5's feature/alignment work is only
for Route C; Route D skips it. Stage 6 uses Paradee's `training/` with a Tamil
character front end swapped in.
