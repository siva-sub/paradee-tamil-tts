# Tamil TTS distillation (Paradee-style)

A concrete recipe for distilling a **Tamil-capable Kokoro-82M** into a tiny,
CPU-only model with [Paradee](https://github.com/sahilmahendrakar/paradee)'s
half-wise distillation, plus an optional transfer to Maya 2's voice.

- **[PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md)** — **the primary TTS plan** (read this first).
- **[PLAN.md](PLAN.md)** — the earlier Maya-2-first plan; keep for renderer research (iSTFTNet vs Vocos vs harmonic head), the Tamil quality checklist and the listening-test protocol.
- **[STT_PLAN.md](STT_PLAN.md)** — the companion **space-efficient Tamil speech-to-text** plan (X-ASR / Kili / Scicom / MERaLiON-3 / Shruti recipes).
- **[HOKKIEN_PLAN.md](HOKKIEN_PLAN.md)** — Singapore Hokkien port: MERaLiON-OmniVoice teacher analysis, native voices, Hanzi→POJ→IPA+tone G2P/sandhi design, kikiri→Paradee route with gates (builds on [QWEN_TO_KOKORO.md](QWEN_TO_KOKORO.md)).
- **[configs/tamil_kokoro.yaml](configs/tamil_kokoro.yaml)**, **[configs/tamil.yaml](configs/tamil.yaml)**, **[configs/stt.yaml](configs/stt.yaml)** — every knob in one place.
- **[scripts/](scripts/)** — runnable scaffolding: prompt corpus, two teacher-generation paths, eval, blind listening test, renderer "buzz" probe, Tamil ASR scoring.
- **[modal_app.py](modal_app.py)** · **[configs/modal.yaml](configs/modal.yaml)** · **[modal_support/patch_paradee.py](modal_support/patch_paradee.py)** — the whole Track A pipeline on Modal (volume `paradee-tamil-data`, 12 resumable stages).

## What changed (10 Dec 2026)

[ragunath-ravi/Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil)
is a **full two-stage StyleTTS2 fine-tune of Kokoro-82M on 49.67 h of Tamil
Rasa speech**, Apache-2.0, with:

- the **identical config** (`n_token: 178`, `hidden_dim: 512`, `style_dim: 128`) and
  the **same 178-token IPA vocabulary**;
- the **same modules** Paradee dumps (`bert`, `bert_encoder`, `predictor`,
  `text_encoder`, `decoder`);
- two **Kokoro-format voicepacks** `(510, 1, 256)` (`ta_female`, `ta_male`).

So Paradee's `gen_teacher.py` now runs almost verbatim and saves the teacher's
**own durations / F0 / energy / phoneme features / audio**. This removes the two
hardest parts of the earlier plan — the Tamil forced aligner and learning a G2P
for the training corpus — and needs **no student architecture changes**.

Design rules that still hold:

1. **Naturalness is the primary metric** — you judged Paradee (English) and Mithi
   nice, Kuyil not. Keep Paradee's **v1.1 harmonic head + GAN + harmonic/modulation
   statistic losses**; the teacher's iSTFTNet is the weakest renderer on objective
   metrics and phase is its weak point, so the student may sound *cleaner*.
2. **Benchmark the teacher first** — its card publishes no CER, MOS or listening
   test. A student cannot exceed its teacher.
3. **Fix `ɭ → l` / `ʉ → u`** — those aliases were used in *training*, so editing
   only the student vocab does nothing; either ship a learned Apache-clean G2P
   with the same aliases, or re-fine-tune the teacher with an extended vocab.
4. **Maya 2 voices withdrawn** — a pseudo-intermediate distillation attempt
   (Kayal + Siddhant as rows 2–3) produced unrecognizable audio and was
   reverted; the current release is the 2-voice Kokoro model.
5. **Published CERs are not comparable** across model cards. Re-run everything
   on one held-out set with one ASR, plus a blind listening test.

## Running on Modal (11 Dec 2026)

```bash
modal run modal_app.py --stage smoke     # CPU check: torch/espeak/scripts/volume
modal run modal_app.py --stage audit     # L4: 24 Tamil teacher sentences -> shards + WAVs
modal run modal_app.py --stage build_prompts
modal run modal_app.py --stage gen_teacher --limit 500   # slice first, then full run
modal run modal_app.py --stage gen_teacher
modal run modal_app.py --stage regen     # CPU re-render, fixed seeds (resumable)
modal run modal_app.py --stage train_text
modal run modal_app.py --stage train_decoder1
modal run modal_app.py --stage train_decoder_gan10
modal run modal_app.py --stage train_decoder_gan3
modal run modal_app.py --stage train_vhead
modal run modal_app.py --stage train_vhead_gan
modal run modal_app.py --stage export    # -> /data/outputs/paradee_v1.1/*.onnx
modal volume get paradee-tamil-data outputs/paradee_v1.1 ./out/paradee_v1.1
```

Smoke and audit both pass on the `sivasub987` workspace (torch 2.15.0+cu132,
espeak-ng present, volume `paradee-tamil-data` readable/writable). Every
training stage resumes from `checkpoints/<run>/last.pt` on the volume, so a
timeout just means re-running the same stage. Details:
[PLAN_KOKORO_TAMIL.md §8b](PLAN_KOKORO_TAMIL.md#8b-running-it-on-modal-scaffolded-2026-12-11).

## 🔊 Voice samples

**Demo sentences** (clean Tamil, no English/numbers — exercising ழ ல ள ண ந), all four voices:

“அழகான தமிழ் மொழியின் வளத்தைக் கண்டு பலர் வியந்து மகிழ்ந்தனர்.”

![ta_female demo1](samples/demo/ta_female_demo1.wav)
![ta_male demo1](samples/demo/ta_male_demo1.wav)
![maya_kayal demo1](samples/demo/maya_kayal_demo1.wav)
![maya_siddhant demo1](samples/demo/maya_siddhant_demo1.wav)

“பள்ளி மாணவர்கள் பழம் பகிர்ந்து அளவளாவினர்.”

![ta_female demo2](samples/demo/ta_female_demo2.wav)
![ta_male demo2](samples/demo/ta_male_demo2.wav)
![maya_kayal demo2](samples/demo/maya_kayal_demo2.wav)
![maya_siddhant demo2](samples/demo/maya_siddhant_demo2.wav)

**Held-out sentences** (student + teacher):

- “மிகச் சிரமமான சாகசக் காட்சிகளில்கூட துணை நடிகர்களைப் பயன்படுத்தாமல் சொந்தமாகவே நடித்தார்.”
  - [ta_female student](samples/voices/ta_female_student.wav) · [teacher](samples/voices/ta_female_teacher.wav)
  - [ta_male student](samples/voices/ta_male_student.wav) · [teacher](samples/voices/ta_male_teacher.wav)
  - [maya_kayal student](samples/voices/maya_kayal_student.wav) · [teacher](samples/voices/maya_kayal_teacher.wav)
  - [maya_siddhant student](samples/voices/maya_siddhant_student.wav) · [teacher](samples/voices/maya_siddhant_teacher.wav)
- “பி.எச்.பி திறந்த மூல நிரல் மொழியாகும்.” — [female student](samples/voices/ta_female_student_2.wav) · [male student](samples/voices/ta_male_student_2.wav) · [kayal student](samples/voices/maya_kayal_student_2.wav) · [siddhant student](samples/voices/maya_siddhant_student_2.wav) · [female teacher](samples/voices/ta_female_teacher_2.wav) · [male teacher](samples/voices/ta_male_teacher_2.wav) · [kayal teacher](samples/voices/maya_kayal_teacher_2.wav) · [siddhant teacher](samples/voices/maya_siddhant_teacher_2.wav)
- “West , ஆகத்து 9, 1915 - நவம்பர் 2, 1998) ஓர் அமெரிக்க வான்நிலவியலாளர் ஆவார்.” — [female student](samples/voices/ta_female_student_3.wav) · [male student](samples/voices/ta_male_student_3.wav) · [female teacher](samples/voices/ta_female_teacher_3.wav) · [male teacher](samples/voices/ta_male_teacher_3.wav)
- “1996-2003 ஆம் ஆண்டின் காலகட்டத்தில் 51 சதவீதம் உயர்ந்தது.” — [female student](samples/voices/ta_female_student_4.wav) · [male student](samples/voices/ta_male_student_4.wav) · [female teacher](samples/voices/ta_female_teacher_4.wav) · [male teacher](samples/voices/ta_male_teacher_4.wav)

Playable embeds are on the [HF model card](https://huggingface.co/sivasub987/paradee-tamil-tts#-voice-samples).

## Published (11 Dec 2026)

- **Hugging Face (model + weights + training code):**
  [sivasub987/paradee-tamil-tts](https://huggingface.co/sivasub987/paradee-tamil-tts)
  — `paradee_int8.onnx`, `paradee.onnx`, clean `pytorch/*.pt` (text side,
  decoder, v1.1 head), samples, model card with full attribution.
- **GitHub (code, plans, analysis):**
  [siva-sub/paradee-tamil-tts](https://github.com/siva-sub/paradee-tamil-tts)
  — Modal app, local training scripts 01–11, configs, [PARADEE_ANALYSIS.md](PARADEE_ANALYSIS.md),
  [NOTICE](https://github.com/siva-sub/paradee-tamil-tts/blob/main/NOTICE) with thanks to every upstream project.

Full resumable training checkpoints with optimizer state (**542 MB**, 16 `.pt` files) are on Hugging Face under [`checkpoints_full/`](https://huggingface.co/sivasub987/paradee-tamil-tts/tree/main/checkpoints_full) — drop them into `training/checkpoints/<stage>/last.pt` to resume any stage.

**Four-voice release (v3, corrected):** `paradee_tamil_mv4_int8.onnx` on HF — Maya 2 voices (`maya_kayal` 2, `maya_siddhant` 3) via real Kokoro teachers fine-tuned on Maya audio (kikiri StyleTTS2), plus the ள/ல merger fix (distinct `ɭ=26`/`ʉ=27` gap-id tokens, corrected IPA everywhere, minimal-pair gate). Replaces the withdrawn pseudo-label MV4. Full checkpoints in `checkpoints_full_mv180/` + `checkpoints_full_mv4/`.

**Multi-voice release (v2):** `paradee_tamil_mv_int8.onnx` on HF adds `ta_male` second voice (Paradee 1.2-style style tables, `voice` input 0=female/1=male, same 8.49 MB) with clean + full checkpoints under `checkpoints_full_mv/`. Maya 2 voices (Kayal + male) are the planned next rows (generation POC validated on Modal; see `samples/maya_poc/`).

## Final model (11 Dec 2026)

Full Paradee schedule executed on Modal from [Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil):
20.71 h teacher corpus → text side (8k) → decoder A (50k) → GAN ×2 (5k+5k) →
v1.1 harmonic head (40k + 15k GAN) → export. All checkpoints are on the
`paradee-tamil-data` volume under `work/paradee/training/checkpoints/`
(`text_s+mlp`, `dec_A`, `dec_A_gan10`, `dec_A_gan3`, `vh2_full`, `vh2_fullgan`).

Exported model in [out/paradee_tamil_v1/](out/paradee_tamil_v1/):
**`paradee_int8.onnx` — 8.49 MB, ~28–32× real-time on 1 CPU thread**,
inputs `input_ids` (178-token IPA ids, 0-padded) + `speed`, output 24 kHz
waveform. Head-check vs PyTorch 1.9e-07. Probe vs teacher on held-out clips:
periodicity 0.77 vs 0.74, HNR 2.06 vs 1.84 dB. Analysis and adaptation map:
[PARADEE_ANALYSIS.md](PARADEE_ANALYSIS.md).

## Citation

```bibtex
@misc{paradee_tamil_2026,
  title  = {Paradee Tamil: Distilling Kokoro-82M-Tamil into a 7.88M-Parameter Tamil TTS},
  author = {Sivasubramanian Ramanathan},
  year   = {2026},
  url    = {https://huggingface.co/sivasub987/paradee-tamil-tts}
}
```

Parameters (exact): text side 4,231,924 (bert 846,080; bert_encoder 49,344; predictor 2,162,740; text_encoder 812,160; asr_proj 361,472; style 128) + decoder 3,652,670 (encode 751,944; decode 1,877,738; head 990,018; asr_res 32,896; style 64) = 7,884,594.
