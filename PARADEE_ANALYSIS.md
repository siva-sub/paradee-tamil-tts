# Paradee analyzed (1.0 → 1.3), and its adaptation to Kokoro-82M-Tamil

> Companion to [PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md) (the execution plan)
> and [modal_app.py](modal_app.py) (the Modal implementation).
> Sources: Paradee repo (`training/`, paper arXiv:2610.06817), Kokoro-82M-Tamil
> card + demo Space `app.py`, semidark/kikiri-tts, semidark/kokoro fork.

---

## 1. What Paradee is, mechanically

Paradee is a **half-wise, sequence-level distillation** of Kokoro-82M
(StyleTTS2 + iSTFTNet, 81.8M params, 325 MB fp32) into **7.88M params /
8.5 MB int8**, running ~62× real time on one CPU thread. Nothing is distilled
logit-by-logit; the teacher *generates a corpus* and every intermediate tensor
is saved, then two small students are regressed against them half by half:

```
gen_teacher.py   Kokoro reads 12,000 WikiText-103 sentences (23.9 h)
                 saves per sentence: ids, dur, pred_dur, d, t_en, F0, N, audio
                 (phoneme features t_en are 512-d, rank ~430 for 99% variance)
regen_audio.py   re-renders every waveform on CPU, fixed seed per sentence
                 (Kokoro's STFT differs CPU vs GPU/MPS; decoder trains on the
                  CPU render. Ships a debug copy as audio_mps.)

train_text.py    TextStudent "s+mlp" (4.23M): predicts dur, F0, N, asr_tok
                 losses: log-duration L1, F0 L1/100, energy L1, asr L1
                 optional --through-decoder: log-mel loss through the frozen
                 teacher (or student) decoder on a random 48-frame segment
                 resume: checkpoints/text_<preset>/last.pt every 500 steps
                 eval every 2000: held-out losses, duration MAE (frames),
                 F0 RMSE on voiced frames, DTW log-mel vs teacher audio

train_decoder.py StudentDecoder preset "A" (3.85M): asr+F0+N+style -> waveform
                 stage 1: log-mel L1 + multi-resolution STFT (50k steps, bs16)
                 stage 2: + MPD/MRD GAN + feature matching, mel-weight 10 (5k, bs8)
                 stage 3: mel-weight 3 (5k, bs8, shards 8)
                 mel-weight anneals 45 (default) -> 10 -> 3 as GAN takes over
                 optional --matched-source/--head-weight/--phase-weight:
                   distil the teacher's iSTFT head on the teacher's own
                   excitation crop (deterministic target; see §3, lesson 8)

train_vhead.py   (1.1) replaces decoder A's generator with SourceFilterHead2
                 trunk loads from dec_A_gan3; head from scratch
                 losses: spec + fine-STFT (64/128 windows) + harm-weight 2
                   (harmonic vs between-harmonic energy, 1 kHz bands, 1-9 kHz)
                   + mod-weight 5 (pitch-pulsed upper-band loudness, v2 only)
                 stage 2: GAN mel-weight 3 (15k steps)

export_*.py      joins text student + decoder, NO joint fine-tuning
                 verifies rewritten head == torch head on identical noise
                 writes fp32 ONNX + int8 copy (per-channel int8 matrices,
                 fp16 vectors, DFT bases regenerated at load, not stored)
                 verifies ONNX length == torch length, measures 1-thread RTF
```

Parameter budget (1.0 paper): text side 4.23M + decoder 3.85M ≈ 8.07M;
1.1 head swap → 7.88M. Speed comes from the decoder **never upsampling in the
head** and from everything except the frame-rate trunk being analytic.

### Script inventory (`training/scripts/`)

| Script | Role | 1.0 | 1.1 | 1.2 | 1.3 |
|---|---|:-:|:-:|:-:|:-:|
| `gen_teacher.py` | dump teacher intermediates | ● | ● | ● | ● |
| `regen_audio.py` | CPU re-render, fixed seeds | ● | ● | ● | ● |
| `common.py` | teacher load, weight-norm fuse, `cpu_source_stft`, DTW/mel metrics | ● | ● | ● | ● |
| `student.py` | TextStudent (Kokoro modules at smaller widths) + learned style row(s) | ● | ● | voice rows | 8 rows |
| `train_text.py` | text-side regression (+ optional through-decoder) | ● | ● | ● | ● |
| `student_decoder.py` | StudentDecoder presets A–W2/L (Kokoro Decoder, configurable widths) | ● | trunk only | ● | ● |
| `train_decoder.py` | decoder stages 1–3 (+ matched-source experiments) | ● | ● trunk | ● | ● |
| `discriminators.py` | MPD + multi-resolution discriminator, `d_loss`/`g_loss` | ● | ● | ● | ● |
| `phase_lock.py` | parameter-free 2–8 kHz phase-locking filter (experiment) | ● | — | — | — |
| `vhead.py` | SourceFilterHead (v1) / SourceFilterHead2 (v2) + `VDecoder` | — | ● | ● | ● |
| `train_vhead.py` | head training + harm/mod/flat/phase statistic losses | — | ● | ● | ● |
| `export_paradee.py` | 1.0 export: decoder A + `Lock` phase filter in-graph | ● | — | — | — |
| `export_paradee_v1_1.py` | 1.1 export: v2 head, no filter, ConvSTFT, DFT-base generation | — | ● | base | base |
| `export_paradee_v1_2.py` | multi-voice export (third ONNX input `voice`) | — | — | ● | ● |
| `quantize_student.py` | weight-only int8 quality probe (PyTorch) | ● | ● | ● | ● |
| `eval_full.py` / `rtf.py` / `utmos.py` / `wer.py` | held-out eval WAVs, speed, UTMOS, Whisper WER | ● | ● | ● | ● |

---

## 2. Version-by-version: what changed and what it taught

### 1.0 — prove half-wise distillation works (single voice `af_heart`)

- Students are **Kokoro's own modules at smaller widths**, not new architectures:
  `TextStudent("s+mlp")` = CustomAlbert(256/6 layers/4 heads, interleaved 768)
  + ProsodyPredictor at hidden 192/style 32 + TextEncoder, plus a 2-layer MLP
  projection to the teacher's 512-d `asr` space (added because teacher `t_en`
  is rank ~430 — a linear projection from 192 dims loses too much).
  `StudentDecoder("A")` = Kokoro Decoder at AdaIN width 256 / upsample-init 128.
- The learned style is a **constant vector** (`style`, randn×0.1) replacing the
  voicepack row — 1 voice = 1 row.
- Decoder quality needs the GAN stages: spectrogram-only is muffled; mel-weight
  annealing 45→10→3 lets adversarial loss take over without destabilising.
- **Buzz problem:** the distilled iSTFTNet's phase above ~2 kHz is wrong, heard
  as a slight buzz. UTMOS (4.41) and WER (5.9%) looked fine — only listening
  caught it. Objective correlate: harmonic-to-noise energy 2–4 kHz was
  **1.3 dB** (teacher/Kokoro 3.1 dB).
- Fix shipped in 1.0: parameter-free **phase-locking filter** (`phase_lock.py`,
  export `Lock` module, L=33 smoothing): in voiced frames, bins 2–8 kHz take
  source phase + smoothed(student−source phase), magnitude unchanged.
  Listener test: L=9 slightly better, L=17 ≈ teacher phase. It works, but it is
  a patch on a symptom (see 1.1).
- Paper numbers (PyTorch, M4 Pro 1 thread): Paradee 1.0 25× RT vs Kokoro 7.6×;
  UTMOS 4.41 vs 4.52; WER 5.7% vs 5.7%. ONNX int8: 8.45 MB.

### 1.1 — fix the cause, not the symptom (the big lesson)

- Replace the generator **and** delete the phase filter: `SourceFilterHead2`
  works at 80 fps (300-sample F0 frames) on decoder A's trunk and **never
  upsamples**. It builds a clean sine bank from F0 (64 harmonics, phase
  accumulated in float64, muted >11 kHz/unvoiced), then predicts only:
  smooth harmonic gain + phase (mel-spaced G=80 points, interpolated),
  one **pulse shift** per frame (whole-waveform delay as a fraction of the
  pitch period), plain-noise gain, **pitch-pulsed noise** gains
  (`noise·cos/sin(m·φ)`, m=1,2 — Kokoro's upper bands are mostly this), and a
  short-window (150/75) **burst noise** path for consonant onsets.
  Phase is right *by construction*; the net learns envelope + slow correction.
- Two new **statistic losses** (not waveform losses — noise can't be matched
  sample-wise): `--harm-weight 2` matches harmonic-vs-between energy per
  1 kHz band (1–9 kHz, voiced frames); `--mod-weight 5` matches how each upper
  band's loudness pulses with the pitch (depth+timing, 1× and 2× F0, 50 ms).
  Spectrogram losses alone leave upper harmonics too clean → buzzy.
- `--fine-stft`: 64/128-sample STFT losses so the loss sees intra-period pulsing.
- Export: `ConvSTFT` (exact torch.stft semantics via conv1d) replaces Kokoro's
  `CustomSTFT`, which costs ~0.5 UTMOS (replicate vs reflect padding, DC/Nyquist
  sign flips on the ±π branch cut, wrong inverse scaling).
  `common.cpu_source_stft()` makes training-time STFTs CPU-canonical for the
  same reason (MPS/CUDA flips phase sign on strong harmonic bins).
- Result: 7.88M, 8.5 MB int8, **62× RT** (vs 18× for 1.0's ONNX), UTMOS 4.39,
  WER 5.9% — same scores, audibly cleaner, HNR 2–4 kHz **3.9 dB** (above
  Kokoro's 3.1). **Lesson: measure the buzz statistic, not UTMOS.**
- Development honesty in the README: the released head was *not* trained by the
  published commands from scratch — it accumulated ~41k steps across staged
  experiments before the final 40k + 15k runs. Budget accordingly.

### 1.2 — voices are a table, not a model

- Each half gets a **learned voice table**: `style = Parameter(n_voices × style_dim)`;
  forward takes `voice` index; ONNX gains a third input `voice` int64.
- `load_voices()` / `VDecoder.load_ckpt()` expand the table by repeating row 0,
  so a 1-voice checkpoint becomes the init for N voices.
- Recipe: start from 1.1, fine-tune both halves on 12,000 sentences *per voice*
  (all voices mixed). Cost: ~zero parameters (a few hundred floats), same size
  and speed. Quality cost is real but small: `bf_isabella` was furthest from
  its teacher (UTMOS 4.06 vs 4.41, WER equal).

### 1.3 — languages are also just table rows (if the vocab covers them)

- Kokoro's 178-token IPA vocab already covers Hindi/French/Spanish phones, so
  **no architecture change at all**: English voice numbers 0–3 kept, new voices
  appended 4–7 (`hf_alpha`, `hm_omega`, `ff_siwis`, `em_alex`), same 8.5 MB.
- Both halves init from 1.2 and train further on Kokoro reading Wikipedia
  sentences in each new voice, replaying English. Hindi degraded most:
  UTMOS 3.99/3.82 vs teachers 4.29/4.09, WER ~21.7% vs ~20% (largely Whisper
  spelling ambiguity — Paradee's own caveat). French/Spanish ≈ teacher WER.
- **Phonemes without eSpeak:** since 1.3.1 the package ships a learned 0.76M
  ONNX G2P (word + 1 letter of context each side — enough for French liaison,
  Spanish lenition, phrase-final stress) + exception lexicon (words it gets
  wrong + 3k most common per language) + number-piece tables, trained on
  eSpeak output over 400k Wikipedia sentences/language. Phoneme-char error vs
  eSpeak: 0.6–1.7%; Whisper WER within 0.3 pts of using eSpeak itself.
  Motivation is purely licensing: eSpeak NG is GPL-3.0.

### Cross-version lessons

1. **Save everything.** The 6.9 GB of intermediates (incl. the *teacher's own*
   durations/F0/energy/features) is what makes half-wise training possible at
   all. Corpus generation is the highest-leverage step; 12k sentences sufficed
   for English voices at 8M params.
2. **Determinism is a feature.** CPU re-render with per-sentence seeds +
   `cpu_source_stft` removes device-numerics as a confound between training
   (MPS/GPU) and shipping (CPU ONNX).
3. **Held-out discipline:** first 200 rows of shard 0 are held out *forever*;
   eval WAVs + DTW log-mel + duration-delta every N steps; never select
   checkpoints on training data.
4. **Resumability everywhere:** `last.pt` (weights+optimizer+step+discriminator)
   every 500 steps; re-running a command continues. This is what makes a
   multi-day schedule survivable on one laptop — and on Modal timeouts.
5. **Statistic losses for stochastic parts.** Noise excitation can't be
   waveform-matched; match its *statistics* (harmonicity, pulsing, flatness).
   The follow-up "Teacher-in-the-Loop" report pushes further: re-render each
   training crop with the frozen teacher on the *same* excitation (the code's
   `--matched-source`) so stage-1 targets are deterministic, and supervise the
   teacher's iSTFT head (`--head-weight`/`--phase-weight`). We do not use
   matched-source in v1 (it needs a correctly-loaded teacher decoder in the
   training loop); it is the first upgrade if decoder quality plateaus.
6. **Verify export numerically.** Head-vs-torch max-diff on identical noise,
   ONNX-vs-torch output length, 1-thread RTF — all printed by the export script.
   Pin torch: the released int8 file is byte-identical only with torch 2.14.1.
7. **UTMOS/WER don't measure buzz.** Use the HNR statistic + listening.

---

## 3. Adaptation map: Paradee (English Kokoro) → Tamil Kokoro

| Paradee component | English original | Tamil adaptation | Where |
|---|---|---|---|
| Teacher weights | `hexgrad/Kokoro-82M` via `KPipeline(lang_code="a")` | `ragunath-ravi/Kokoro-82M-Tamil` via `KModel(config=…, model=…)` — **plus mandatory g/v key remap** (see §8b of PLAN: checkpoint uses `parametrizations.weight.original0/1`, pip kokoro builds `weight_g/weight_v`; silent `strict=False` fallback = noise audio, F0≈5) | `09_*.py:load_model`, patcher template |
| Voice | `af_heart` voicepack row | `ta_female.pt` `(510,1,256)`, same `ref[T-3]` indexing | `09_*.py`, patcher (`af_heart→ta_female` globally) |
| G2P | misaki (en) + learned ONNX | `espeak-ng -v ta` + `ɭ→l`, `ʉ→u` (matches teacher *training* preprocessing) | `09_*.py:tamil_to_ipa` |
| Eval sentences | 5 English `SENTS` | 5 Tamil (retroflex/geminate/vowel-length) | patcher |
| Corpus | WikiText-103, 12k sents | Tamil Wikipedia sentences, **12k** prompts, 500 held out, stratified buckets | `01_build_prompts.py` + Modal |
| Shards | `data/teacher/shard_*.pt`, keys above | identical keys; `/data/teacher/shards/` symlinked into training tree | `modal_app.py:ensure_paradee` |
| Device | MPS default everywhere | `--device cuda` on GPU stages; CPU for `regen`/export | `modal_app.py` commands |
| Text student | `s+mlp`, `n_token=178` | **unchanged** (vocab already 178; Tamil phones except ɭ/ʉ are in it) | — |
| Decoder | preset `A`, stages 50k/GAN10/GAN3 | **unchanged schedule** | `modal_app.py` |
| Head | v2 + `--harm-weight 2 --mod-weight 5 --fine-stft` | **unchanged; `--utmos` omitted** (English-trained, invalid for Tamil) | `modal_app.py:train_vhead` |
| Export | `export_paradee_v1_1.py` (1 voice) | unchanged script; checkpoints from our runs | `modal_app.py:export_onnx` |
| Voices | 1 → 4 → 8 via table | **1 first** (`ta_female`); `ta_male` later via table expansion + replay (1.2 recipe) | future |
| Runtime G2P | learned ONNX (1.3.1) | **post-v1**: train Tamil learned G2P (Option A) or re-fine-tune teacher with ɭ/ʉ split (Option B) | §3 of PLAN |

Deliberately *not* adapted in v1: student widths/presets, frame grid
(600-sample frames, F0 at 300-sample hops), losses, steps, shard size (500),
held-out rule (our prompts hold out 500 before sharding; then shard-0-first-200
rule applies inside training as usual — note this double holdout is fine).

One adaptation *risk* to verify before long training: prompt text containing
digits/₹/Latin. eSpeak-Tamil handling of those decides whether the teacher
reads them correctly; if it drops/garbles them, add a Tamil number verbaliser
in `tamil_to_ipa` (see execution log). Code-mix bucket sentences are the
known weak spot (teacher card admits stiff loanword/sandhi handling).

---

## 4. Execution plan (Modal, checkpoints as gates)

Volume `paradee-tamil-data:/data`. Each stage is a Modal function in
`modal_app.py`; each Paradee trainer resumes from `last.pt`.

| # | Stage (command) | Output checkpoint / artifact | Gate before proceeding |
|---|---|---|---|
| 0 | `--stage audit` ✅ done | `/data/audit/teacher_v3/shard_0000.pt` (24 rows) | F0 mean ~213 Hz, RMS CV >0.3, probe periodicity >0.6 |
| 1 | `--stage build_prompts --n 12000` | `/data/prompts/{train,heldout}.jsonl` | 11,500 train / 500 heldout lines, bucket counts sane |
| 2 | `--stage gen_teacher` (L4) | `/data/teacher/shards/shard_*.pt` (~24 shards) | manifest hours ≈20h+, spot-check shard audio stats |
| 3 | `--stage regen` (CPU×8) | same shards, `audio_cpu=True`, `audio_mps` kept | completes without NaN; spot-check 1 wav |
| 4 | `--stage train_text` (A10G) | `checkpoints/text_s+mlp/last.pt` | eval log: duration MAE ↓, F0 RMSE sane (~10–20 Hz) |
| 5 | `--stage train_decoder1` | `checkpoints/dec_A/last.pt` | DTW log-mel decreasing |
| 6 | `--stage train_decoder_gan10` | `checkpoints/dec_A_gan10/last.pt` | listen to held_*.wav eval outputs |
| 7 | `--stage train_decoder_gan3` | `checkpoints/dec_A_gan3/last.pt` (vhead trunk) | HNR probe on held wavs ≥ teacher-ish |
| 8 | `--stage train_vhead` | `checkpoints/vh2_full/last.pt` (+ step snapshots) | harm loss ↓, eval DTW ↓ |
| 9 | `--stage train_vhead_gan` | `checkpoints/vh2_fullgan/last.pt` | final DTW/power check |
| 10 | `--stage export` (CPU) | `/data/outputs/paradee_v1.1/paradee_int8.onnx` | head-check <1e-3, int8 ≈8.5 MB, ≥30× RT 1-thread |
| 11 | local validation | downloaded ONNX + wavs | CER vs teacher (same set/ASR), blind AB listening (09/06 scripts) |

Rollback/resume: every stage re-runnable; training stages resume from
`last.pt`; generation resumes from `manifest.jsonl`; regen skips `audio_cpu` shards.
