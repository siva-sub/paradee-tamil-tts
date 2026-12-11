# Tamil TTS distillation v2 — Paradee × Kokoro-82M-Tamil

> Goal: a Tamil-only, 1–2 voice, 24 kHz TTS in **~8.5 MB int8 ONNX**, running
> **~62× real time on one CPU thread**, that keeps Paradee's clean sound and
> (optionally) Maya 2's conversational voice.

**This plan supersedes the teacher assumption in [PLAN.md](PLAN.md).** Read that
document for the renderer research, listening-test protocol and Tamil quality
checklist; this one replaces its "Kokoro has no Tamil" premise.

---

## 0. What changed

My earlier plan said: *Paradee distills Kokoro-82M, and Kokoro has no Tamil — so
you cannot run `gen_teacher.py` unchanged, and you must replace the teacher's
intermediate dump with Maya 2 audio + forced alignment + a learned Tamil G2P.*

That was true of the upstream model. But
[ragunath-ravi/Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil)
(released 8 Dec 2026, **Apache-2.0**) is a **full two-stage StyleTTS2
fine-tune of Kokoro-82M on 49.67 h of Tamil Rasa speech**, shipping:

| Item | Value | Why it matters for Paradee |
|---|---|---|
| Weights | `kokoro_tamil_kmodel.pth`, 327 MB, modules `bert`, `bert_encoder`, `predictor`, `text_encoder`, `decoder` | **Exactly the modules `gen_teacher.py` calls** |
| `config.json` | `n_token: 178`, `hidden_dim: 512`, `style_dim: 128`, `plbert 768/12/2048`, iSTFTNet `upsample_rates [10,6]`, `gen_istft_n_fft 20`, `hop 5` | **Architecturally identical to Kokoro-82M v1.0** → Paradee's `student.py` / `student_decoder.py` / `vhead.py` need **no shape changes** |
| `vocab` | Same 178 IPA tokens as Kokoro | `m.vocab[c]` in `gen_teacher.py` works unchanged; **no student vocab extension needed to train** |
| Voices | `ta_female.pt`, `ta_male.pt`, shape `(510, 1, 256)` | **Exact Kokoro voicepack format** → `ref[T-3]` in Paradee works unchanged |
| G2P | `espeak-ng -v ta` + `ɭ → l`, `ʉ → u` (applied in training preprocessing too) | Full vocab coverage, but **lossy**: ள merges into ல |
| Training | [kikiri-tts](https://github.com/semidark/kikiri-tts) two-stage: Stage 1 acoustic + monotonic alignment (10 ep, val 0.2093), Stage 2 PL-BERT/bert_encoder/ProsodyPredictor/duration/F0/energy + WavLM SLM adversarial (10 ep, val 0.3059, dur 0.464, F0 1.987). One RTX PRO 6000 Blackwell, batch 16 | Confirms **durations, F0 and energy heads are genuinely Tamil-trained**, not English leftovers |
| Data | [ai4bharat/Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) Tamil: 30,879 utt / 49.67 h, 1.5–30 s, 98/2 split | Real studio Tamil, CC-BY-4.0 |
| Output | 24 kHz mono | Matches Paradee exactly |

**Consequences — this deletes the two hardest parts of v1:**

1. No forced aligner. Paradee's `gen_teacher.py` saves the teacher's *own*
   `dur`, `pred_dur`, `F0`, `N`, `t_en`, `d`, `audio` — all available now.
2. No learned G2P or pseudo-label extraction needed for the training corpus.
   The student text side regresses real teacher tensors, exactly as Paradee does.
3. No student architecture surgery. Same `n_token=178`, same style dim, same
   decoder interface. Paradee's `student.py`, `student_decoder.py`,
   `discriminators.py`, `vhead.py`, `quantize_student.py` are usable as-is.
4. `scripts/03_build_features.py` and `scripts/05_audit_g2p.py` become
   **optional diagnostic tools**, not required stages.

What remains from v1: the renderer choice (Paradee v1.1 harmonic head is likely
*cleaner* than the teacher's iSTFTNet — see [PLAN.md §2b](PLAN.md)), the Tamil
front-end quality fixes, the blind listening test, and the Maya 2 voice option.

⚠️ **Two honest caveats.** (a) The card publishes **no CER, no MOS, no listening
test** — only training losses. A student cannot exceed its teacher, so the
teacher must be benchmarked *first*. (b) The `ɭ→l` and `ʉ→u` aliases were used
in **training**, so the teacher itself learned merged ள/ல and cannot be fixed
by merely editing the student's vocab.

---

## 1. Teacher compatibility audit (exact code changes)

Paradee's [`gen_teacher.py`](https://github.com/sahilmahendrakar/paradee/blob/main/training/scripts/gen_teacher.py)
touches four things; all four are available:

| Paradee line | Tamil replacement |
|---|---|
| `KPipeline(lang_code="a", device="mps", repo_id="hexgrad/Kokoro-82M")` | `KModel(repo_id="ragunath-ravi/Kokoro-82M-Tamil", config=config.json, model=kokoro_tamil_kmodel.pth)` |
| `pipe.load_voice("af_heart")` | `torch.load("voices/ta_female.pt", weights_only=True)` — a `(510,1,256)` tensor |
| `pipe.g2p(text)` | `EspeakBackend("ta", preserve_punctuation=True, with_stress=True)` → replace `ɭ→l`, `ʉ→u`, collapse whitespace |
| `m.vocab[c] for c in ps if c in m.vocab` | unchanged, same 178-token vocab |

Also patch [`common.py`](https://github.com/sahilmahendrakar/paradee/blob/main/training/scripts/common.py):

- `load_teacher()` → Tamil repo / `KModel` / Tamil voicepack.
- `SENTS` (5 English sentences used for evaluation) → 5 Tamil sentences with
  retroflex/geminate/vowel-length coverage.
- **Keep `cpu_source_stft()`** — the Tamil checkpoint uses the same iSTFTNet, and
  Paradee's README notes Kokoro's STFT differs between CPU and GPU (~0.4 DTW
  log-mel). The decoder is trained against the CPU render, so keep the
  `regen_audio.py` CPU re-render step with a fixed seed per sentence.

`train_text.py`'s `TD_REF = _pipe.load_voice("af_heart")` → Tamil voicepack.
`export_paradee_v1_1.py` → one voice to start; add `ta_male` later with replay
(Paradee 1.2/1.3 style). No loss, schedule or width changes.

A ready-made adapted script is in
[`scripts/09_gen_teacher_kokoro_tamil.py`](scripts/09_gen_teacher_kokoro_tamil.py).

---

## 2. Stage 0 — benchmark the teacher before distilling anything

A student learns every teacher mistake. Spend 1–2 days here.

| Check | Tool | Pass criterion |
|---|---|---|
| CER on 300–500 held-out Tamil sentences | `scripts/04_eval.py` with IndicConformer-600M | within ~1–2 pts of Maya 2 / Indic Tiny TTS Tamil on the **same** set |
| Naturalness | `scripts/06_listening_test.py`, blind AB vs Maya 2, [Indic Tiny TTS Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil), [Vachik](https://huggingface.co/viswamaicoe/vachik-bhava-indic-82M), [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny) | no significant loss vs Mithi/Indic Tiny TTS |
| Buzz / phase | `scripts/07_renderer_probe.py` | `hnr_2_4k_db` ≥ 3 dB (Kokoro 3.1, Paradee 1.0 1.3, 1.1 3.9) |
| Tamil phonemes | minimal-pair listening set: ள/ல/ழ, ண/ன, ர/ற, geminates ற்ற/ண்ண/ல்ல, vowel length, Grantha ஜ/ஸ/ஷ/ஹ, `ஃ` | no systematic merger |
| Front end | numbers/₹/dates, English code-mix, sandhi, long compounds | no truncation at 400 phonemes |

If the teacher fails, **fix the teacher first** (§3) rather than distilling a
broken model.

---

## 3. Front end — the one real quality decision

The teacher's G2P has three known defects: `ɭ→l` (ள/ல merger), `ʉ→u`, and
eSpeak's stiff handling of loanwords, code-mix and sandhi. eSpeak NG is also
**GPL-3.0**, which Paradee deliberately avoids shipping at inference.

**Option A — fast, Apache-clean, same pronunciation.** Train a Paradee-style
0.76M ONNX G2P that mimics `espeak-ng -v ta` (400k Tamil Wikipedia words +
exception lexicon for the 3,000 most common words, names, Grantha loans +
number-piece tables), keeping the `ɭ→l`/`ʉ→u` aliases so it matches the
teacher exactly. Ship that instead of eSpeak. Zero pronunciation change, zero
GPL. `scripts/05_audit_g2p.py` documents the mapping.

**Option B — actually fix Tamil (recommended for "very good").** Because the
aliases were baked into the teacher's training, you must **re-fine-tune the
teacher**:

1. Extend `config.json` `n_token: 178 → 180` and add `ɭ`, `ʉ` rows to the
   `bert` and `text_encoder` embedding tables (random/romanisation-based init).
2. Regenerate IPA for the 30,879 Rasa utterances with the corrected G2P.
3. Continue Stage 2 of [kikiri-tts](https://github.com/semidark/kikiri-tts)
   for a few epochs on one GPU with the corrected phonemes (WavLM SLM
   adversarial, same hyperparameters as the original fine-tune).
4. Verify the minimal-pair set by ear. Then the student simply gets a 180-token
   embedding — a ~0-parameter change.

Also add: an exception lexicon for English code-mix (route Latin runs through
misaki's English G2P), Tamil numeral/₹/date normalisation (reuse
`latin-read-v1.4` or Maya's normaliser), and sentence chunking at ≤ 400
phonemes (Tamil agglutination).

---

## 4. Track A — the exact Paradee port (do this first)

This is now a **near-zero-engineering, fully reproducible** path: 7.88M params,
8.5 MB int8, 62× RT on one CPU thread.

### 4.1 Corpus

Reuse `scripts/01_build_prompts.py`: 15–30k stratified Tamil sentences
(plain 45%, long agglutinative 10%, retroflex/geminate 10%, Grantha 5%,
numbers/₹/dates 10%, code-mix 10%, names 5%, short turns 5%), hold out 500
forever. Paradee used 12,000 sentences / 23.9 h; Tamil morphology justifies
25–50 h. Kokoro-Tamil is fast (Kokoro-82M runs 7.6× RT on one CPU thread), so
generating 25 h of teacher audio is a few GPU-hours.

```bash
python scripts/01_build_prompts.py --input ta_wiki.txt --out-dir data/prompts \
    --n 25000 --holdout 500
python scripts/09_gen_teacher_kokoro_tamil.py --prompts data/prompts/train.jsonl \
    --out-dir data/teacher --voice ta_female --shard-size 500 --device cuda
# then Paradee's CPU re-render with a fixed seed per sentence
uv run python scripts/regen_audio.py
```

Each shard row keeps Paradee's exact keys: `ids`, `dur`, `pred_dur`, `d`,
`t_en`, `F0`, `N`, `audio`, `text`, `ps`. ~7 GB intermediates per 24 h.

### 4.2 Training — unchanged Paradee schedule

From [Paradee's training README](https://github.com/sahilmahendrakar/paradee/blob/main/training/README.md):

```bash
cd paradee/training && uv sync

# 1. text side (4.23M): regress teacher durations / F0 / energy / features
uv run python scripts/train_text.py s+mlp --steps 8000 --bs 32 --through-decoder

# 2. decoder: spectrogram losses -> two GAN stages
uv run python scripts/train_decoder.py A                        # 50k steps, bs 16
uv run python scripts/train_decoder.py A --gan --mel-weight 10 \
   --init-from checkpoints/dec_A/last.pt --steps 5000 --bs 8 --tag _gan10
uv run python scripts/train_decoder.py A --gan --mel-weight 3 \
   --init-from checkpoints/dec_A_gan10/last.pt --steps 5000 --bs 8 --shards 8 --tag _gan3

# 3. v1.1 head: 80 fps harmonic sines + shaped noise, two statistic losses
X=(--head v2 --fine-stft --harm-weight 2 --mod-weight 5 --shards 999 --utmos)
uv run python scripts/train_vhead.py $X --steps 40000 --eval-every 10000 --tag 2_full
uv run python scripts/train_vhead.py $X --gan --mel-weight 3 --bs 8 \
   --init-from checkpoints/vh2_full/last.pt --steps 15000 --tag 2_fullgan

# 4. assembly + int8 export (one voice to start)
uv run python scripts/export_paradee_v1_1.py checkpoints/vh2_fullgan/last.pt
```

**Use the v1.1 head, not v1.0.** Paradee 1.0 measured 1.3 dB harmonic-to-noise
energy (buzzy, needed a phase filter); 1.1 measured 3.9 dB and needed none.
The teacher's iSTFTNet is the *weakest* renderer on objective metrics in
[PLAN.md §2b](PLAN.md) and phase is its known weak point — so the Paradee head
should sound cleaner than the teacher, which fits your own judgement that
Paradee English sounds nice.

### 4.3 Result

A Tamil student with the Rasa studio voices, ~8.5 MB, ~62× RT, word timestamps
from `/Clip_output_0`. Fully Apache-2.0 line (Kokoro-Tamil Apache-2.0, Paradee
Apache-2.0, Rasa CC-BY-4.0 attribution, learned G2P avoids eSpeak GPL).

---

## 5. Track B — if you want Maya 2's voice

You said Maya 2 sounds best. Kokoro-Tamil is now the **structural** teacher
(explicit intermediates) but its *voice* is Rasa studio reading. Two sub-routes:

**B1 (recommended, low risk): transfer from Track A.**
1. Complete Track A → a well-initialised Tamil student (text side already knows
   Tamil durations/F0/energy/features).
2. Generate the same 25–40 h prompt corpus with Maya 2 `Kayal`
   (`scripts/02_gen_teacher.py`, `max_seats=1`, fixed per-sentence seed).
3. Fine-tune the **decoder / v1.1 head** on Maya 2 audio with Paradee's
   spectrogram + GAN + `--harm-weight`/`--mod-weight` losses; keep the text
   side's Tamil prosody as a prior (optionally add `train_text.py
   --through-decoder` with a mel loss on Maya 2 audio to nudge prosody).
4. This keeps Maya 2's timbre/naturalness while reusing all the Tamil front-end
   work. Risk: prosody mismatch between Kokoro-Tamil durations and Maya 2 audio
   — mitigate with the `--through-decoder` loss and a low LR.

**B2 (from scratch): Maya 2 audio + forced alignment** — the original
[PLAN.md](PLAN.md) Route D. Now easier: use Kokoro-Tamil's `t_en`, durations
and F0 as auxiliaries/priors, and its text encoder as a warm start, instead of
building everything from waveform pseudo-labels. Alignment via MMS CTC/MFA is
still needed.

**A/B both tracks** with `06_listening_test.py` (blind AB vs Maya 2, Indic Tiny
TTS Tamil, Vachik, Mithi, Kuyil) and `07_renderer_probe.py`. Pick by ear, not
by UTMOS.

---

## 6. Evaluation

| Priority | Metric | Tool | Target |
|---|---|---|---|
| 1 | Blind AB preference, ≥ 20 Tamil listeners | `06_listening_test.py` | no loss vs Mithi / Indic Tiny TTS; clear win vs Kuyil |
| 1 | Buzz / harmonicity | `07_renderer_probe.py` | ≥ 3 dB 2–4 kHz, no phase filter |
| 2 | CER, paired bootstrap, per-bucket | `04_eval.py` | ≤ teacher + 1.5 pts on the **same** held-out set |
| 2 | Teacher-relative CER | re-run Kokoro-Tamil and Maya 2 on the same set | report Δ + 95% CI |
| 3 | Speed / size | 1 CPU thread, int8 ONNX | ≥ 30× RT, ≤ 10 MB |
| 3 | Speaker similarity | ECAPA | ≥ 0.75 |

UTMOS/NISQA are English-trained — Paradee itself warns non-English scores only
mean something relative to the teacher. Paradee 1.0 vs 1.1 had identical UTMOS
but very different sound.

---

## 7. Budget

| Stage | Compute | Wall time |
|---|---|---|
| Stage 0 teacher audit | 1 GPU + listening | 1–2 days |
| Optional teacher G2P re-fine-tune (Option B) | 1× RTX PRO 6000-class, few epochs | 1–2 days |
| 25–50 h teacher audio | Kokoro-Tamil, GPU | ~3–6 h |
| Track A training | M4 Pro 24 GB or 1 GPU | 3–7 days |
| Track B decoder fine-tune | 1 GPU | 2–4 days |
| Export + eval + listening | CPU | 2 days |

Disk: ~7 GB intermediates per 24 h + WAVs; budget 30 GB.

---

## 8. Pitfalls and licensing

- **Checkpoint load incompatibility (critical)** — pip `kokoro` silently
  mis-loads this checkpoint (see §8b). Use the remap loader in
  `scripts/09_gen_teacher_kokoro_tamil.py`; verify F0 mean ≈200 Hz and
  waveform RMS variation on the first shard before training.
- **No published teacher eval** — benchmark it (§2) before trusting it.
- **`ɭ→l` / `ʉ→u` were used in training** — editing only the student vocab does
  nothing; re-fine-tune the teacher (§3 Option B) if you want ள/ல distinct.
- **eSpeak NG is GPL-3.0** — ship a learned G2P (Paradee's 0.76M ONNX
  approach), not eSpeak, for a clean product.
- **CPU/GPU render mismatch** — keep `common.py`'s `cpu_source_stft()` and
  `regen_audio.py` CPU re-render with fixed seeds.
- **v1.0 head is buzzy** — use `--head v2` with `--harm-weight 2 --mod-weight 5`.
- **One voice first** — both voicepacks are averages of 200 Rasa utterances from
  real speakers; Paradee 1.3 showed added voices cost quality. Add the second
  with replay. Do not present voice names as real people.
- **Pin torch** — Paradee's int8 ONNX is byte-identical only with a pinned torch;
  verify ONNX vs PyTorch numerically for every voice before quantising.
- **Licences:** Kokoro-82M-Tamil Apache-2.0, Kokoro-82M / Paradee Apache-2.0,
  Rasa CC-BY-4.0 (credit required), kikiri-tts Apache-2.0, Maya 2 Apache-2.0
  (Mimi CC-BY-4.0 attribution), eSpeak GPL-3.0 (training tool only).

---

## 8b. Running it on Modal (scaffolded 2026-12-11)

[`modal_app.py`](modal_app.py) (app `paradee-tamil-tts`, profile `sivasub987`,
token named *paradee finetune*) runs the whole Track A pipeline on Modal.
All state lives on the `paradee-tamil-data` volume at `/data` (HF cache,
prompts, teacher shards, the Paradee clone, checkpoints, exported ONNX), so
every stage is resumable: Paradee trainers resume from `checkpoints/<run>/last.pt`.

| Stage (`modal run modal_app.py --stage …`) | Compute | What it does |
|---|---|---|
| `smoke` | CPU | torch / espeak-ng / baked-in scripts / volume check |
| `audit` | L4 | 24 teacher sentences → shards + sample WAVs in `/data/audit` |
| `build_prompts` | CPU | `/data/prompts/*.jsonl` from `/data/raw/ta.txt` or the HF Wikipedia fallback |
| `gen_teacher` | L4 | Kokoro-Tamil intermediates → `/data/teacher/shards` (resumable) |
| `regen` | CPU | Paradee CPU re-render, fixed seeds (resumable) |
| `train_text` … `train_vhead_gan` | A10G | the exact Paradee schedule in §4.2, `--device cuda`, no `--utmos` |
| `export` | CPU | int8 ONNX → `/data/outputs/paradee_v1.1` |

The image bakes `scripts/`, `configs/` and `modal_support/` in via
`add_local_dir`, installs espeak-ng + torch/kokoro/phonemizer-fork/onnxruntime,
and `ensure_paradee()` clones Paradee onto the volume once and applies
[`modal_support/patch_paradee.py`](modal_support/patch_paradee.py) — which
rewrites `common.py:load_teacher()` to the Tamil `KModel` + voicepack,
replaces the 5 English eval sentences with Tamil ones, and maps
`af_heart → ta_female` everywhere. That patch is what makes
`regen_audio.py` and `train_text.py --through-decoder` load the *Tamil*
teacher instead of the English one. Full knob list: [configs/modal.yaml](configs/modal.yaml).

```bash
modal run modal_app.py --stage smoke
modal run modal_app.py --stage audit
modal run modal_app.py --stage gen_teacher --limit 500   # slice first
modal run modal_app.py --stage gen_teacher               # full corpus
modal run modal_app.py --stage regen
modal run modal_app.py --stage train_text
modal run modal_app.py --stage train_decoder1
modal run modal_app.py --stage train_decoder_gan10
modal run modal_app.py --stage train_decoder_gan3
modal run modal_app.py --stage train_vhead
modal run modal_app.py --stage train_vhead_gan
modal run modal_app.py --stage export
modal volume get paradee-tamil-data outputs/paradee_v1.1 ./out/paradee_v1.1
```

No token secret belongs in the repo/image — auth comes from the active Modal
profile (`~/.modal.toml`, mode 600). eSpeak runs only inside training
containers; the shipped product still needs the learned G2P from §3.

**⚠️ Checkpoint-loading trap found by the Modal audit (2026-12-11).** The
released `kokoro_tamil_kmodel.pth` was saved via the semidark/kokoro fork,
whose conv modules use the new parametrization API
(`parametrizations.weight.original0/1`). The pip `kokoro` package builds the
same modules with legacy `weight_norm` (`weight_g`/`weight_v`).
`KModel.__init__` catches the load failure and retries with
`strict=False`, so most conv layers silently stay at random init: the output
is constant-level noise (RMS flat at 0.04, zero-crossing ≈0.5, predicted
F0 mean ≈4.9 instead of ~213 Hz). The author quickstart hits this too if you
install plain `pip kokoro`.

Independent corroboration: the author's own
[demo Space `app.py`](https://huggingface.co/spaces/ragunath-ravi/Kokoro-82M-Tamil-Demo/blob/main/app.py)
contains `_load_converted_kmodel()` doing exactly this
`original0→weight_g` / `original1→weight_v` conversion (and raising on any
non-norm mismatch) — while the README quickstart snippet omits it and would
produce noise with pip `kokoro`.

Fix (implemented in `scripts/09_gen_teacher_kokoro_tamil.py:load_model` and
in the `common.py` template inside `modal_support/patch_paradee.py`): after
constructing the `KModel`, reload every submodule with remapped keys —
strip the `module.` prefix and try both naming schemes
(`original0→weight_g`, `original1→weight_v`), strict first.
`bert`/`bert_encoder`/`text_encoder` then load strictly;
`predictor`/`decoder` load `strict=False` only because the checkpoint has no
InstanceNorm affine params (they default to 1/0, which the fork's own comment
says is equivalent at inference). After the fix, all inference variants
(official forward, fused, manual Paradee forward, ±STFT patch) agree:
F0 mean 213 Hz, RMS variation CV 0.59, and the renderer probe on real samples
gives periodicity 0.74, V/UV 0.88, HF-band energy 0.006, spectral flatness
0.005 — but harmonic-to-noise energy 2–4 kHz of only **2.11 dB** (Kokoro 3.1,
Paradee 1.0 buzzy 1.3, Paradee 1.1 clean 3.9). That is the measurable case for
the v1.1 head sounding cleaner than its teacher.

Volume hygiene: `/data/audit/teacher` and `/data/audit/teacher_v2` hold
pre-fix (noise) shards — ignore/delete them. `/data/audit/teacher_v3` is the
fixed 24-row audit. Always sanity-check the first
shard's waveform RMS variation before a long training run.

**Execution log (2026-12-11):**

- Corpus: 12,000 prompts (11,500 train + 500 held-out) from Tamil Wikipedia
  sentences (scripts/10_extract_wiki_sentences.py → terminated sentences only),
  generated on L4 in ~26 min → **20.71 h, 11,468 rows, 23 shards** (32 skipped
  >400 phonemes). Shard gate: F0 voiced median 270 Hz, RMS-variation CV 0.47.
- Regen: CPU script ran at 4.5× RT (shard_0000 completed); switched to
  **parallel GPU regen** (`scripts/11_regen_gpu.py`, 4×L4, ~75× RT, ~4 min) —
  same per-sentence seeds + CPU-canonical STFT, so renders are equivalent.
  Shards then normalized back to CPU tensors (GPU regen initially saved
  CUDA tensors, which crashes decoder collate — fixed in the script too).
- **Text side DONE** (A10G, 8,000 steps, 0.20 s/step): checkpoint
  `checkpoints/text_s+mlp/last.pt` on volume. Final eval: duration MAE
  0.139 frames, F0 RMSE 60 Hz (free-running), DTW log-mel 0.77, duration
  delta 87 ms. Held-out student-vs-teacher probe: periodicity 0.77 vs 0.74,
  HNR 2.20 vs 1.84 dB — see `samples/text_side_eval/`.
- **Decoder stage 1 DONE** (A10G, 0.17 s/step): final DTW 0.428.
  GAN stages done: `dec_A_gan10` (DTW 0.474), `dec_A_gan3` (DTW 0.498 —
  GAN trades mel distance for realism, as in Paradee).
- **V1.1 head DONE**: `vh2_full` (40k steps, 0.05 s/step, DTW 0.510) →
  `vh2_fullgan` (15k GAN, 0.26 s/step, DTW 0.500). Checkpoints (with
  optimizer state) total ~585 MB on the volume.
- **Export DONE** (2026-12-11): head-check max |export−torch| = 1.9e-07;
  fp32 `paradee.onnx` 34.8 MB; **int8 `paradee_int8.onnx` 8.49 MB**;
  ORT speed **31.7× RT on 1 thread** (Modal CPU; 27.4× measured locally).
  Downloaded to `out/paradee_tamil_v1/` in this workspace
  (sha256 int8 `9b2af323…ab07a75`).
- **Validation**: exported student vs teacher on held-out clips (probe):
  periodicity 0.77 vs 0.74, HNR 2–4 kHz 2.06 vs 1.84 dB, durations within
  0.02 s mean. Standalone local ONNX inference (no torch/espeak) verified.
  CER + blind listening comparison vs teacher/Maya 2 remain as follow-up
  evaluation (scripts/04_eval.py, 06_listening_test.py) — the model is
  exported and runnable, quality sign-off is by ear.

---

## 9. Sources

- [ragunath-ravi/Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil) ·
  [config.json](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil/raw/main/config.json) ·
  [demo Space](https://huggingface.co/spaces/ragunath-ravi/Kokoro-82M-Tamil-Demo)
- [Paradee](https://github.com/sahilmahendrakar/paradee) ·
  [training README](https://github.com/sahilmahendrakar/paradee/blob/main/training/README.md) ·
  [gen_teacher.py](https://github.com/sahilmahendrakar/paradee/blob/main/training/scripts/gen_teacher.py) ·
  [common.py](https://github.com/sahilmahendrakar/paradee/blob/main/training/scripts/common.py) ·
  [train_text.py](https://github.com/sahilmahendrakar/paradee/blob/main/training/scripts/train_text.py)
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) ·
  [semidark/kikiri-tts](https://github.com/semidark/kikiri-tts) ·
  [StyleTTS 2](https://github.com/yl4579/StyleTTS2) ·
  [ai4bharat/Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)
- [Maya 2 Native](https://huggingface.co/maya-research/maya2-native) ·
  [Indic Tiny TTS Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil) ·
  [Vachik Bhava Indic 82M](https://huggingface.co/viswamaicoe/vachik-bhava-indic-82M) ·
  [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny)
- [iSTFTNet](https://arxiv.org/abs/2203.02395) ·
  [Vocos comparison](https://arxiv.org/html/2306.00814) ·
  [VarDial 2026 Tamil G2P](https://aclanthology.org/2026.vardial-1.19/)

---

## 10. Workspace files

| File | Purpose |
|---|---|
| [PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md) | This plan (primary TTS plan now) |
| [configs/tamil_kokoro.yaml](configs/tamil_kokoro.yaml) | Teacher, voices, G2P, schedule, eval knobs |
| [scripts/09_gen_teacher_kokoro_tamil.py](scripts/09_gen_teacher_kokoro_tamil.py) | Adapted `gen_teacher.py` for the Tamil checkpoint |
| [modal_app.py](modal_app.py) · [configs/modal.yaml](configs/modal.yaml) · [modal_support/patch_paradee.py](modal_support/patch_paradee.py) | Modal app: image, volume, 12 resumable stages, Paradee Tamil patcher |
| [scripts/01_build_prompts.py](scripts/01_build_prompts.py) | Stratified Tamil prompt corpus |
| [scripts/04_eval.py](scripts/04_eval.py) · [06_listening_test.py](scripts/06_listening_test.py) · [07_renderer_probe.py](scripts/07_renderer_probe.py) | Evaluation |
| [PLAN.md](PLAN.md) · [STT_PLAN.md](STT_PLAN.md) | Earlier Maya-2-first TTS plan (renderer evidence, Tamil checklist) and the space-efficient ASR plan |
