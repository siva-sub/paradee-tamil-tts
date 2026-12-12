# Distilling voices from Qwen TTS into Kokoro — research findings

> Question: has anyone distilled/cloned a voice from a Qwen TTS model into
> Kokoro? What scripts exist? How did they do it? And the same for our Tamil
> Kokoro teacher pipeline.
>
> **Short answer:** Yes — semidark (Nico Thomaier) did exactly this for German
> (`hokuspokus-qwen3-tts-hybrid` dataset → kikiri-tts Kokoro fine-tunes), and
> the full pipeline is public: LLM-written texts → Qwen3-TTS zero-shot cloning
> → StyleTTS2 two-stage Kokoro fine-tuning → voicepack extraction. **But**
> Qwen3-TTS officially supports only 10 languages and Tamil is not one of
> them; our Modal POC (Qwen3-TTS-0.6B-Base cloning a Tamil reference) produced
> unintelligible rambling (CER 72–110%). For Tamil voices the working source
> is Maya 2 — distilled the *correct* way: fine-tune Kokoro itself on Maya
> audio with the same kikiri pipeline (real alignment learning), not
> pseudo-labels. That corrected plan is in §5.

---

## 1. The precedent: semidark's German Qwen3-TTS → Kokoro pipeline

Author: **Nico Thomaier (semidark)** — the same person whose
[kikiri-tts](https://github.com/semidark/kikiri-tts) pipeline trained our
Tamil teacher. Everything is public (dataset CC0, code Apache-2.0).

### 1.1 Corpus generation (dataset side)

Dataset: [semidark/hokuspokus-qwen3-tts-hybrid](https://huggingface.co/datasets/semidark/hokuspokus-qwen3-tts-hybrid)
(CC0-1.0, 5,148 files) — *"a legally safe alternative for training models like kokoro"*:

1. **Texts first:** ~5,093 German samples (23–62 words each) **synthetically
   written by Gemma 4 26B** (local Ollama), balanced across 12 categories
   (narrative, conversational, instructional, news, professional, opinion,
   technical, literary, medical, educational, emotional, normalization).
   N-gram overlap rejection (30%) against repetitive LLM text.
   Script: `generate_tts_corpus.py` (in the dataset repo, checkpointed/resumable).
2. **Normalisation:** numbers/dates/currency/abbreviations expanded to spoken
   German by an LLM pass (`normalize_corpus.py`) →
   `{original, normalized}` JSONL pairs. (Our Tamil equivalent: eSpeak/number
   verbalisation already in `09_gen_teacher_kokoro_tamil.py`.)
3. **Audio:** **Qwen3-TTS-1.7B zero-shot voice cloning** from a clean
   30-second reference of the LibriVox narrator “Hokuspokus” (HUI Audio
   Corpus), seed voices rotated for diversity. Infrastructure: 2× RTX 3060
   running 4 parallel `psyb0t/qwenspeak` Docker containers (SSH job API);
   driver script `generate_tts_audio.py --batch-size 50` uploads a seed WAV,
   submits a YAML job (`mode: voice-clone`, `ref_audio`, `ref_text`), polls
   completion, downloads WAVs. ~2,080/5,093 generated at card time.
4. **Hybrid:** synthetic Qwen audio *plus* the original human HUI recordings
   in one CC0 corpus — synthetic data covers modern vocabulary (tech, news,
   daily life) absent from the historical human texts.

### 1.2 Kokoro training side (kikiri-tts)

Repo: [semidark/kikiri-tts](https://github.com/semidark/kikiri-tts)
(Apache-2.0; submodules: patched [semidark/StyleTTS2](https://github.com/semidark/StyleTTS2)
and [semidark/kokoro](https://github.com/semidark/kokoro) fork).

Models produced this way include
[kikiri-german-base-51speakers-synthetic](https://huggingface.co/kikiri-tts/kikiri-german-base-51speakers-synthetic)
(StyleTTS2 **Stage-1** base on ~30,800 synthetic samples, 51 speakers, 4 epochs,
val mel 0.286) and single-speaker Stage-2 voicepacks
([victoria](https://huggingface.co/kikiri-tts/kikiri-german-victoria),
[martin](https://huggingface.co/kikiri-tts/kikiri-german-martin)).
A Glow-TTS model (`Phoonnx/glowtts-de_de-hokuspokus-gruut`) was also trained
on the Hokuspokus data.

The training data format (same as our Tamil teacher used):

```
audio/<speaker>/<hash>.wav | IPA phoneme string | speaker_id   (24 kHz mono s16)
```

`scripts/prepare_dataset.py` (transcribe → filter → cluster → format),
`scripts/prepare_training.py` (list split, optional mel/F0 precompute,
`convert-weights`, `patch-styletts2`), then
`train_first.py` / `train_second.py` in the patched StyleTTS2 fork, then
`scripts/extract_voicepack.py`. Details in §4.

**Why this works where our Maya pseudo-label attempt failed:** Stage 1 learns
the text↔audio alignment *monotonically* from (phonemes, audio) pairs
themselves (MAS). There are no hand-built durations, no extracted F0 targets,
no guessed frame boundaries — the model finds the alignment that minimises
reconstruction loss. Our Maya attempt instead *imposed* approximate
alignments (student durations scaled to fit) and crude autocorrelated F0,
and the decoder fine-tune memorised garbage frame correspondence.

## 2. Qwen3-TTS facts (official)

Repo/card: [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
(Apache-2.0). Family: 1.7B/0.6B × {Base (clone), CustomVoice (9 preset speakers),
VoiceDesign (instruction-designed voices)} + 12 Hz tokenizer. Python package
`qwen-tts` (`pip install qwen-tts`), vLLM-Omni support.

- **Languages (all variants): Chinese, English, Japanese, Korean, German,
  French, Russian, Portuguese, Spanish, Italian. No Tamil, no Indic language
  is listed.** CustomVoice speakers are zh/en/ja/ko natives (each can speak
  any *supported* language).
- **Voice clone API:** `create_voice_clone_prompt(ref_audio, ref_text,
  x_vector_only_mode=False)` once, then
  `generate_voice_clone(text, language, voice_clone_prompt=…)` in batches.
- **VoiceDesign → clone workflow** (officially documented): design a voice
  with the VoiceDesign model from a text instruction, render a short reference
  clip, clone it with the Base model for bulk generation. This is the
  "invent a new voice" path — in a supported language.
- Cross-lingual cloning benchmarks (card): only among zh/en/ja/ko.

### Our Tamil POC (Modal, 0.6B-Base, cloned from a Tamil reference)

Reference: our Kokoro female teacher render (transcript known). Three Tamil
sentences, `language="Auto"`, scored with IndicConformer-600M CTC:

| Sentence (expected dur.) | Generated | CER |
|---|---:|---:|
| Greeting (3.9 s) | 16.1 s | **1.095** |
| Retroflex list (6.7 s) | 16.2 s | **0.873** |
| Weather numbers (6.2 s) | 63.9 s | **0.717** |

Hypotheses were Tamil-script gibberish with heavy repetition/rambling — the
model has no Tamil phonology and free-runs to the token cap. **Conclusion:
Qwen3-TTS cannot be the Tamil voice source today.** (German works precisely
because German is supported.) A Language="Tamil" literal would at best be
treated as Auto/unsupported; not worth GPU time given Auto already fails.

## 3. Maya 2 clarification (you're half right)

Maya 2 Native is built on **Qwen3-1.7B-Base as its language-model backbone**
(predicting Kyutai Mimi codec tokens autoregressively) — so it *is* "based on
Qwen" in the LLM sense. **Qwen3-TTS is a different model family** (Alibaba
speech models with their own 12 Hz tokenizer, trained separately). Maya 2's
Hindi/Tamil capability comes from its own Indic training data (Maya Research),
not from Qwen3-TTS. For Tamil voice distillation, Maya 2 = usable teacher,
Qwen3-TTS = not (unsupported language). The transferable part from semidark's
work is the *Kokoro-side training pipeline*, not the Qwen generator.

## 4. How Kokoro-82M-Tamil was trained from raw data (kikiri anatomy)

Teacher: [ragunath-ravi/Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil)
— full two-stage StyleTTS2 fine-tune of hexgrad/Kokoro-82M via kikiri-tts,
on **AI4Bharat Rasa Tamil: 30,879 utterances / 49.67 h** (female + male),
one RTX PRO 6000 Blackwell, batch 16.

**Data prep (raw → training lists):**

1. Resample to 24 kHz PCM-16 mono; strip `[noise]` tags.
2. Filter: duration 1.5–30 s, IPA token length 5–510; 98/2 train/val split.
3. G2P: `espeak-ng -v ta` → IPA, then fold the two OOV symbols into Kokoro's
   178-token vocab: `ɭ→l`, `ʉ→u` (this is the baked-in ள/ல merger).
4. File lists in StyleTTS2 format `wav|ipa|speaker`
   (`prepare_dataset.py format` writes `metadata.csv` (wav|text|speaker) +
   `phonemes.csv` (wav|ipa); `prepare_training.py prepare` merges, validates —
   missing wav/IPA, IPA < 5 chars dropped — and writes 95/5
   `train_list.txt`/`val_list.txt` + OOD texts; `precompute` optionally caches
   mels (n_fft 2048, win 1200, hop 300, 80 mels, fmax 8000) and librosa pyin F0).
5. **Weight conversion** (`prepare_training.py convert-weights` + guide §3/§4):
   Kokoro `.pth` → `{"net": {bert, bert_encoder, predictor, text_encoder,
   decoder}}` with `module.` prefixes stripped; `load_only_params: true`
   (strict=False loading — missing diffusion/SLM parts ignored).
6. **Symbol patch (critical):** generate `kokoro_symbols.py` from Kokoro's
   `config.json` vocab (178 entries, gaps = private-use placeholders), drop
   into the StyleTTS2 fork and import it from `text_utils.py`/`meldataset.py`.
   Without this, token embeddings are silently scrambled (training "works",
   losses plateau high). Verify: `dicts['ç']==78`, `dicts['ʦ']==20`,
   `dicts['ː']==158`, `len(symbols)==178`.

**Stage 1 — acoustic + monotonic alignment (10 epochs, val mel 0.2093):**
trains decoder, text encoder, style encoder and the monotonic aligner with
mel + GAN + MAS losses. Healthy losses (guide): mel 0.8→0.25, gen 2.5–3.5,
mono <0.05. Config gotchas: keys are read from the **top level** of the YAML
(a nested `training:` block is dead config — kikiri issue #14); batch/LR
top-level defaults (batch 12, lr 1e-4, plbert lr 1e-5 in the German config).

**Stage 2 — prosody (10 epochs, val 0.3059, duration 0.464, F0 1.987):**
PL-BERT + bert_encoder + ProsodyPredictor (duration/F0/energy) +
predictor_encoder + decoder, with **WavLM SLM adversarial loss**
(`joint_epoch: 3`, `slmadv iter: 10`, `diff_epoch: 999`, `lambda_diff: 0` —
no diffusion for Kokoro). Starts from the Stage-1 checkpoint
(`second_stage_load_pretrained: false`). Sanity criterion: Stage-2 mel loss
starts ≈0.43 with pretrained weights loaded (not ≈7.5 = random init).

**Voicepack extraction** (`extract_voicepack.py`): run mel (n_fft 2048,
win 1200, hop 300, log-norm −4/4) of 200 representative utterances through
both style encoders — **style_encoder from the Stage-1 checkpoint**
(Stage 2 degrades it), **predictor_encoder from Stage 2** (with an
exploded-norm check; untrained predictor falls back to the style encoder) —
average → 128 acoustic + 128 prosodic = 256-vector → expand to the Kokoro
voicepack tensor `(510, 1, 256)` (`ta_female.pt` / `ta_male.pt`).
Then convert back to Kokoro `KModel` format for inference
(`kokoro_tamil_kmodel.pth`, the file whose `parametrizations.weight.*` keys
caused our loading bug with pip kokoro).

Utility models ship inside the semidark StyleTTS2 fork
(`Utils/JDC/bst.t7` pitch extractor, `Utils/ASR/{config.yml,epoch_00080.pth}`
alignment ASR, `Utils/PLBERT/step_1000000.t7`); the monotonic-alignment
Cython extension must be built (`resemble-ai/monotonic_align`,
`setup.py build_ext --inplace`).

## 5. Corrected Tamil plan: Maya 2 → Kokoro (proper fine-tune) → Paradee

Reuse what exists: Maya corpora already generated on the Modal volume
(`maya_kayal` 4,000 clips / 7.62 h, `maya_siddhant` 4,000 / 7.81 h, with
manifests). No new generation needed.

1. **Clone kikiri-tts** (`--recurse-submodules`) to the volume; build
   `monotonic_align`; install its env (torch matching CUDA, accelerate,
   librosa, munch, phonemizer, tensorboard).
2. **Dataset lists per voice:** symlink/copy Maya wavs to
   `dataset/audio/maya_kayal|maya_siddhant/`, IPA via espeak-ta
   (same conventions as `09_gen_teacher_kokoro_tamil.py`: strip `(en)/(ta)`
   markers, `ɭ→l`, `ʉ→u`), write `metadata.csv`/`phonemes.csv`, run
   `prepare_training.py prepare` (95/5 split).
3. **Convert base:** Kokoro-82M-Tamil `.pth` → StyleTTS2 `kokoro_base.pth`
   (strip `module.`, keep the fork's parametrization key naming), patch
   symbols (178 assert), `load_only_params: true`.
4. **Stage 1 (short):** 3 epochs from the Tamil base (it already knows Tamil;
   this adapts acoustics to the new speaker). Gate: mel ↓ toward ~0.25, mono <0.05.
5. **Stage 2:** 10 epochs, `joint_epoch: 3`, WavLM SLM adversarial.
   Gate: mel starts ≈0.4–0.9 (pretrained actually loaded), dur/F0 losses ↓.
6. **Voicepack:** `extract_voicepack.py` (style enc from Stage 1, predictor
   enc from Stage 2, 200 utts) → `maya_kayal.pt` / `maya_siddhant.pt`;
   reverse-convert the Stage-2 checkpoint to Kokoro `KModel` format
   (5 components, `module.`-prefixed) → verify with our fixed loader:
   pitch probe + sanity CER vs the Maya originals (same sentences).
7. **Teacher dump:** run the adapted `gen_teacher` for each new Kokoro-Maya
   teacher on the same 11,500 prompts → real intermediates (no pseudo-labels),
   GPU regen per voice (parallel workers, as before).
8. **Paradee expansion 2→4:** expand style tables again (Kayal ← female row,
   Siddhant ← male row), train text (8k) + v-head (30k) + GAN (10k) on
   Kokoro F/M replay + Maya-teacher rows, export via
   `export_paradee_v1_2.py --voices ta_female,ta_male,maya_kayal,maya_siddhant`,
   validate all 4 voices (probe + bench), publish replacing the withdrawn MV4.

Risks: StyleTTS2 fork environment friction (accelerate launch config,
monotonic_align build, utility downloads are in-repo), conversion key-format
mismatches (guard with the Stage-2 mel≈0.43 criterion + finite-loss smoke
test), and Maya corpus artefacts (peak clipping we normalise at generation;
ASR-filter rejects if CER-gated — the generated manifests already passed
reason checks with 0 rejects).

## 6. Script inventory (all public)

| What | Where |
|---|---|
| Qwen corpus text generation | `semidark/hokuspokus-qwen3-tts-hybrid`: `generate_tts_corpus.py`, `normalize_corpus.py` |
| Qwen3-TTS batch synthesis (docker `psyb0t/qwenspeak`, SSH job API, seed rotation) | same dataset repo: `generate_tts_audio.py`, `setup_qwenspeak.sh`, `docker-compose.yaml` |
| Qwen3-TTS clone/design APIs | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) `examples/test_model_12hz_base.py`, pip package `qwen-tts` |
| Kokoro dataset prep (transcribe/filter/cluster/format) | [semidark/kikiri-tts](https://github.com/semidark/kikiri-tts) `scripts/prepare_dataset.py` |
| Train lists, mel/F0 precompute, weight conversion, symbol patch | kikiri-tts `scripts/prepare_training.py` |
| Stage 1/2 training | kikiri-tts patched `StyleTTS2/` fork: `train_first.py`, `train_second.py`, `configs/config_german_ft.yml` |
| Voicepack extraction | kikiri-tts `scripts/extract_voicepack.py` |
| Hybrid dataset itself (CC0) | [semidark/hokuspokus-qwen3-tts-hybrid](https://huggingface.co/datasets/semidark/hokuspokus-qwen3-tts-hybrid) |
| Synthetic-trained Kokoro | [kikiri-german-base-51speakers-synthetic](https://huggingface.co/kikiri-tts/kikiri-german-base-51speakers-synthetic) |
| Our Tamil pipeline (this workspace) | `scripts/09_gen_teacher_kokoro_tamil.py`, `modal_app.py`, `PARADEE_ANALYSIS.md` |

No published Qwen→Kokoro *distillation script* exists as such — semidark's
route is data-generation + Kokoro fine-tuning (sequence-level), which is also
the correct route for Maya→Tamil-Kokoro above.

## 7. Addendum (2026-12-12): fixing the ள/ல merger in the same pass

The Kokoro vocab has **unused gap ids** — no architecture resize is needed to
give ள/ʉ their own tokens. We assign `ɭ = 26`, `ʉ = 27` (both unused in the
178-id vocab; embedding rows already exist in every checkpoint, trained or
not). Recipe, applied in `modal_app.py:_kikiri_prep`:

1. IPA without the `ɭ→l` / `ʉ→u` aliases (eSpeak markers `(en)/(ta)` still
   stripped, `%` verbalised) — the *audio* (Maya/Rasa) already distinguishes
   ள from ல; only the labels were merged.
2. Add `ɭ:26, ʉ:27` to `training/config.json`, regenerate
   `kokoro_symbols.py` (`prepare_training.py patch-styletts2`) and copy it
   into the StyleTTS2 fork (overwriting the shipped copy).
3. Fine-tune from the existing Tamil base — rows 26/27 start untrained and
   learn from the corrected labels during Stage 1/2.

Execution order (each step gates the next):

1. **Maya teachers first:** kikiri-finetune Kokoro-82M-Tamil on the existing
   Maya corpora (Kayal 3,988 entries, Siddhant 3,988) with corrected IPA —
   Stage 1 (3 ep) + Stage 2 (5 ep at batch 4; batch 8/16 OOM the 24 GB GPU
   in the discriminator), then voicepack extraction + reverse conversion
   to Kokoro format.
   *(Running 2026-12-12: Kayal + Siddhant in parallel; Stage-1 mel ≈0.27,
   mono <0.05 — healthy. Stage 2 restarted from saved first_stage.pth after
   the batch-4 pace check; initial Stage-2 total loss ≈0.25–0.35.)*
2. **Rasa teacher correction:** continue-fine-tune Kokoro-82M-Tamil on Rasa
   Tamil (49.67 h) with corrected IPA (short Stage 1 + Stage 2) so rows
   26/27 become acoustically real for the Kokoro voices too.
3. **Regenerate** female+male corpora with the corrected teacher
   (`09_gen_teacher_kokoro_tamil.py --corrected-g2p --config <updated>`)
   + GPU regen.
4. **Retrain Paradee** single → MV2 → MV4-expansion on corrected corpora
   (the MV4 Maya rows now come from the real Maya-Kokoro teachers, step 1,
   so their intermediates are genuine — no pseudo-labels anywhere).
5. Export, validate all 4 voices (probe + bench CER), publish replacing
   the withdrawn MV4 and superseding the merged-token MV2/single releases
   (which stay up, clearly superseded, for reproducibility).

**Results so far (2026-12-12):** Maya teachers extracted from Stage-2
epoch-3 checkpoints (joint SLM epochs OOM at the epoch-3→4 transition on
24 GB at batch 4; pre-joint checkpoints used). A reverse-conversion bug
(double `module.` prefix — Stage-2 saves keys already prefixed) initially
made durations saturate (≈40 s renders); after normalising the prefix both
teachers render sanely (4.1 s / 4.08 s audit sentence). Minimal-pair gate:
Kayal student 9/12, Siddhant student 10/12 — **identical failures to the
original Maya recordings judged the same way** (Kayal 9/12, Siddhant 10/12;
both fail பல்லி→பள்ளி and மணம்→மனம்). Students match their teachers;
those two pairs are ASR-context hard cases, not student mergers. All other
pairs (incl. வலம்/வளம், கலை/களை, பழம்/பலம், கழகம்/கலகம்) pass both
directions. Rasa180 gate runs after its correction fine-tune.

**Minimal-pair gate (added 2026-12-12):** distinct IPA labels are necessary
but not sufficient — the *audio* must not merge ல→ள or ண→ந either
(பல்லி→பள்ளி, மணம்→மனம் type collapses), and ழ must stay distinct.
eSpeak-Tamil raw IPA passes every pair tested (பல்லி `pʌlli` vs பள்ளி
`pʌɭɭi`; மணம் `mʌɳʌm` vs மனம் `mʌnʌm`; கலை/களை, வலம்/வளம், பழம்
`pʌɻʌm` vs பலம் `bʌlʌm`, கழகம்/கலகம், தமிழ் `tʌmiɻ` vs தமில்) — the old
`ɭ→l` alias was the only merger source at label level. After each teacher
fine-tune: synthesise both members of each pair in carrier sentences with
teacher + student, transcribe with IndicConformer, and require correct
distinction in both directions. If a pair collapses acoustically, oversample
sentences containing that contrast in the next fine-tune round rather than
accepting the merge.

Environment pitfalls hit and fixed in `kikiri_image`: exact pins from
Maya/kikiri (transformers RoPE breaks on newer releases), `einops`,
`einops_exts`, `click`, `pandas`, `matplotlib` imports in the fork;
`monotonic_align` must be **pip-installed** (in-place build leaves a
namespace-package shadow); `meldataset` requires a **numeric** speaker id
(`0` for single-speaker); batch 16 OOMs at 24 GB in the discriminator
(use batch 4 + expandable segments).
