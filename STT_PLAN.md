# A space-efficient Tamil speech-to-text, built from the TTS lessons

> Goal: a Tamil + code-mix ASR in **≤ 50 MB int8 ONNX**, running **≥ 20× real
> time on one CPU core**, streaming with ~300–600 ms word latency, with word
> timestamps — good enough to be the quality gate and eval judge for the TTS
> project in `PLAN.md`.

This is the mirror image of the TTS plan. Every design rule below came from
that project, applied backwards.

---

## 0. The mirror

| TTS (PLAN.md) | STT (here) |
|---|---|
| Teacher = Maya 2 Native (best Tamil voice) | Teacher = **ensemble** of best Tamil ASRs (no single one is best at everything) |
| Sequence-level distillation: teacher generates audio | Sequence-level distillation: teacher generates **transcripts** (pseudo-labels) |
| Non-autoregressive, phoneme-rate student | Non-autoregressive **frame-synchronous** student (CTC / transducer) |
| Front end = G2P + text normaliser | Back end = **one written form** + loanword/number/punctuation normaliser |
| Renderer (harmonic head vs iSTFTNet/Vocos/FARGAN) is the quality/cost bottleneck | **Encoder + head + quantisation** is the size/speed bottleneck |
| GAN + harmonic/modulation statistic losses | CTC/transducer loss + KD on posteriors + augmentation + **weight averaging** |
| int8 ONNX, one CPU thread | int8 ONNX, one CPU core, sherpa-onnx streaming |
| UTMOS/CER incomparable across benchmarks | WER/CER/PER incomparable across benchmarks; paired bootstrap |
| Blind AB listening test is primary | **Blind transcript error review** + phonetically weighted metrics are primary |
| `06_listening_test.py`, `07_renderer_probe.py` | `08_asr_eval.py` (fold WER / merger-aware PER / confusion matrix) |

---

## 1. What the references actually are (and their real sizes)

| Model | Params | Deployed size | Speed | Tamil quality | Licence | Role |
|---|---:|---:|---|---|---|---|
| [Scicom-intl/Tiny-Malaysian-STT-CTC](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-CTC) | 36.8M | **42.1 MB int8** | **28× / 1 core**, 41× streaming 640 ms | FLEURS-ta WER 20.0, CV22-ta 12.2 | **Apache-2.0** | ⭐ **the size/speed target** |
| [Scicom-intl/Tiny-Malaysian-STT-Transducer](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer) | 41.7M | **49.8 MB int8** | **21× / 1 core** | FLEURS-ta WER 16.0, CV22-ta 8.3 | **Apache-2.0** | ⭐ **more accurate, same budget** |
| [X-ASR-zh-en](https://huggingface.co/GilgameshWind/X-ASR-zh-en) | 160M | **~615 MB fp32 ONNX** (encoder 593 MB + decoder 11 + joiner 10) | 1 CPU thread, 160–1920 ms chunks | zh/en only | Apache-2.0 | **recipe/toolkit**, not a size target |
| [parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) | 0.63B | **0.9 GB int8 encoder** (2.4 GB fp32), ~2.8 GB peak RAM | 28× on **8** threads | best conversational Tamil: PER 9.44 IndicVoices; word timestamps 94% within 0.2 s | CC-BY-SA-4.0 weights, Apache-2.0 code | ⭐ **teacher / label generator** |
| [MERaLiON-3-3B-ASR](https://huggingface.co/MERaLiON/MERaLiON-3-3B-ASR) | 3B | ~6 GB bf16 (single 80 GB GPU) | GPU, vLLM | Tamil WER 25.83 (SEA-SpeechBench), strong EN↔Tamil code-switch | MERaLiON-3 Public Licence (custom) | teacher for code-switch |
| [lemuralabs/tamil-asr-qwen3](https://huggingface.co/lemuralabs/tamil-asr-qwen3) | 1.7B | GPU | GPU, beam 5 | FLEURS-ta **CER 7.95** / WER 25.27 | **Apache-2.0** | ⭐ teacher for read Tamil |
| [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | 600M | int8 ONNX packaging exists | CPU | FLEURS-ta CER 9.33; CTC posteriors + timings | — | teacher / frame-level KD / aligner |
| [Thedal V11](https://huggingface.co/Badri0510/thedal-tamil-full-v11) | Whisper-based | **98 MB int8 ONNX** (Android) | ARM CPU | Tamil WER 33% on 200 bilingual queries | Apache-2.0 | cautionary tale (§5) |

**Two conclusions:**

1. **Kili and MERaLiON-3-3B are not space-efficient.** They are excellent
   *teachers*. Kili's 0.9 GB encoder + 2.8 GB RAM is ~20× our disk budget;
   MERaLiON-3 needs an 80 GB GPU and has a custom licence.
2. **The Scicom recipe is the one to copy.** It is the TTS distillation
   philosophy applied to ASR, and it is Apache-2.0 with a fully released,
   measured, one-CPU-core model. X-ASR contributes the public
   [icefall/Zipformer training + ONNX streaming export scripts](https://github.com/Gilgamesh-J/X-ASR)
   (`train.py`, `finetune.py`, `export-onnx-streaming.py`, `streaming_decode.py`)
   and the sherpa-onnx serving path — but its own checkpoint is 160M/615 MB,
   so you train a **much smaller Tamil-only Zipformer**, not a copy of it.

⚠️ Published scores are **not comparable**: FLEURS-ta CER 7.95 (Qwen3),
WER 25.83 (MERaLiON on SEA-SpeechBench), PER 9.44 (Kili on IndicVoices) and
WER 16.0 (Scicom on FLEURS) use different sets, metrics and normalisers.
Re-run every system on one held-out set with one scorer.

---

## 1b. Other recipes: the under-100 MB accuracy ladder

### Shruti Tamil — the actual "small AND accurate" baseline

[udgamlabs/shruti-tamil](https://huggingface.co/udgamlabs/shruti-tamil) is
**55.9M params in a 29.7 MB file**, Apache-2.0, built on
[Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) (16.9 MB,
Apache-2.0) via Shruti Hindi:

- 8 encoder + 8 decoder layers, width 512; **all weights retrained with 4-bit
  quantisation-aware training** (8-bit activations), plus **700 Tamil
  vocabulary pieces**. 16 kHz audio of any length; Cactus engine on
  macOS/Linux/Windows/Android/iOS/**WebAssembly**.
- **10.8× real time on a 2021 Samsung Galaxy F62 with 64 MB peak RAM**;
  0 words invented on 100 silent clips; browser demo runs fully on-device.
- Accuracy (200 clips/set, same scorer): FLEURS 38.5 WER, Kathbath
  test-unknown 33.2, DiarBench conversation **52.5** — *"most accurate
  Tamil model under 100 MB that we measured"*. Writes **51.5%** of English
  words in Latin (others ≤8%), so code-mixed Tamil is its strength.
- Honest failure list: pure Tamil ~28% worse than IndicConformer; number
  swaps (நூத்தம்பது → மூத்தம்பது), loanwords written in Tamil script,
  spoken-vs-written forms counted as errors, language detection, unseen
  names, no punctuation.

⚠️ **Shruti's benchmark (2 Nov 2026) predates Scicom's v6 (30 Nov 2026)** and
did not include it. Both quote "FLEURS Tamil WER" — Shruti 38.5 on 200 clips
vs Scicom 16.0–20.0 — but with different subsets, normalisers and
conventions. **Nobody has compared them on the same set.** Your first job is
to run Shruti, Scicom CTC/Transducer, IndicConformer and Kili on one held-out
set with `08_asr_eval.py`.

### Other teachers / reference points

| Model | Size | Tamil quality | Role |
|---|---:|---|---|
| [Hima-ASR](https://huggingface.co/Prahaladha/hima-asr) | 0.46B / 920 MB (ONNX int8 487 MB, q4 360 MB) | **Tamil WER 17.4 overall**, 15.4 Kathbath, 14.0 MILE — beats 1.2B Flex/Core on Tamil, on the same clips/scorer | ⭐ strong read-Tamil teacher; Qwen3-ASR encoder + Gemma-3-270M decoder, **Gemma terms** → labels only, check terms |
| [IndicConformer Tamil ONNX](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-ta-onnx) | **137.7 MB int8**, MIT ONNX export of AI4Bharat hybrid CTC/RNNT large | FLEURS 27.8, Kathbath 25.0, DiarBench 58.7 | accuracy reference at ~140 MB; native CTC/RNNT teacher for frame-level KD + alignment |
| [Thedal AED INT4](https://huggingface.co/Badri0510/Thedal-AED-Tamil-Tanglish-English-INT4-ConvINT8-ONNX) | 102.6 MB | FLEURS 42.2, Kathbath 38.1 | non-commercial licence |
| [SenseVoice-Small](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | 234M, non-AR, 50+ langs | zh/en/ja/ko/**yue** only — no Tamil tag | not applicable |
| Moonshine tiny | 27M / 34 MB Q8_0 | English + 12 single-language fine-tunes, **no Tamil** | not applicable |
| omniASR CTC 300M int8 | 326 MB | WER 35.5 on Malaysian benchmark | too big |

### 1c. The distillation recipes that close the gap

**This is the real answer to "small but not accurate":** Scicom's problem is
not Zipformer — it is a weak Tamil teacher, thin Tamil data and no KD.
Shruti's problem is not 29.7 MB — it is no strong-teacher distillation.

| Recipe | Result |
|---|---|
| [Knowledge Distillation for Neural Transducers, ICASSP 2022](https://arxiv.org/abs/2110.03334) | One-best-path KD in the transducer lattice; student **10× smaller** than teacher. WERR 11.5% (non-streaming) / 6.8% (streaming) with 100 h labelled → **48.2% / 38.5% with 860 h unlabelled audio**. LM shallow fusion for targets gives further gains. **Unlabelled data is the biggest single lever.** |
| [Zipformer distillation, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/zhang25n_interspeech.pdf) | 91M teacher → **21M student** with multiple weighted KD losses |
| [CTC / transducer semi-supervised KD](https://www.mlmi.eng.cam.ac.uk/files/2020-2021_dissertations/knowledge_distillation_for_end-to-end_asr.pdf) | 25.7% / 29.6% relative WER reduction from unlabelled data |
| [To Distill or Not to Distill, ACL 2024](https://aclanthology.org/2024.acl-long.680.pdf) | Best distilled Arabic model **45.0% WER beat its teacher Whisper-large-v2 55.1%** and SeamlessM4T-large-v2 47.0% — students can exceed teachers |
| Scicom (empirical) | Student beat its Malaysian-tuned Whisper teacher on Tamil (16.0 vs 27.6 FLEURS) |
| Shruti (empirical) | **4-bit QAT from the start**, not post-hoc quantisation — why 55.9M fits in 29.7 MB without a collapse |
| Kili (empirical) | +2,044 Tamil pieces with romanisation warm-start; 57 → 27 tokens/sentence |
| Scicom (empirical) | Weight averaging over 5–10 short runs; free accuracy, zero size cost |

**Combine them:** Shruti's 4-bit QAT skeleton (or Scicom's small Zipformer) +
a Tamil-strong teacher ensemble (Hima-ASR / lemuralabs / Kili / IndicConformer)
+ large-scale unlabelled Tamil pseudo-labels + one-best-path/CTC KD + weight
averaging. That is the recipe that targets both 30–50 MB *and* good Tamil.

**Size rungs to choose from:**

| Rung | Target | Skeleton | Expected tradeoff |
|---|---|---|---|
| 1 | **~30 MB** | Shruti/Whistle-style 55M with 4-bit QAT + strong-teacher KD | best RAM/portability; needs the most KD work |
| 2 | **~50 MB** | Scicom-style small Zipformer + CTC/transducer + KD | best speed/streaming; proven 1 CPU core |
| 3 | **~140 MB** | IndicConformer Tamil int8 (prune/distil from there) | best read-Tamil accuracy without a 0.9 GB teacher |

---

## 1d. How the high-accuracy Tamil ASRs actually work — and how to port it

None of the accurate models are small. But **most of what makes them accurate is
training methodology, not parameter count** — and training methodology costs
zero bytes at inference. Here is what each one does, then the port.

### The models and their recipes

| Model | Size | Tamil result | What they actually do |
|---|---:|---|---|
| [Indic-Transcribe-Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) (Bodhan AI / IIT Madras, AI4Bharat, NVIDIA) | 1.22B, gated, Indic Open Model Licence | **PER 1.33 Kathbath / 5.27 FLEURS / 0.69 OpenSLR-65** (best read Tamil in Kili's comparison); WER 19.8 overall (Hima's scorer) | [NVIDIA Canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2) architecture: **FastConformer encoder (32 layers, 811M) + Transformer decoder**, task tokens select language, built-in LID, long-form. 25 languages, native script, NeMo. |
| [Indic-Transcribe-Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex) | 1.2B | WER 20.9 overall | Same Canary base, 27 languages; native / mixed / romanised output; noisy real-world + education/agriculture/healthcare domains. |
| [Hima-ASR](https://huggingface.co/Prahaladha/hima-asr) | 0.46B / 920 MB (ONNX int8 487 MB, q4 360 MB) | **WER 17.4 Tamil** — best of the four compared on Tamil, at under half the size of the 1.2B models | Qwen3-ASR-1.7B audio encoder (12.5 fps) + projector + **Gemma-3-270M decoder with vocab trimmed 262,144 → 63,335 pieces** (0.59B → 0.46B, same transcripts) + **17.5M multitask decision head** (tone, emotion, intent, topic, urgency, language, speaker) attending over audio frames. |
| [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) ([paper](https://arxiv.org/html/2608.08235v2), [blog](https://huggingface.co/blog/ARTPARK-IISc/sravaani-how-vision-helps-hearing)) | ~430M, ~900 MB FP16, MIT | DiarBench conversation 44.0 (native reference) vs Shruti 62.2 | **Three stages**: (1) wav2vec2-style **contrastive SSL pretraining on 29,912 h unlabelled** Vaani audio (105 languages), (2) **audio–image alignment** with a frozen SigLIP2-Large (11.85M pairs / 16,580 h, SigLIP sigmoid contrastive + MaxSim, 16 audio query tokens) — *no new audio, no transcripts*, (3) supervised fine-tune on ~31,000 h labelled (Tamil 1,441 h) with a **hybrid TDT–CTC decoder** (λ_CTC = 0.3, TDT durations {0..4}), 17-layer FastConformer d=1024, 8× subsampling, 128 mel, BPE-5,000, lr 1e-5, 50 epochs. |
| [lemuralabs/tamil-asr-qwen3](https://huggingface.co/lemuralabs/tamil-asr-qwen3) | 1.7B, Apache-2.0 | **FLEURS-ta CER 7.95** / WER 25.27 | Two stages: full fine-tune on **803 h conversational** IndicVoices → merge → **LoRA r64/α128 on read corpora** (Shrutilipi 462 h + Kathbath 172 h + FLEURS + TTS). **LoRA beat full-parameter FT.** 4×H100, beam 5. |
| [Vistaar / IndicWhisper](https://github.com/AI4Bharat/vistaar) (AI4Bharat) | Whisper-sized | lowest WER on 39/59 benchmarks | **10,700 h labelled across 12 languages / 59 domain benchmarks**; fine-tune Whisper on the whole diverse mix. |
| [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | 33.7B (4.3B active) | — | Parallel Expert Encoder (trainable ASR encoder + frozen diarization) + hybrid Mamba-Transformer MoE LLM; SFT then a **short RL stage**; MTP + **CTC timestamp heads**; verbatim. |
| [Kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) | 0.63B | best conversational Tamil (PER 9.44) | Verbatim labels, loanword script convention, tokenizer warm-start, 525 h Maya-2 synthetic speech, heavy augmentation, EMA, native word timestamps. |

### The Hima data recipe — the most useful document of the lot

A [field guide](https://serverlessvc.com/field-guides/hima-asr-indic-speech-recognition.html)
based on the author's post lists **132,130 h scraped/relabelled + 49,061 h from
34 open datasets**, of which only **22,121 h were typed by people**. They group
data by **label provenance**, not language:

| Provenance | Hours | How to use it |
|---|---:|---|
| Typed by people | 22,121 | anchor the model; **finish training on this** |
| Read from script | 13,153 | word/script coverage, but studio-flat |
| Machine / aligned | 13,787 + 132,130 scraped | volume; **filter hard, weight low** |

Their pipeline sketch: pick a pretrained base, standardise audio/text,
**pseudo-label with a strong teacher** (drop clips where the teacher is unsure,
two teachers disagree, LID is wrong, or text length doesn't fit), deduplicate by
audio+text hash, hold out test speakers/sentences, **sample by quality not by
size**, train in stages (projector → full mix → short human-typed pass), report
per-language/per-set WER + CER. This is *exactly* the TTS quality gate in
`PLAN.md` Stage 3, applied to ASR — and it is why a 0.46B model beats 1.2B ones
on Tamil.

### Cross-cutting patterns — and the port to 30–50 MB

| # | What the big models do | Port to our student | Bytes at inference |
|---|---|---|---|
| 1 | **SSL pretraining on unlabelled audio** (SraVaani: 29,912 h contrastive, wav2vec2-style) | Pretrain the **small** 30–40M encoder with the same contrastive objective on unlabelled Tamil audio *before* any transcripts; then fine-tune + distill. Biggest accuracy lever, zero deploy cost. | **0** |
| 2 | **Hybrid CTC + transducer/TDT loss** (SraVaani λ_CTC=0.3; IndicConformer CTC/RNNT; Kili TDT; Scicom dual heads) | Keep both heads: CTC gives alignments/timestamps and regularises; transducer/TDT gives accuracy. Both non-autoregressive. Scicom already ships both. | ~1–2 MB |
| 3 | **Auxiliary multitask heads** (Hima 17.5M decision head; Nemotron diarization; SraVaani audio–image) | Add cheap heads during training — LID, spoken-vs-written style, number normalisation, intent/emotion — then **drop them at export**. Better encoder, no inference cost. | **0** |
| 4 | **Vocabulary surgery** (Hima 262k→63k pieces, 0.59B→0.46B; Kili +2,044 with romanisation warm-start; Shruti +700; SraVaani BPE-5,000) | Tamil-only **akshara vocab ~300 units** + Latin pieces. Shrinks output layer, cuts tokens/sentence, aligns with CER. | saves MB |
| 5 | **Verbatim / one written form + loanword convention** (Kili) | Decide and enforce; measure spoken→written rewrite rate. | 0 |
| 6 | **Quality-weighted sampling by label provenance** (Hima) | Sample human-typed Tamil higher than pseudo-labelled; finish with a short human-typed pass. | 0 |
| 7 | **Stage-wise adaptation, LoRA beat full FT** (lemuralabs) | Pretrain on conversational pseudo-labels → low-LR/LoRA pass on clean read data → short human-typed pass. | 0 |
| 8 | **Massive unlabelled pseudo-labels + KD** (ICASSP 2022: WERR 11.5% → 48.2% with 860 h unlabelled; Hima 132k h relabelled) | Teacher ensemble → confidence/agreement/LID/length filters → one-best-path transducer KD or CTC KD. The single biggest fix for Scicom's weak Tamil. | 0 |
| 9 | **LM shallow fusion** (Kili's gated Sangraha 5-gram: Kathbath fold WER 29.15 → 25.38; KD paper: LM-fused teacher targets help students) | Compact pruned n-gram LM with a Latin gate; also use LM-fused teacher transcripts as KD targets. | ~1–5 MB |
| 10 | **Word timestamps / CTC alignments** (Kili 94% within 0.2 s; Nemotron CTC timestamp head) | Free from the CTC head; also becomes the TTS forced aligner. | 0 |
| 11 | **4-bit QAT + weight averaging** (Shruti, Scicom) | QAT from the start, average 5–10 short runs. | already counted |

**Bottom line:** accuracy at 30–50 MB comes from **SSL pretraining +
teacher pseudo-labels on unlabelled Tamil audio + hybrid CTC/transducer KD +
auxiliary heads dropped at export + vocabulary surgery + QAT** — not from a
bigger model. Every one of those is a training-time cost.

⚠️ **Licensing for teachers**: Bodhan Core/Flex are gated under the Indic Open
Model Licence; Hima is a **Gemma derivative** (Gemma Terms of Use); Kili is
CC-BY-SA-4.0; MERaLiON-3 has a custom public licence; lemuralabs and SraVaani
are Apache-2.0 / MIT. For a clean Apache-2.0 product, use Shruti / Scicom /
Cactus Whistle / icefall as the skeleton and Apache/MIT teachers (lemuralabs,
SraVaani, Maya 2 for synthetic audio); treat the gated ones as teacher-only
with a licence check.

---

## 2. The Scicom recipe, line by line (this is the blueprint)

From the [paper](https://arxiv.org/abs/2612.02114) and the two model cards:

1. **Teacher pseudo-labels with confidence filtering.** A fine-tuned Whisper
   large-v3 (used only through its API) transcribed 80% of 4,071 h; only
   confident transcripts were kept. This is sequence-level knowledge
   distillation ([Kim & Rush](https://arxiv.org/abs/1606.07947)) + the same
   quality gate as TTS Stage 3.
2. **Human labels carry the hard cases.** The ablation: teacher transcripts
   of podcasts/video carried the benchmark; **human labels carried Mandarin,
   Tamil, dialects and telephone calls**. Do not pseudo-label everything.
3. **One written form.** Every transcript normalised to a single convention —
   exactly the diglossia problem Kili measured (§4).
4. **Augmentation**: 45% of clips through a simulated telephone line; plus
   noise, reverb, codecs, babble, overlapping talkers, speed ±10%.
5. **Small Zipformer encoder from scratch** + CTC head (36.8M) or transducer
   head (41.7M). 8-bit ONNX. sherpa-onnx, **one CPU core**.
6. **Weight averaging (model soup).** v6 = v5 averaged 80:20 with 7 short
   continuation runs; earlier versions averaged 8–10 runs. *"Averaging the
   weights of short continuations beat the best single run on almost every
   test set."* Free quality, zero extra inference cost — the most
   space-efficient trick in the whole recipe.
7. **Streaming from the same weights**: causal encoder with 2.56 s lookback,
   exported at 160/320/640 ms chunks; median word latency 302/423/626 ms.

**Tamil-specific bonus:** the student **beat its Whisper teacher on Tamil**
(FLEURS-ta WER 16.0 vs teacher 27.6; CV22-ta 8.3 vs 26.1). The teacher was
Malaysian-tuned, not Tamil-tuned. Lesson: **a teacher weak in your target
language is a bad ceiling — ensemble in a Tamil-specialised teacher.**

---

## 3. Recommended build: Tamil-only Zipformer + CTC/transducer

### 3.1 Teachers (pseudo-label generators, not deployed)

| Teacher | Why | Licence |
|---|---|---|
| `lemuralabs/tamil-asr-qwen3` | best read Tamil (FLEURS-ta CER 7.95), Apache-2.0 | Apache-2.0 |
| `shrirajh/parakeet-tamil-kili` | best **conversational** Tamil, verbatim, native word timestamps | CC-BY-SA-4.0 (labels only; check terms) |
| `MERaLiON/MERaLiON-3-3B-ASR` | best EN↔Tamil code-switching | custom public licence — check before commercial use |
| `ai4bharat/indic-conformer-600m-multilingual` | CTC posteriors → frame-level KD + forced alignment | — |
| **Hold-out judge** | one ASR kept entirely out of training, reward generation and checkpoint selection — exactly Maya 2's ASR-2 rule | — |

**Do not** use the same model as both pseudo-label source and final judge:
you will get inflated scores. This is the ASR version of the TTS "teacher
ceiling / judge leakage" trap.

### 3.2 Student

```
16 kHz mono → 80-dim log-mel (25 ms / 10 ms)
  → small causal Zipformer encoder (~30–40M params, 6–12 layers, d=128–192)
  → CTC head  [simple, fastest, 28×, ~42 MB int8]
  → transducer head (stateless predictor + joiner)  [more accurate, 21×, ~50 MB]
  → greedy / shallow-fused small n-gram LM
  → int8 ONNX, sherpa-onnx, 1 CPU core, streaming 160/320/640 ms
```

**Vocabulary: Tamil akshara units, not 5,000 BPE pieces.** Kili appended 2,044
Tamil pieces to Parakeet's 8,192 tokenizer and cut a Tamil sentence from 57 →
27 tokens, warm-starting each new embedding from the mean of its romanisation
(`க்கு` ← "kku"). A Tamil-only model needs ~300 akshara units (consonant +
vowel sign + pulli as one symbol) + Latin pieces for code-mix. That shrinks
the output layer, eliminates OOV on agglutinative words, and aligns the model
with character-level CER scoring.

**Targets:** ≤ 50 MB int8 (Tamil-only should beat Scicom's 4-language 42–50 MB),
≥ 20× RT on one core, CER ≤ best teacher + 1 pt on the same held-out set,
word timestamps within 0.2 s for TTS alignment.

### 3.3 Data

| Source | Hours | Use |
|---|---:|---|
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/indicvoices) Tamil | 803 | conversational, human labels |
| [Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi) Tamil | 462 | read/news |
| [Kathbath](https://huggingface.co/datasets/ai4bharat/kathbath) Tamil | 172 | read, studio |
| [FLEURS](https://huggingface.co/datasets/facebook/flores)-ta train | ~38 | read — **reserve test for eval** |
| [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) via [indic-tts-mini-24k](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-mini-24k) | 32 | studio, ready QA overlays |
| [zhagaramlabs/tamil-conversational-speech](https://huggingface.co/datasets/zhagaramlabs/tamil-conversational-speech) (gated) | 100K–1M clips | spontaneous Tamil + Tanglish |
| [Common Voice 22 ta](https://commonvoice.mozilla.org/) | — | read, diverse speakers |
| **Unlabelled Tamil audio** | as much as you can | teacher pseudo-labels + confidence filter |
| **Synthetic speech from your Maya 2 TTS** | 100–500 h | code-mix / rare words — Kili used 525 h of Maya 2 synthetic Tamil-English |

That last row closes the loop with `PLAN.md`: Kili generated 525 h of
**Maya 2** synthetic Tamil-English with random speaker vectors (no voice
cloning) reading [Tanglish-Corpus-185k](https://huggingface.co/datasets/vishnu-n/Tanglish-Corpus-185k),
and Scicom added synthetic code-switched payment calls. Your TTS project is
also your ASR data factory.

### 3.4 Label normalisation — the highest-leverage Tamil detail

[Kili's write-up](https://shrirajh.github.io/parakeet-tamil-kili/) measured
that the three strongest other open Tamil models rewrite spoken Tamil into
written Tamil **53–54% of the time** (நாங்க → நாங்கள், இல்ல → இல்லை); Kili did
it 0 times. Tamil is diglossic. Decide explicitly and enforce one convention:

- **Verbatim by default** (keep spoken forms, fillers, backchannels,
  repetitions); formalisation is a separate text model's job.
- **Loanword script convention**: English words in Latin with Tamil suffix
  attached (`meeting-க்கு`, `office-ல`). Kili converted only the labels a
  context-checked lexicon was sure about (99% precision, 64% recall) and the
  model still produced 89% Latin loanwords. Precision-first partial labels
  are enough.
- **Numbers** as Tamil words; **punctuation** added by a text model that may
  only *add* marks, never change letters (Kili used Gemma 4 12B).
- **Drop broken/duplicate labels** (Kili removed ~31k recordings; Scicom
  audited reference errors: 7% of Kathbath "errors" were reference typos).
- Use [Maatru-v1](https://huggingface.co/zhagaramlabs/maatru-v1) (ByT5 Tanglish
  normalisation) and [Uraikal's Tamil text tools](https://pypi.org/project/uraikal/0.1.0/)
  (`clean`, `letters`, `length`, `tamil_share`, numbers).

### 3.5 Training

- From scratch with CTC loss and/or transducer loss; optional **frame-level
  KD** (KL on teacher CTC posteriors from IndicConformer, aligned by CTC
  segmentation) — the ASR analogue of Paradee's teacher-intermediate regression.
- SpecAugment + GPU augmentation (noise, reverb, telephone codecs, babble,
  overlap, speed ±10%). Scicom: 45% telephone line.
- **Quantisation-aware training**, then int8 ONNX export. Thedal V11 found
  INT8 quantisation caused a **P/V phoneme flip** in Tamil and needed a final
  ultra-low learning-rate "acoustic hardening" stage. Do QAT from the start.
- **Weight averaging** over 5–10 short continuation runs (Scicom v4.1 → v6,
  Kili used EMA). Free accuracy, no size cost.
- Verify ONNX int8 vs PyTorch fp32 transcript-by-transcript before shipping;
  Kili reports int8 costs ≤ 0.3 WER.

### 3.6 Evaluation — do not use WER alone

Kuyil's TTS card showed real recordings scoring **2.7% CER but 17.2% WER**:
Tamil agglutination makes WER unstable. Use:

| Metric | Tool | Notes |
|---|---|---|
| **CER (primary)** | `08_asr_eval.py` | NFC, zero-width/punctuation cleanup, spaces removed |
| **fold WER/CER** | Kili's `kili.metrics.wer` (or `08_asr_eval.py --fold`) | folds Latin/Tamil loanwords, number words, punctuation, case |
| **merger-aware PER** | `08_asr_eval.py` | weighted phoneme edit distance: ல/ள/ழ, ண/ந/ன, ர/ற, vowel length cost 0.25 (Kili) — separates *misheard* from *misspelled* |
| **EER** | embedding cosine | meaning preservation, AUC 0.88 vs blind judges in Kili |
| **Confusion matrix** | `08_asr_eval.py` | which Tamil letters are actually confused |
| Paired bootstrap | `08_asr_eval.py` | 95% CI over per-clip CER differences, not a point estimate |
| Buckets | manifest | conversational / read / code-mix / dialect / telephone / noise / long-form |
| **Blind transcript review** | humans | audit reference errors, spoken-vs-written rewrites, retroflex confusions |
| Size / speed / latency | sherpa-onnx | bytes on disk, peak RAM, ×RT on **one core**, word latency |

Benchmarks: [Uraikal A1](https://pypi.org/project/uraikal/0.1.0/) (Zhagaram
Labs' Tamil ASR track, covers dialects/Tanglish/ழ-ள-ல distinctions, nine
regional score bands), FLEURS-ta, Common Voice 22 ta, Kathbath, IndicVoices,
[SEA-SpeechBench](https://github.com/SEA-SpeechBench/SEA-SpeechBench) for
code-switch. **Hold out one ASR judge from all training and selection.**

---

## 4. Why this also fixes the TTS project

Build the ASR first (or in parallel). It becomes:

1. the **quality gate** for Maya 2 teacher audio (Stage 3 of `PLAN.md`),
2. the **CER judge** for TTS evaluation (Stage 9),
3. the **forced aligner** for the Paradee Route-C durations (Stage 5) — CTC
   segmentation gives character/akshara timings,
4. **word timestamps** for a Paradee-style `with_timestamps`,
5. a **synthetic-data generator** in the other direction: Kili proves Maya 2
   audio is useful ASR training data.

⚠️ **Avoid circularity:** if you train the ASR on Maya 2 synthetic audio and
then use that ASR to judge TTS trained on the same audio, the scores are
circular. Keep a real-speech held-out set and a second, independent judge.

---

## 5. Traps specific to space efficiency

- **Params ≠ bytes.** X-ASR is 160M params but **593 MB fp32 encoder**; Kili is
  0.63B with a **0.9 GB int8 encoder**. Only Scicom actually lands at 42–50 MB
  because it trained a *small Zipformer from scratch*. Always budget int8 ONNX
  bytes and peak RAM, not parameter count.
- **Custom/share-alike licences.** Kili weights CC-BY-SA-4.0, MERaLiON-3
  custom public licence, Vachik CC-BY-SA-4.0. Apache-2.0 output requires
  Apache-2.0 teachers (lemuralabs) or teacher-generated labels with a licence
  check. Scicom's Apache-2.0 model/code and icefall/sherpa-onnx are clean.
- **Quantisation hurts Tamil phonemes.** Thedal V11's P/V flip; use QAT, and
  measure CER before/after int8 with a paired bootstrap.
- **Teacher weakness in Tamil.** Scicom's student beat its Malaysian-tuned
  Whisper teacher on Tamil. Ensemble a Tamil-specialised teacher.
- **Do not compare published numbers across benchmarks** (§1).
- **Reference labels are noisy.** Kili found 7% of Kathbath errors were
  reference errors; Scicom removed ~31k broken labels. Audit by ear.

---

## 6. Decision tree

```
Want the smallest useful Tamil STT?
├─ fastest / simplest  → Zipformer + CTC, ~42 MB int8, 28x 1 core
├─ most accurate       → Zipformer + transducer, ~50 MB int8, 21x 1 core
└─ need streaming      → same weights, causal encoder, 160/320/640 ms chunks

Teachers: lemuralabs (read) + kili (conversational/verbatim) + MERaLiON-3
          (code-switch) + IndicConformer (CTC posteriors/alignment)
Hold out one judge entirely. Train from scratch. QAT. Weight-average runs.
Do NOT deploy kili / MERaLiON / X-ASR checkpoints -- they are >0.9 GB.
```

---

## 7. Sources

- [Scicom-intl/Tiny-Malaysian-STT-CTC](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-CTC) ·
  [Transducer](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer) ·
  [Tiny Malaysian Speech-to-Text paper](https://arxiv.org/abs/2612.02114)
- [X-ASR-zh-en](https://huggingface.co/GilgameshWind/X-ASR-zh-en) ·
  [X-ASR GitHub (icefall/Zipformer recipe)](https://github.com/Gilgamesh-J/X-ASR) ·
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) ·
  [icefall](https://github.com/k2-fsa/icefall)
- [parakeet-tamil-kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) ·
  [write-up](https://shrirajh.github.io/parakeet-tamil-kili/) ·
  [code](https://github.com/shrirajh/parakeet-tamil-kili)
- [MERaLiON-3-3B-ASR](https://huggingface.co/MERaLiON/MERaLiON-3-3B-ASR) ·
  [SEA-SpeechBench](https://github.com/SEA-SpeechBench/SEA-SpeechBench)
- [lemuralabs/tamil-asr-qwen3](https://huggingface.co/lemuralabs/tamil-asr-qwen3) ·
  [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) ·
  [Thedal V11](https://huggingface.co/Badri0510/thedal-tamil-full-v11)
- [Uraikal](https://pypi.org/project/uraikal/0.1.0/) ·
  [Maatru-v1](https://huggingface.co/zhagaramlabs/maatru-v1) ·
  [Zhagaram Tamil conversational speech](https://huggingface.co/datasets/zhagaramlabs/tamil-conversational-speech)
- [IndicVoices](https://huggingface.co/datasets/ai4bharat/indicvoices) ·
  [Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi) ·
  [Kathbath](https://huggingface.co/datasets/ai4bharat/kathbath) ·
  [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) ·
  [indic-tts-mini-24k](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-mini-24k) ·
  [Tanglish-Corpus-185k](https://huggingface.co/datasets/vishnu-n/Tanglish-Corpus-185k)
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947) ·
  [Maya 2 Native](https://huggingface.co/maya-research/maya2-native)

- [udgamlabs/shruti-tamil](https://huggingface.co/udgamlabs/shruti-tamil) ·
  [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) ·
  [OpenVoiceOS IndicConformer Tamil ONNX](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-ta-onnx)
- High-accuracy recipes: [Indic-Transcribe-Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) ·
  [Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex) ·
  [Hima-ASR](https://huggingface.co/Prahaladha/hima-asr) ·
  [Hima data recipe field guide](https://serverlessvc.com/field-guides/hima-asr-indic-speech-recognition.html) ·
  [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) ·
  [SraVaani paper](https://arxiv.org/html/2608.08235v2) ·
  [SraVaani blog](https://huggingface.co/blog/ARTPARK-IISc/sravaani-how-vision-helps-hearing) ·
  [Vistaar / IndicWhisper](https://github.com/AI4Bharat/vistaar) ·
  [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
- Distillation: [Knowledge Distillation for Neural Transducers, ICASSP 2022](https://arxiv.org/abs/2110.03334) ·
  [Zipformer distillation, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/zhang25n_interspeech.pdf) ·
  [Semi-supervised CTC/transducer KD](https://www.mlmi.eng.cam.ac.uk/files/2020-2021_dissertations/knowledge_distillation_for_end-to-end_asr.pdf) ·
  [To Distill or Not to Distill, ACL 2024](https://aclanthology.org/2024.acl-long.680.pdf)

---

## 8. Workspace files

| File | Purpose |
|---|---|
| [configs/stt.yaml](configs/stt.yaml) | Every knob: teachers, student, data, normalisation, eval |
| [scripts/08_asr_eval.py](scripts/08_asr_eval.py) | Tamil CER / fold WER / merger-aware PER / confusion matrix / paired bootstrap |
| [PLAN.md](PLAN.md) | The TTS project this ASR serves |
| [scripts/06_listening_test.py](scripts/06_listening_test.py) | Blind AB/MOS harness (reuse for transcript review) |
