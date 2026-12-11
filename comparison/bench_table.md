# Tamil TTS comparison — ours vs Indic Tiny TTS, teacher, MMS

Sentences: first 100 of google/fleurs `ta_in` test split (FLORES devtest).
Every system spoke the same text. CER = edit distance / reference length,
spaces removed, after NFC + punctuation normalisation (scripts/08_asr_eval.py).
Absolute values are **not** comparable to Indic Tiny TTS's card numbers
(different sentence subset; his judge settings may use RNNT decoding).

## Primary judge: ai4bharat/indic-conformer-600m-multilingual (AutoModel, CTC)

| Model | Size | CER, % | Extra errors vs Paradee Tamil (ours), points (95% CI) | Result |
|---|---:|---:|---:|---|
| **Paradee Tamil (ours)** | 7.9M | **6.37** |  |  |
| facebook/mms-tts-tam | 29.1M | 6.42 | +0.05 [-1.61, +1.48] | same |
| sulabhkatiyar/indic-tiny-tts-tamil | 22.5M | 7.30 | +0.93 [+0.46, +1.50] | ours better |
| Kokoro-82M-Tamil (teacher) | 82M | 6.38 | +0.01 [-0.20, +0.22] | same |

## Secondary judge: openai/whisper-large-v3

| Model | CER, % |
|---|---:|
| Paradee Tamil | 5.81 |
| sulabhkatiyar/indic-tiny-tts-tamil | 7.26 |
| Kokoro-82M-Tamil (teacher) | 6.20 |
| facebook/mms-tts-tam | 11.16 |

Paired bootstrap (10,000 resamples, seed 0) over per-sentence CER differences.
Result: `ours better` when the whole 95% CI is above zero (other model makes
more errors), `same` when it includes zero, `worse` when entirely below zero.

Method mirrors sulabhkatiyar/indic-tiny-tts-tamil's appendix, with two
documented differences: (1) sentence subset is FLEURS ta_in test first 100,
(2) IndicConformer decoding is CTC greedy via AutoModel (his card does not
state CTC vs RNNT).
