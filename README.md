# Paradee Tamil

A Paradee-style distilled Tamil TTS model: **7.88M parameters, 8.49 MB int8 ONNX,
~28–32× real-time on one CPU thread**, distilled from
[Kokoro-82M-Tamil](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil) on Modal.

**Model & weights:** [huggingface.co/sivasub987/paradee-tamil-tts](https://huggingface.co/sivasub987/paradee-tamil-tts)
(`paradee_int8.onnx` + clean PyTorch `.pt` weights). This repo is the code, plans and analysis.

## Quick start

```bash
# Inference (ONNX only, no torch):
pip install onnxruntime numpy soundfile   # + espeak-ng for Tamil G2P
python - <<'PY'
import json, re, numpy as np, soundfile as sf, onnxruntime as ort
from phonemizer.backend import EspeakBackend
vocab = json.load(open("vocab.json"))  # on the HF repo
be = EspeakBackend(language="ta", preserve_punctuation=True, with_stress=True)
t = "வணக்கம், இது தமிழ் கோகோரோ பேச்சுத் தொகுப்பு சோதனை."
t = t.replace("%", " சதவீதம் ")
ipa = be.phonemize([t], strip=True)[0].replace("\n", " ").replace("(en)", " ").replace("(ta)", " ")
ipa = ipa.replace("\u026d", "l").replace("\u0289", "u")
ids = np.array([[0, *[vocab[c] for c in ipa if c in vocab], 0]], dtype=np.int64)
sess = ort.InferenceSession("paradee_int8.onnx", providers=["CPUExecutionProvider"])
wav = sess.run(None, {"input_ids": ids, "speed": np.array([1.0], np.float32)})[0][0]
sf.write("hello.wav", wav, 24000)
PY

# Full training on Modal (12 resumable stages, checkpoints on a Modal volume):
modal run modal_app.py --stage smoke
modal run modal_app.py --stage audit
modal run modal_app.py --stage build_prompts --n 12000
modal run modal_app.py --stage gen_teacher --limit 500   # slice first, check by ear
modal run modal_app.py --stage gen_teacher
modal run modal_app.py --stage regen_gpu --workers 4
modal run modal_app.py --stage train_text
modal run modal_app.py --stage train_decoder1
modal run modal_app.py --stage train_decoder_gan10
modal run modal_app.py --stage train_decoder_gan3
modal run modal_app.py --stage train_vhead
modal run modal_app.py --stage train_vhead_gan
modal run modal_app.py --stage export
modal volume get paradee-tamil-data outputs/paradee_v1.1 ./out/paradee_v1.1
```

Local (non-Modal) equivalents are in `scripts/` — see
[PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md) §4 for the Paradee training commands.

## Results

| | Teacher (Kokoro-82M-Tamil) | This model |
|---|---:|---:|
| Params | 82M | **7.88M** |
| Size | 327 MB fp32 | **8.49 MB int8 ONNX** |
| Speed (1 CPU thread) | ~3–8× RT | **27–32× RT** |
| Periodicity (held-out probe) | 0.74 | **0.77** |
| Harmonic/noise 2–4 kHz | 1.84 dB | **2.06 dB** |

Export head-check vs PyTorch: 1.9e-07. No CER/MOS study yet — eval scripts are
included (`scripts/04_eval.py`, `06_listening_test.py`, `07_renderer_probe.py`).

Samples: `samples/modal_audit_fixed/` (teacher), `samples/text_side_eval/` (student vs teacher), `samples/modal_variants/` (inference-path variants).

## ⚠️ Checkpoint loading warning

Loading `Kokoro-82M-Tamil` with plain `pip install kokoro` silently produces
**static**: the checkpoint uses `parametrizations.weight.original0/1`, pip
kokoro builds `weight_g/weight_v` modules, and `KModel` falls back to
`strict=False`. Remap `original0→weight_g`, `original1→weight_v` after
construction (see `scripts/09_gen_teacher_kokoro_tamil.py`). The teacher
author's demo Space does the same conversion. Our exported ONNX is unaffected.

## Repository layout

| Path | Contents |
|---|---|
| [PARADEE_ANALYSIS.md](PARADEE_ANALYSIS.md) | Paradee 1.0→1.3 script-by-script analysis + Tamil adaptation map |
| [PLAN_KOKORO_TAMIL.md](PLAN_KOKORO_TAMIL.md) | Execution plan, Modal runbook, execution log |
| [PLAN.md](PLAN.md) / [STT_PLAN.md](STT_PLAN.md) | Earlier Maya-2-first TTS renderer research / companion Tamil ASR plan |
| [modal_app.py](modal_app.py) + [modal_support/](modal_support/) | Modal app (image, volume, 12 stages) + Paradee patcher |
| [scripts/](scripts/) | Prompt corpus, teacher generation, GPU regen, eval, listening test, probes |
| [configs/](configs/) | `tamil_kokoro.yaml`, `modal.yaml`, earlier Maya-2/STT configs |
| [run_pipeline.sh](run_pipeline.sh) | One-command sequential pipeline (all stages resumable) |

## Limitations

- ள/ல are merged (teacher trained with `ɭ→l`); fixing needs a teacher
  re-fine-tune with a 180-token vocab (documented in PLAN_KOKORO_TAMIL.md §3).
- Single voice (`ta_female`). Male voice = add a style-table row + replay (Paradee 1.2 recipe).
- Runtime G2P needs eSpeak-NG (GPL-3.0) today; a learned G2P is the follow-up.
- Student quality is bounded by its teacher. Verify by ear before production use.

## License & attribution

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Weights are on
Hugging Face under the same license; Rasa voices require CC BY attribution.

Built with gratitude on other people's open work — full thanks in
[NOTICE](NOTICE): Paradee (Sahil Mahendrakar), Kokoro (hexgrad), Kokoro-82M-Tamil
(ragunath-ravi), StyleTTS2 (yl4579), kikiri-tts (semidark), Rasa (AI4Bharat),
Tamil Wikipedia contributors, and the Indic Tiny TTS / Mithi / Vachik / Kuyil /
Maya 2 teams whose baselines shaped every design decision here.
