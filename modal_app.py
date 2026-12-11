#!/usr/bin/env python3
"""Paradee distillation of Kokoro-82M-Tamil, running on Modal.

Scaffold for PLAN_KOKORO_TAMIL.md (Track A). All state lives on the
`paradee-tamil-data` volume mounted at /data:

    /data/prompts/{train,heldout}.jsonl          -- from 01_build_prompts.py
    /data/teacher/manifest.jsonl
    /data/teacher/shards/shard_0000.pt ...       -- from 09_gen_teacher_*.py
    /data/work/paradee/                          -- Paradee clone (patched for Tamil)
    /data/work/paradee/training/{checkpoints,models,out}/

Run from THIS directory (the tamil tts workspace root):

    modal run modal_app.py --stage smoke                  # cheap CPU check (~1 min after image build)
    modal run modal_app.py --stage audit                 # teacher sanity: 24 sentences -> shards + WAVs
    modal run modal_app.py --stage build_prompts         # needs /data/raw/ta.txt OR the HF fallback
    modal run modal_app.py --stage gen_teacher --limit 500   # 500-sentence corpus slice
    modal run modal_app.py --stage gen_teacher           # full corpus (resumable)
    modal run modal_app.py --stage regen                 # CPU re-render, fixed seeds (resumable)
    modal run modal_app.py --stage train_text            # 8,000 steps
    modal run modal_app.py --stage train_decoder1        # 50,000 steps
    modal run modal_app.py --stage train_decoder_gan10   # +5,000 GAN, mel-weight 10
    modal run modal_app.py --stage train_decoder_gan3    # +5,000 GAN, mel-weight 3
    modal run modal_app.py --stage train_vhead           # 40,000 steps, --head v2 harm 2 / mod 5
    modal run modal_app.py --stage train_vhead_gan       # 15,000 GAN steps
    modal run modal_app.py --stage export                # -> /data/outputs/paradee_v1.1/*.onnx

    modal volume ls paradee-tamil-data /
    modal volume get paradee-tamil-data outputs/paradee_v1.1 ./out/paradee_v1.1

Every Paradee trainer is resumable from its checkpoints/<run>/last.pt on the
volume, so a Modal timeout just means: re-run the same stage.

Auth: uses the active Modal profile (see `modal profile current`). No token
secret belongs in this file or in the image. HF models used here are public,
so no HF secret is required; optionally create one:
`modal secret create huggingface HF_TOKEN=hf_...` and add
secrets=[modal.Secret.from_name("huggingface", required=False)] if you hit
HF rate limits.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "paradee-tamil-tts"
VOLUME_NAME = "paradee-tamil-data"
DATA = Path("/data")
WORK = DATA / "work"
PARADEE_DIR = WORK / "paradee"
TRAINING = PARADEE_DIR / "training"
PARADEE_REPO = "https://github.com/sahilmahendrakar/paradee.git"

# ---------------------------------------------------------------- image
# Paradee training runs on a plain torch install with --device cuda (no MPS);
# the Tamil teacher G2P needs espeak-ng at *training* time only.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch>=2.4",
        "torchaudio>=2.4",
        "kokoro>=0.9.2",
        "huggingface_hub",
        "soundfile>=0.12",
        "numpy>=1.26",
        "pyyaml>=6.0",
        "datasets>=3.0",
        "pyarrow",
        "tqdm",
        "phonemizer-fork>=3.3.2",
        "espeakng-loader>=0.2.4",
        "misaki[en]>=0.9.4",
        "onnx>=1.16",
        "onnxruntime>=1.18",
    )
    .add_local_dir("scripts", remote_path="/app/scripts")
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_dir("modal_support", remote_path="/app/modal_support")
)

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ENV = {"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"}


# ---------------------------------------------------------------- helpers (run inside containers)
def J(obj) -> str:
    """Return JSON text, not a dict.

    Modal pickles function results (cloudpickle). A plain dict whose values
    were produced with torch in scope can drag a `torch` module reference
    into the pickle, which the local Modal CLI environment cannot import --
    the run then dies at deserialization even though the function succeeded.
    JSON strings are immune to that and print cleanly from the entrypoint.
    """
    return json.dumps(obj, ensure_ascii=False, default=str)


def commit_vol() -> None:
    try:
        data_vol.commit()
        print("volume committed", flush=True)
    except Exception as e:  # commits also happen on clean function exit
        print(f"volume commit skipped: {e}", flush=True)


def run_cmd(cmd, cwd=None) -> None:
    print(f"+ {' '.join(str(c) for c in cmd)}  (cwd={cwd})", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, check=True)


def ensure_paradee() -> Path:
    """Clone Paradee onto the volume (once) and patch it for the Tamil teacher."""
    if not (PARADEE_DIR / ".git").exists():
        WORK.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--depth", "1", PARADEE_REPO, str(PARADEE_DIR)])
    run_cmd([sys.executable, "/app/modal_support/patch_paradee.py", str(PARADEE_DIR)])
    training = TRAINING
    (training / "data").mkdir(parents=True, exist_ok=True)
    (training / "checkpoints").mkdir(parents=True, exist_ok=True)
    (training / "models").mkdir(parents=True, exist_ok=True)
    # Paradee trainers read data/teacher/shard_*.pt ; our generator writes
    # /data/teacher/shards/shard_*.pt -- link them.
    link = training / "data" / "teacher"
    target = DATA / "teacher" / "shards"
    target.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != target.resolve():
            link.unlink()
            link.symlink_to(target, target_is_directory=True)
    elif link.exists():
        if any(link.glob("shard_*.pt")):
            raise RuntimeError(f"{link} is a real directory with shards; refusing to overwrite")
        link.rmdir()
        link.symlink_to(target, target_is_directory=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    return training


def run_build_prompts(n: int = 25000) -> None:
    out_train = DATA / "prompts" / "train.jsonl"
    if out_train.exists():
        print(f"prompts already present: {out_train}", flush=True)
        return
    raw = DATA / "raw" / "ta.txt"
    if raw.exists():
        run_cmd([sys.executable, "/app/scripts/01_build_prompts.py",
                 "--input", str(raw), "--out-dir", str(DATA / "prompts"),
                 "--n", str(n), "--holdout", "500", "--min-chars", "6"])
        return
    # Fallback: Tamil Wikipedia chunks from the HF Hub.
    print("no /data/raw/ta.txt; trying HF dataset wickkiey/tamil-wikipedia-chunked", flush=True)
    try:
        run_cmd([sys.executable, "/app/scripts/01_build_prompts.py",
                 "--hf-dataset", "wickkiey/tamil-wikipedia-chunked", "--text-field", "text",
                 "--out-dir", str(DATA / "prompts"), "--n", str(n), "--holdout", "500"])
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "prompt build failed and /data/raw/ta.txt is missing. Upload one with:\n"
            "  modal volume put paradee-tamil-data ./ta.txt raw/ta.txt\n"
            "(one Tamil sentence per line), then re-run --stage build_prompts"
        ) from e


def list_dir(p: Path, label: str) -> dict:
    size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
    files = [str(f.relative_to(p)) for f in sorted(p.rglob("*")) if f.is_file()][:50] if p.exists() else []
    print(f"{label}: {p}  {size/1e6:.1f} MB  files={files[:10]}", flush=True)
    return {"path": str(p), "bytes": size, "files": files}


# ---------------------------------------------------------------- smoke (cheap CPU)
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=600)
def smoke() -> dict:
    import shutil
    import torch

    print("python:", sys.version.split()[0], flush=True)
    print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available(), flush=True)
    print("espeak-ng:", shutil.which("espeak-ng"), "scripts:", sorted(p.name for p in Path("/app/scripts").glob("*.py")), flush=True)
    (DATA / "smoke_ok.txt").write_text(f"smoke ok, torch {torch.__version__}\n")
    commit_vol()
    return J({"torch": str(torch.__version__), "cuda": bool(torch.cuda.is_available()),
              "espeak_ng": shutil.which("espeak-ng")})


# ---------------------------------------------------------------- audit (teacher sanity, small GPU)
AUDIT_SENTENCES = [
    "வணக்கம், இது தமிழ் கோகோரோ பேச்சுத் தொகுப்பு சோதனை.",
    "சென்னையில் நேற்று நாற்பத்தைந்து மில்லிமீட்டர் மழை பதிவானது.",
    "கழகம், அழகு, வழக்கு, பழம், இளம், அளவு, வளம் ஆகிய சொற்கள் ள மற்றும் ழ ஒலிகளைச் சோதிக்கின்றன.",
    "அவர்களுடைய மிகப்பெரிய தொழில்நுட்பத் திட்டங்கள் வெற்றிகரமாக நிறைவேற்றப்பட்டன.",
    "ஸ்ரீஹரிகோட்டாவில் இருந்து ஜி.எஸ்.எல்.வி ராக்கெட் விண்ணில் செலுத்தப்பட்டது.",
    "பள்ளிக்கூடத்தில் மாணவர்கள் பாடம் படித்துக் கொண்டிருந்தார்கள்.",
    "நீங்கள் இப்போது கட்டுரையைப் படிக்க விரும்புகிறீர்களா, அல்லது பிறகு படிக்கச் சேமித்து வைக்கட்டுமா?",
    "கடந்த நிதியாண்டில் வங்கியின் மொத்த லாபம் அதிகரித்துள்ளது என்று அறிக்கை கூறுகிறது.",
]


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=1800)
def audit_teacher(voice: str = "ta_female", limit: int = 24) -> dict:
    import json
    import soundfile as sf
    import torch

    if limit <= 0:
        limit = 24
    (DATA / "audit").mkdir(parents=True, exist_ok=True)
    prompts = DATA / "audit" / "prompts_v2.jsonl"
    if not prompts.exists():
        rows = [{"id": f"audit_{i:03d}", "text": AUDIT_SENTENCES[i % len(AUDIT_SENTENCES)]}
                for i in range(limit)]
        prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    run_cmd([sys.executable, "/app/scripts/09_gen_teacher_kokoro_tamil.py",
             "--prompts", str(prompts), "--out-dir", str(DATA / "audit" / "teacher_v3"),
             "--voice", voice, "--device", "cuda", "--limit", str(limit), "--shard-size", "500"])
    shard = sorted((DATA / "audit" / "teacher_v3" / "shards").glob("shard_*.pt"))[0]
    rows = torch.load(shard)
    hours = sum(len(r["audio"]) for r in rows) / 24000 / 3600
    keys = sorted(rows[0].keys())
    print(f"audit rows={len(rows)} hours={hours:.3f} keys={keys}", flush=True)
    for i, r in enumerate(rows[:3]):
        sf.write(str(DATA / "audit" / f"sample_{i}.wav"), r["audio"].numpy(), 24000)
    result = {"rows": len(rows), "hours": round(hours, 4), "keys": keys,
              "ps_example": rows[0]["ps"], "voice": voice}
    commit_vol()
    return J(result)




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=1800)
def audit_variants(voice: str = "ta_female") -> dict:
    """Isolate why generated audio could be noise: compare inference variants.

    A: official KModel.forward, no fuse, no STFT patch (author quickstart path)
    B: official forward after remove_weight_norm fuse (Paradee load_teacher fuse=True)
    C: manual Paradee-style forward (09 script), no STFT patch
    D: manual forward WITH cpu-canonical STFT patch (current 09 behaviour)
    Saves /data/audit_variants/{variant}.wav and returns per-variant stats.
    Also reports whether each sub-module state dict loads strictly.
    """
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download

    text = AUDIT_SENTENCES[0]

    def stats(wav_np):
        x = np.asarray(wav_np, dtype=np.float32)
        seg = int(0.2 * 24000)
        rms = [float(np.sqrt(np.mean(x[i:i+seg] ** 2))) for i in range(0, max(len(x)-seg,1), seg)]
        mid = x[len(x)//2-12000:len(x)//2+12000]
        if len(mid) == 24000:
            P = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) ** 2
            f = np.fft.rfftfreq(len(mid), 1/24000)
            hf = float(P[(f>=8000)&(f<12000)].sum() / max(P.sum(), 1e-12))
        else:
            hf = -1.0
        return {"seconds": round(len(x)/24000, 2),
                "rms_mean": round(float(np.mean(x**2) ** 0.5), 4),
                "rms200_min": round(min(rms), 4), "rms200_max": round(max(rms), 4),
                "rms200_cv": round(float(np.std(rms)/max(np.mean(rms),1e-9)), 3),
                "zcr": round(float(np.mean(np.abs(np.diff(np.sign(x))))/2), 3),
                "hf_8_12k_frac": round(hf, 3)}

    def load(fuse=False, patch=False):
        import importlib.util
        spec = importlib.util.spec_from_file_location("g09", "/app/scripts/09_gen_teacher_kokoro_tamil.py")
        g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
        class A:  # minimal args namespace for g.load_model/load_voice
            repo_id = "ragunath-ravi/Kokoro-82M-Tamil"; config = None; model = None
        _args = A(); _args.voice = voice
        dev = torch.device("cuda")
        model = g.load_model(_args, dev)
        if fuse:
            from torch.nn.utils import remove_weight_norm
            from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations
            for _, m in model.named_modules():
                try: remove_weight_norm(m)
                except Exception: pass
                if is_parametrized(m, "weight"):
                    try: remove_parametrizations(m, "weight", leave_parametrized=True)
                    except Exception: pass
        if patch:
            g.canonical_stft(model)
        pack = g.load_voice(_args, dev)
        be = g.make_g2p()
        ps = g.tamil_to_ipa(text, be)
        return g, model, pack, ps

    def manual_run(g, model, pack, ps):
        dev = torch.device("cuda"); vocab = model.vocab
        with torch.no_grad():
            ids = torch.LongTensor([[0, *[vocab[c] for c in ps if c in vocab], 0]]).to(dev)
            T = ids.shape[1]; r = pack[T-3].to(dev)
            L = torch.full((1,), T, device=dev); mask = torch.zeros(1, T, dtype=torch.bool, device=dev)
            bert_dur = model.bert(ids, attention_mask=(~mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
            s = r[:, 128:]
            d = model.predictor.text_encoder(d_en, s, L, mask)
            x, _ = model.predictor.lstm(d)
            dur = torch.sigmoid(model.predictor.duration_proj(x)).sum(-1)
            pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
            idx = torch.repeat_interleave(torch.arange(T, device=dev), pred_dur)
            aln = torch.zeros(T, idx.shape[0], device=dev); aln[idx, torch.arange(idx.shape[0], device=dev)] = 1; aln = aln[None]
            en = d.transpose(-1, -2) @ aln
            F0, Nn = model.predictor.F0Ntrain(en, s)
            t_en = model.text_encoder(ids, L, mask); asr = t_en @ aln
            audio = model.decoder(asr, F0, Nn, r[:, :128]).squeeze()
            return audio.cpu().numpy(), float(F0.mean()), float(Nn.mean()), int(pred_dur.sum())

    out = {}
    (DATA / "audit_variants").mkdir(parents=True, exist_ok=True)
    # strict-load diagnostics for the checkpoint
    ckpt = hf_hub_download(repo_id="ragunath-ravi/Kokoro-82M-Tamil", filename="kokoro_tamil_kmodel.pth")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    out["ckpt_top_keys"] = sorted(sd.keys())
    out["ckpt_decoder_sample_keys"] = sorted(sd.get("decoder", {}).keys())[:6]

    # A: official, no fuse, no patch
    g, model, pack, ps = load(fuse=False, patch=False)
    T = len([c for c in ps if c in model.vocab]) + 2
    with torch.no_grad():
        wav = model.forward(ps, pack[T-3].to("cuda")).cpu().numpy()
    sf.write(str(DATA / "audit_variants" / "A_official.wav"), wav, 24000)
    out["A_official_nofuse_nopatch"] = stats(wav); del model, pack; torch.cuda.empty_cache()

    # B: official + fuse
    g, model, pack, ps = load(fuse=True, patch=False)
    T = len([c for c in ps if c in model.vocab]) + 2
    with torch.no_grad():
        wav = model.forward(ps, pack[T-3].to("cuda")).cpu().numpy()
    sf.write(str(DATA / "audit_variants" / "B_official_fuse.wav"), wav, 24000)
    out["B_official_fuse"] = stats(wav); del model, pack; torch.cuda.empty_cache()

    # C: manual, no patch
    g, model, pack, ps = load(fuse=False, patch=False)
    wav, f0m, nmn, tot = manual_run(g, model, pack, ps)
    sf.write(str(DATA / "audit_variants" / "C_manual.wav"), wav, 24000)
    out["C_manual_nopatch"] = {**stats(wav), "F0_mean": round(f0m,2), "N_mean": round(nmn,4), "frames": tot}
    del model, pack; torch.cuda.empty_cache()

    # D: manual + canonical patch (current 09 behaviour)
    g, model, pack, ps = load(fuse=False, patch=True)
    wav, f0m, nmn, tot = manual_run(g, model, pack, ps)
    sf.write(str(DATA / "audit_variants" / "D_manual_patch.wav"), wav, 24000)
    out["D_manual_patch"] = {**stats(wav), "F0_mean": round(f0m,2), "N_mean": round(nmn,4), "frames": tot}
    commit_vol()
    return J(out)




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=1800)
def audit_checkpoint(voice: str = "ta_female") -> dict:
    """Diagnose checkpoint loading: strict-load report per submodule + tensor
    comparisons vs the KModel-constructor fallback, then regenerate after a
    forced strict remap-load. Explains F0_mean ~= 4.9 (log-scale?) artefacts."""
    import importlib.util
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download

    spec = importlib.util.spec_from_file_location("g09", "/app/scripts/09_gen_teacher_kokoro_tamil.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    class A:
        repo_id = "ragunath-ravi/Kokoro-82M-Tamil"; config = None; model = None
    _args = A(); _args.voice = voice
    dev = torch.device("cuda")
    model = g.load_model(_args, dev)
    pack = g.load_voice(_args, dev)
    be = g.make_g2p()
    ps = g.tamil_to_ipa(AUDIT_SENTENCES[0], be)

    ckpt_path = hf_hub_download(repo_id="ragunath-ravi/Kokoro-82M-Tamil", filename="kokoro_tamil_kmodel.pth")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    report = {"strict_load": {}, "tensor_diffs": {}}
    for top in ("bert", "bert_encoder", "predictor", "text_encoder", "decoder"):
        sub = sd[top]
        remapped = {(k[7:] if k.startswith("module.") else k): v for k, v in sub.items()}
        try:
            getattr(model, top).load_state_dict(remapped, strict=True)
            report["strict_load"][top] = "OK strict"
        except Exception as e:
            report["strict_load"][top] = str(e)[:1200]
    # After the strict remap loads above, weights should now be exactly the ckpt's.
    def diff_for(mod_path, ckpt_top, ckpt_key):
        try:
            cur = dict(model.named_parameters())
            # named_parameters strips parametrization wrappers differently; use state_dict
            msd = model.state_dict()
            if mod_path in msd and ckpt_key in sd.get(ckpt_top, {}):
                a = msd[mod_path].float().cpu(); b = sd[ckpt_top][ckpt_key].float().cpu()
                if a.shape == b.shape:
                    return round(float((a-b).abs().max()), 6)
                return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
            return "key not found both sides"
        except Exception as e:
            return f"err {e}"
    report["tensor_diffs"] = {
        "bert_encoder.weight": diff_for("bert_encoder.weight", "bert_encoder", "module.bert_encoder.weight")
            if "module.bert_encoder.weight" in sd.get("bert_encoder", {})
            else diff_for("bert_encoder.weight", "bert_encoder", "bert_encoder.weight"),
        "predictor.F0_proj.weight": diff_for("predictor.F0_proj.weight", "predictor", "module.F0_proj.weight")
            if "module.F0_proj.weight" in sd.get("predictor", {})
            else diff_for("predictor.F0_proj.weight", "predictor", "F0_proj.weight"),
    }
    report["predictor_subkeys_sample"] = sorted(sd.get("predictor", {}).keys())[:8]
    report["bert_encoder_subkeys"] = sorted(sd.get("bert_encoder", {}).keys())[:8]

    # Regenerate after forced strict loads.
    vocab = model.vocab
    with torch.no_grad():
        ids = torch.LongTensor([[0, *[vocab[c] for c in ps if c in vocab], 0]]).to(dev)
        T = ids.shape[1]; r = pack[T-3].to(dev)
        L = torch.full((1,), T, device=dev); mask = torch.zeros(1, T, dtype=torch.bool, device=dev)
        bert_dur = model.bert(ids, attention_mask=(~mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        sstyle = r[:, 128:]
        d = model.predictor.text_encoder(d_en, sstyle, L, mask)
        x, _ = model.predictor.lstm(d)
        dur = torch.sigmoid(model.predictor.duration_proj(x)).sum(-1)
        pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
        idx = torch.repeat_interleave(torch.arange(T, device=dev), pred_dur)
        aln = torch.zeros(T, idx.shape[0], device=dev); aln[idx, torch.arange(idx.shape[0], device=dev)] = 1; aln = aln[None]
        en = d.transpose(-1, -2) @ aln
        F0, Nn = model.predictor.F0Ntrain(en, sstyle)
        t_en = model.text_encoder(ids, L, mask); asr = t_en @ aln
        audio = model.decoder(asr, F0, Nn, r[:, :128]).squeeze().cpu().numpy()
    (DATA / "audit_variants").mkdir(parents=True, exist_ok=True)
    sf.write(str(DATA / "audit_variants" / "E_strict_remap.wav"), audio, 24000)
    seg = int(0.2 * 24000)
    rms = [float(np.sqrt(np.mean(audio[i:i+seg] ** 2))) for i in range(0, max(len(audio)-seg, 1), seg)]
    report["E_strict_remap"] = {
        "seconds": round(len(audio)/24000, 2),
        "F0_mean": round(float(F0.mean()), 3), "F0_max": round(float(F0.max()), 2),
        "F0_std": round(float(F0.std()), 3), "N_mean": round(float(Nn.mean()), 4),
        "rms200_cv": round(float(np.std(rms)/max(np.mean(rms), 1e-9)), 3),
        "frames": int(pred_dur.sum()), "ps_len": len(ps)}
    commit_vol()
    return J(report)




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=600)
def audit_g2p() -> dict:
    """What does espeak-ng Tamil do with digits, rupees and English words?
    Prints raw IPA and the aliased (training) IPA for probe strings."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("g09", "/app/scripts/09_gen_teacher_kokoro_tamil.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    be = g.make_g2p()
    tests = [
        "வணக்கம் 2026 ஆம் ஆண்டு",
        "விலை ₹500 மட்டுமே",
        "3.5% உயர்ந்தது",
        "காலை 9:30 மணிக்கு வாருங்கள்",
        "12/08/2026 தேதி",
        "meeting-க்கு OTP 482913 அனுப்புங்கள்",
        "catering order confirm பண்ணிட்டேன்",
        "தமிழ் கோகோரோ பேச்சு சோதனை",
    ]
    out = {}
    for t in tests:
        raw = be.phonemize([t], strip=True)[0].replace("\n", " ")
        out[t] = {"raw": raw.strip(), "training_aliases": g.tamil_to_ipa(t, be)}
        print(t, "=>", out[t]["training_aliases"], flush=True)
    return J(out)


# ---------------------------------------------------------------- corpus
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=3600)
def build_prompts(n: int = 25000) -> dict:
    run_build_prompts(n)
    commit_vol()
    return J(list_dir(DATA / "prompts", "prompts"))


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=21600)
def gen_teacher(voice: str = "ta_female", limit: int = 0, shard_size: int = 500, n: int = 25000) -> dict:
    run_build_prompts(n)
    cmd = [sys.executable, "/app/scripts/09_gen_teacher_kokoro_tamil.py",
           "--prompts", str(DATA / "prompts" / "train.jsonl"),
           "--out-dir", str(DATA / "teacher"), "--voice", voice,
           "--device", "cuda", "--shard-size", str(shard_size)]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    run_cmd(cmd)
    commit_vol()
    return J(list_dir(DATA / "teacher", "teacher corpus"))


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=21600, memory=32768, cpu=8)
def regen_audio() -> dict:
    training = ensure_paradee()
    run_cmd([sys.executable, "scripts/regen_audio.py"], cwd=training)
    commit_vol()
    return J(list_dir(DATA / "teacher" / "shards", "teacher shards (CPU-rendered)"))




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=1800, memory=32768)
def check_shards(n_rows: int = 20) -> dict:
    """Sanity-check generated teacher shards BEFORE long training:
    hours, F0 distribution (expect mean ~100-300 Hz voiced), waveform RMS
    variation (expect CV > 0.3; flat ~0.02 = noise/broken load), keys."""
    import numpy as np
    import torch

    shards = sorted((DATA / "teacher" / "shards").glob("shard_*.pt"))
    if not shards:
        raise RuntimeError("no shards in /data/teacher/shards -- run gen_teacher first")
    total_rows, total_secs = 0, 0.0
    for sh in shards:
        rows = torch.load(sh, map_location="cpu")
        total_rows += len(rows)
        total_secs += sum(len(r["audio"]) for r in rows) / 24000
    first = torch.load(shards[0], map_location="cpu")[:n_rows]
    f0 = torch.cat([r["F0"].flatten().float() for r in first])
    voiced = f0[f0 > 30]
    cvs = []
    for r in first:
        x = r["audio"].float().numpy() / 32767
        seg = int(0.2 * 24000)
        rms = [float(np.sqrt(np.mean(x[i:i+seg] ** 2))) for i in range(0, max(len(x)-seg, 1), seg)]
        cvs.append(float(np.std(rms) / max(np.mean(rms), 1e-9)))
    report = {
        "shards": len(shards), "rows": total_rows, "hours": round(total_secs / 3600, 2),
        "keys": sorted(first[0].keys()),
        "F0_voiced_mean_hz": round(float(voiced.mean()), 1) if len(voiced) else None,
        "F0_voiced_median_hz": round(float(voiced.median()), 1) if len(voiced) else None,
        "rms200_cv_mean": round(float(np.mean(cvs)), 3),
        "rms200_cv_min": round(float(np.min(cvs)), 3),
        "audio_cpu_flagged": bool(first[0].get("audio_cpu")),
    }
    print(report, flush=True)
    return J(report)




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=7200, memory=32768)
def regen_gpu(shard_start: int = 0, shard_end: int = 0) -> dict:
    """GPU re-render of a shard range (scripts/11_regen_gpu.py).
    shard_end == 0 means: only report the shard count (entrypoint warm-up)."""
    training = ensure_paradee()
    shards = sorted((DATA / "teacher" / "shards").glob("shard_*.pt"))
    if shard_end == 0:
        return J({"shards": len(shards), "range": [shard_start, shard_start]})
    run_cmd([sys.executable, "/app/scripts/11_regen_gpu.py",
             "--start", str(shard_start), "--end", str(shard_end), "--device", "cuda"], cwd=training)
    commit_vol()
    return J({"range": [shard_start, shard_end]})




@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=3600, memory=32768)
def normalize_shards() -> dict:
    """Rewrite every teacher shard with CPU tensors (Paradee's original shard
    format). GPU regen loaded rows with map_location=cuda and saved them back
    as CUDA tensors, which crashes train_decoder's collate (mixed devices)
    and would crash CPU-only export. Atomic per-shard replace."""
    import os
    import torch

    shards = sorted((DATA / "teacher" / "shards").glob("shard_*.pt"))
    for path in shards:
        rows = torch.load(path, map_location="cpu")
        for r in rows:
            for k, v in list(r.items()):
                if torch.is_tensor(v):
                    r[k] = v.cpu()
        tmp = str(path) + ".tmp"
        torch.save(rows, tmp)
        os.replace(tmp, path)
        print(f"normalized {path.name}: {len(rows)} rows on CPU", flush=True)
    commit_vol()
    return J({"shards": len(shards)})


# ---------------------------------------------------------------- Paradee training (resumable)
def _train(stage: str, cmd: list[str]) -> dict:
    training = ensure_paradee()
    shards = sorted((DATA / "teacher" / "shards").glob("shard_*.pt"))
    if not shards:
        raise RuntimeError("no teacher shards in /data/teacher/shards -- run --stage gen_teacher first")
    print(f"{stage}: {len(shards)} shards", flush=True)
    run_cmd([sys.executable] + cmd, cwd=training)
    commit_vol()
    ck = training / "checkpoints"
    return J({"stage": stage, "checkpoints": list_dir(ck, "checkpoints") if ck.exists() else {}})


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_text(steps: int = 8000, bs: int = 32, through_decoder: bool = False) -> dict:
    if steps <= 0:
        steps = 8000
    cmd = ["scripts/train_text.py", "s+mlp", "--steps", str(steps), "--bs", str(bs), "--device", "cuda"]
    if through_decoder:
        cmd.append("--through-decoder")
    return _train("train_text", cmd)


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_decoder1(steps: int = 50000, bs: int = 16) -> dict:
    if steps <= 0:
        steps = 50000
    return _train("train_decoder1", ["scripts/train_decoder.py", "A", "--steps", str(steps),
                                     "--bs", str(bs), "--device", "cuda"])


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_decoder_gan10(steps: int = 5000, bs: int = 8) -> dict:
    if steps <= 0:
        steps = 5000
    return _train("train_decoder_gan10",
                  ["scripts/train_decoder.py", "A", "--gan", "--mel-weight", "10",
                   "--init-from", "checkpoints/dec_A/last.pt", "--steps", str(steps),
                   "--bs", str(bs), "--tag", "_gan10", "--device", "cuda"])


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_decoder_gan3(steps: int = 5000, bs: int = 8) -> dict:
    if steps <= 0:
        steps = 5000
    return _train("train_decoder_gan3",
                  ["scripts/train_decoder.py", "A", "--gan", "--mel-weight", "3",
                   "--init-from", "checkpoints/dec_A_gan10/last.pt", "--steps", str(steps),
                   "--bs", str(bs), "--shards", "8", "--tag", "_gan3", "--device", "cuda"])


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_vhead(steps: int = 40000, bs: int = 16) -> dict:
    if steps <= 0:
        steps = 40000
    # --utmos deliberately omitted: UTMOS is English-trained and missed Paradee's buzz.
    return _train("train_vhead",
                  ["scripts/train_vhead.py", "--head", "v2", "--fine-stft",
                   "--harm-weight", "2", "--mod-weight", "5", "--shards", "999",
                   "--steps", str(steps), "--bs", str(bs),
                   "--eval-every", "10000", "--tag", "2_full", "--device", "cuda"])


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="A10G", timeout=43200, memory=32768)
def train_vhead_gan(steps: int = 15000, bs: int = 8) -> dict:
    if steps <= 0:
        steps = 15000
    return _train("train_vhead_gan",
                  ["scripts/train_vhead.py", "--head", "v2", "--fine-stft",
                   "--harm-weight", "2", "--mod-weight", "5", "--shards", "999",
                   "--gan", "--mel-weight", "3", "--bs", str(bs),
                   "--init-from", "checkpoints/vh2_full/last.pt", "--steps", str(steps),
                   "--tag", "2_fullgan", "--device", "cuda"])


# ---------------------------------------------------------------- export (CPU)
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=3600, memory=16384)
def export_onnx() -> dict:
    training = ensure_paradee()
    dec = training / "checkpoints" / "vh2_fullgan" / "last.pt"
    txt = training / "checkpoints" / "text_s+mlp" / "last.pt"
    for p in (dec, txt):
        if not p.exists():
            raise RuntimeError(f"missing checkpoint {p} -- run the training stages first")
    run_cmd([sys.executable, "scripts/export_paradee_v1_1.py", str(dec),
             "--text", str(txt), "--out", "models/paradee_v1.1"], cwd=training)
    out = DATA / "outputs" / "paradee_v1.1"
    out.mkdir(parents=True, exist_ok=True)
    import shutil
    for f in (training / "models" / "paradee_v1.1").glob("*"):
        if f.is_file():
            shutil.copy2(f, out / f.name)
    commit_vol()
    return J(list_dir(out, "exported ONNX (download with: modal volume get paradee-tamil-data outputs/paradee_v1.1 ./out)"))


# ---------------------------------------------------------------- entrypoint
@app.local_entrypoint()
def main(stage: str = "smoke", voice: str = "ta_female", limit: int = 0,
         n: int = 25000, steps: int = 0, bs: int = 0, shard_size: int = 500,
         through_decoder: bool = False, workers: int = 4) -> None:
    """Dispatch one stage. Examples:
        modal run modal_app.py --stage smoke
        modal run modal_app.py --stage gen_teacher --limit 500
        modal run modal_app.py --stage train_text --through-decoder
    """
    print(f"stage={stage} voice={voice} limit={limit} n={n}", flush=True)
    if stage == "smoke":
        print(smoke.remote())
    elif stage == "audit":
        print(audit_teacher.remote(voice=voice, limit=limit if limit > 0 else 24))
    elif stage == "audit_variants":
        print(audit_variants.remote(voice=voice))
    elif stage == "audit_checkpoint":
        print(audit_checkpoint.remote(voice=voice))
    elif stage == "audit_g2p":
        print(audit_g2p.remote())
    elif stage == "build_prompts":
        print(build_prompts.remote(n=n))
    elif stage == "gen_teacher":
        print(gen_teacher.remote(voice=voice, limit=limit, shard_size=shard_size, n=n))
    elif stage == "regen":
        print(regen_audio.remote())
    elif stage == "regen_gpu":
        total = json.loads(regen_gpu.remote(0, 0))["shards"]
        w = max(1, min(workers, total))
        bounds = [round(i * total / w) for i in range(w + 1)]
        print(f"regen_gpu: {total} shards across {w} GPU workers, ranges {list(zip(bounds[:-1], bounds[1:]))}", flush=True)
        calls = [regen_gpu.spawn(bounds[i], bounds[i + 1]) for i in range(w)]
        for c in calls:
            print(c.get(), flush=True)
    elif stage == "normalize_shards":
        print(normalize_shards.remote())
    elif stage == "check_shards":
        print(check_shards.remote())
    elif stage == "train_text":
        print(train_text.remote(steps=steps, bs=bs or 32, through_decoder=through_decoder))
    elif stage == "train_decoder1":
        print(train_decoder1.remote(steps=steps, bs=bs or 16))
    elif stage == "train_decoder_gan10":
        print(train_decoder_gan10.remote(steps=steps, bs=bs or 8))
    elif stage == "train_decoder_gan3":
        print(train_decoder_gan3.remote(steps=steps, bs=bs or 8))
    elif stage == "train_vhead":
        print(train_vhead.remote(steps=steps, bs=bs or 16))
    elif stage == "train_vhead_gan":
        print(train_vhead_gan.remote(steps=steps, bs=bs or 8))
    elif stage == "export":
        print(export_onnx.remote())
    else:
        raise SystemExit(
            f"unknown stage {stage!r}; choose smoke|audit|build_prompts|gen_teacher|regen|"
            "train_text|train_decoder1|train_decoder_gan10|train_decoder_gan3|train_vhead|train_vhead_gan|export"
        )
