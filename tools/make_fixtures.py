#!/usr/bin/env python
"""Generate golden fixtures from the Python StyleTTS2 reference implementation.

Run with the Python environment that has torch, phonemizer, nltk, torchaudio,
librosa and munch installed, and with the StyleTTS2 repo checked out.

Outputs (under --out-dir, default crates/styletts2/tests/fixtures):
  phonemes.json          texts -> ipa, joined tokens, token ids
  parity.safetensors     intermediate tensors for the fixed test case
  parity.json            metadata: tokens, scripted RNG calls, hyperparameters
  ref_test.wav           deterministic synthetic reference voice (24 kHz mono)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Test inputs (shared with the Rust tests)
# ---------------------------------------------------------------------------
PHONEME_TEXTS = [
    "Hello world.",
    "Hello, world! How are you?",
    "StyleTTS 2 is a text-to-speech model.",
    "It costs 3.50 dollars, or 42 dollars.",
    "I can't believe it's 2026!",
    'She said "yes" and left...',
    "Dr. Smith went to Washington, D.C. today.",
    "The quick brown fox jumps over the lazy dog.",
    "A-hyphenated-word and email@test.com.",
    "Numbers: 0, 1, 2, 3, 17, 100, 1234, 2026.",
    "Wait... what? Really?!",
    "e.g. fruits, vegetables; and grains: rice, wheat, oats.",
    "He said: \"Don't go!\" and she replied: \"I won't.\"",
    "(parentheses) [brackets] {braces} <angles>",
    "The year 1999 was a great year; 2000 too.",
    "OK? Yes! No... maybe.",
    "Phonemes like /ʃ/, /ʒ/, /θ/, /ð/ are tricky.",
    "Measurements: 1,000 and 3,000.",
    "An ellipsis... and an em dash — right there.",
    "Mr. O'Neil's cat isn't very friendly, is it?",
    "Let's test hyphens-in-words and under_scores.",
    "Repeat after me: A B C D E F G.",
    "What's the time? It's 7:45, isn't it?",
    "Welcome to the voice assistant. How can I help you today?",
]

PARITY_TEXT = "Hello, world! This is a test."
PARITY_SEED = 42
DIFFUSION_STEPS = 10
EMBEDDING_SCALE = 1.0
ALPHA = 0.05
BETA = 0.7


def make_synthetic_wav(path: Path) -> None:
    """Deterministic 1.2 s 24 kHz mono 16-bit tone mixture used for style parity."""
    sr = 24000
    n = int(1.2 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # amplitude envelope: silence at start/end so trim(top_db=30) exercises trimming
    env = np.clip(np.minimum(t / 0.05, (1.2 - t) / 0.05), 0.0, 1.0)
    sig = (
        0.35 * np.sin(2 * np.pi * 180.0 * t)
        + 0.25 * np.sin(2 * np.pi * 360.0 * t + 0.3)
        + 0.15 * np.sin(2 * np.pi * 720.0 * t + 0.7)
        + 0.10 * np.sin(2 * np.pi * 1440.0 * t * (1 + 0.01 * np.sin(2 * np.pi * 4.0 * t)))
    ) * env
    pcm = np.clip(sig * 0.6, -1.0, 1.0)
    pcm16 = np.round(pcm * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--styletts2-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.chdir(args.styletts2_dir)
    sys.path.insert(0, str(args.styletts2_dir))

    import torch

    import styletts2importable as ref

    from nltk.tokenize import word_tokenize

    torch.manual_seed(0)
    # Fixtures are produced on CPU so they can be compared against the Rust
    # CPU implementation without GPU/CPU floating-point drift.
    device = "cpu"
    for _k in list(ref.model.keys()):
        ref.model[_k].to(device)
    ref.device = device
    print("device:", device)

    # ------------------------------------------------------------------
    # 1. Phonemizer + tokenizer fixtures
    # ------------------------------------------------------------------
    g = ref.global_phonemizer
    cleaner = ref.textclenaer
    phon = []
    for text in PHONEME_TEXTS:
        # Mirrors styletts2importable.inference
        ps = g.phonemize([text.strip()])[0]
        toks = word_tokenize(ps)
        joined = " ".join(toks)
        ids = cleaner(joined)
        ids.insert(0, 0)
        phon.append({"text": text, "ipa": ps, "joined": joined, "ids": ids})
    (out_dir / "phonemes.json").write_text(json.dumps(phon, ensure_ascii=False, indent=1), encoding="utf-8")
    print("phonemes:", len(phon))

    # ------------------------------------------------------------------
    # 2. Reference voice style fixture (24 kHz wav -> mel -> ref_s)
    # ------------------------------------------------------------------
    wav_path = out_dir / "ref_test.wav"
    make_synthetic_wav(wav_path)

    wave, sr = ref.librosa.load(str(wav_path), sr=24000)
    audio, _index = ref.librosa.effects.trim(wave, top_db=30)
    mel_tensor = ref.preprocess(audio).to(device)
    with torch.no_grad():
        style_only = ref.model.style_encoder(mel_tensor.unsqueeze(1))
        pred_only = ref.model.predictor_encoder(mel_tensor.unsqueeze(1))
        ref_s = torch.cat([style_only, pred_only], dim=1)

    # ------------------------------------------------------------------
    # 3. Inference intermediates with scripted RNG
    # ------------------------------------------------------------------
    rng_calls: list[dict] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234)

    orig_rand = torch.rand
    orig_randn_like = torch.randn_like

    def scripted_rand(*shape, **kwargs):
        # Only intercept calls that match the decoder / sampler shapes when enabled.
        t = orig_rand(*shape, generator=gen, **kwargs).to(kwargs.get("device", "cpu"))
        return t

    def scripted_randn_like(tensor, **kwargs):
        t = torch.randn(tensor.shape, generator=gen, dtype=tensor.dtype).to(tensor.device)
        rng_calls.append({"op": "randn_like", "shape": list(tensor.shape), "data": t.flatten().tolist()})
        return t

    def run(text: str, noise: torch.Tensor):
        rng_calls.clear()
        ps = g.phonemize([text.strip()])[0]
        toks = word_tokenize(ps)
        joined = " ".join(toks)
        ids = cleaner(joined)
        ids.insert(0, 0)
        tokens = torch.LongTensor(ids).to(device).unsqueeze(0)
        with torch.no_grad():
            input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
            text_mask = ref.length_to_mask(input_lengths).to(device)

            t_en = ref.model.text_encoder(tokens, input_lengths, text_mask)
            bert_dur = ref.model.bert(tokens, attention_mask=(~text_mask).int())
            d_en = ref.model.bert_encoder(bert_dur).transpose(-1, -2)

            # sampler: patch torch.randn_like so each stochastic step is recorded
            orig = torch.randn_like

            def logged_randn_like(tensor, **kw):
                t = torch.randn(tensor.shape, generator=gen, dtype=tensor.dtype).to(tensor.device)
                rng_calls.append({
                    "op": "randn_like", "shape": list(tensor.shape),
                    "data": t.flatten().tolist(),
                })
                return t

            torch.randn_like = logged_randn_like
            try:
                s_pred = ref.sampler(
                    noise=noise.to(device),
                    embedding=bert_dur,
                    embedding_scale=EMBEDDING_SCALE,
                    features=ref_s,
                    num_steps=DIFFUSION_STEPS,
                ).squeeze(1)
            finally:
                torch.randn_like = orig

            s = s_pred[:, 128:]
            refv = s_pred[:, :128]
            refv = ALPHA * refv + (1 - ALPHA) * ref_s[:, :128]
            s = BETA * s + (1 - BETA) * ref_s[:, 128:]

            d = ref.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            x, _ = ref.model.predictor.lstm(d)
            duration = ref.model.predictor.duration_proj(x)
            duration = torch.sigmoid(duration).sum(axis=-1)
            pred_dur = torch.round(duration.squeeze()).clamp(min=1)

            pred_aln_trg = torch.zeros(input_lengths.item(), int(pred_dur.sum().item()))
            c_frame = 0
            for i in range(pred_aln_trg.size(0)):
                pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].item())] = 1
                c_frame += int(pred_dur[i].item())

            en = d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device)
            # hifigan decoder: shifted prosody
            en_shift = torch.zeros_like(en)
            en_shift[:, :, 0] = en[:, :, 0]
            en_shift[:, :, 1:] = en[:, :, 0:-1]
            en = en_shift

            F0_pred, N_pred = ref.model.predictor.F0Ntrain(en, s)

            asr = t_en @ pred_aln_trg.unsqueeze(0).to(device)
            asr_shift = torch.zeros_like(asr)
            asr_shift[:, :, 0] = asr[:, :, 0]
            asr_shift[:, :, 1:] = asr[:, :, 0:-1]
            asr = asr_shift

            # decoder RNG: patch torch.rand + torch.randn_like used in hifigan
            import Modules.hifigan as hifigan_mod

            orig_torch_rand = torch.rand

            def logged_rand(*shape, **kw):
                # hifigan calls torch.rand(batch, dim)
                t = orig_rand(*shape, generator=gen, **kw)
                rng_calls.append({
                    "op": "rand", "shape": list(t.shape), "data": t.flatten().tolist(),
                })
                return t

            old_tl = hifigan_mod.torch.randn_like
            old_r = hifigan_mod.torch.rand
            hifigan_mod.torch.randn_like = logged_randn_like
            hifigan_mod.torch.rand = logged_rand
            try:
                out = ref.model.decoder(asr, F0_pred, N_pred, refv.squeeze().unsqueeze(0))
            finally:
                hifigan_mod.torch.randn_like = old_tl
                hifigan_mod.torch.rand = old_r

            wav = out.squeeze().cpu().numpy()[..., :-50]

        return {
            "tokens": ids,
            "t_en": t_en.cpu(),
            "bert_dur": bert_dur.cpu(),
            "d_en": d_en.cpu(),
            "s_pred": s_pred.cpu(),
            "refv": refv.cpu(),
            "s": s.cpu(),
            "d": d.cpu(),
            "pred_dur": pred_dur.cpu(),
            "en": en.cpu(),
            "F0_pred": F0_pred.cpu(),
            "N_pred": N_pred.cpu(),
            "asr": asr.cpu(),
            "out_trimmed": torch.from_numpy(np.ascontiguousarray(wav)),
            "rng_calls": list(rng_calls),
        }

    noise_gen = torch.Generator(device="cpu")
    noise_gen.manual_seed(PARITY_SEED)
    noise = torch.randn((1, 1, 256), generator=noise_gen)

    res = run(PARITY_TEXT, noise)

    from safetensors.torch import save_file

    rng_meta = []
    tensors_extra = {}
    for i, c in enumerate(res["rng_calls"]):
        name = f"rng_{i}"
        tensors_extra[name] = torch.tensor(c["data"], dtype=torch.float32).reshape(c["shape"])
        rng_meta.append({"op": c["op"], "shape": c["shape"], "tensor": name})

    tensors = {
        "noise": noise.reshape(1, 256).contiguous(),
        "mel": mel_tensor.contiguous(),
        "ref_style_encoder": style_only.cpu().contiguous(),
        "ref_predictor_encoder": pred_only.cpu().contiguous(),
        "ref_s": ref_s.cpu().contiguous(),
        "t_en": res["t_en"].contiguous(),
        "bert_dur": res["bert_dur"].contiguous(),
        "d_en": res["d_en"].contiguous(),
        "s_pred": res["s_pred"].contiguous(),
        "refv": res["refv"].contiguous(),
        "s": res["s"].contiguous(),
        "d": res["d"].contiguous(),
        "pred_dur": res["pred_dur"].float().contiguous(),
        "en": res["en"].contiguous(),
        "F0_pred": res["F0_pred"].contiguous(),
        "N_pred": res["N_pred"].contiguous(),
        "asr": res["asr"].contiguous(),
        "out_trimmed": res["out_trimmed"].contiguous(),
    }
    tensors.update(tensors_extra)
    save_file(tensors, str(out_dir / "parity.safetensors"))

    meta = {
        "text": PARITY_TEXT,
        "tokens": res["tokens"],
        "diffusion_steps": DIFFUSION_STEPS,
        "embedding_scale": EMBEDDING_SCALE,
        "alpha": ALPHA,
        "beta": BETA,
        "parity_seed": PARITY_SEED,
        "rng_calls": rng_meta,
        "shapes": {k: list(v.shape) for k, v in tensors.items() if not k.startswith("rng_")},
    }
    (out_dir / "parity.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("parity fixture written; rng calls:", [(c["op"], c["shape"]) for c in rng_meta])
    print("out samples:", tensors["out_trimmed"].shape)


if __name__ == "__main__":
    main()
