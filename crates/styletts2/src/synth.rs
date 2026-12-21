//! StyleTTS2 synthesis pipeline for the LibriTTS (multispeaker + reference voice)
//! checkpoint, matching `styletts2importable.py`.

use crate::audio;
use crate::error::{Error, Result};
use crate::model::diffusion::sample_style;
use crate::model::StyleTts2Model;
use crate::rng::NoiseProvider;
use candle_core::{DType, Device, Tensor};
use candle_nn::Module;
use std::path::Path;

/// PL-BERT's fixed positional embedding table has 512 entries, so a single
/// forward pass cannot exceed this many tokens (the Python reference has the
/// same limit and works around it by splitting text into sentence chunks).
pub const MAX_TEXT_TOKENS: usize = 512;

/// Maximum token count per chunk when long text is split automatically.
pub const CHUNK_TEXT_TOKENS: usize = 500;

#[derive(Debug, Clone)]
pub struct SynthesizeOptions {
    pub diffusion_steps: usize,
    pub embedding_scale: f64,
    pub alpha: f64,
    pub beta: f64,
    pub trim_end: usize,
}

impl Default for SynthesizeOptions {
    fn default() -> Self {
        // Matches Gem-System-v2/tts/StyleTTS2/settings.ini
        Self {
            diffusion_steps: 10,
            embedding_scale: 1.0,
            alpha: 0.05,
            beta: 0.7,
            trim_end: 50,
        }
    }
}

pub struct ForwardOutputs {
    pub tokens: Vec<u32>,
    pub t_en: Tensor,
    pub bert_dur: Tensor,
    pub d_en: Tensor,
    pub s_pred: Tensor,
    pub refv: Tensor,
    pub s: Tensor,
    pub d: Tensor,
    pub pred_dur: Vec<usize>,
    pub en: Tensor,
    pub f0_pred: Tensor,
    pub n_pred: Tensor,
    pub asr: Tensor,
    pub wav: Vec<f32>,
}

/// Computes the reference voice style vector (1, 256) from a wav file.
pub fn compute_style(model: &StyleTts2Model, wav_path: &Path, device: &Device) -> Result<Tensor> {
    let (mel, frames) = audio::reference_mel(wav_path)?;
    model.compute_style_from_mel(mel, frames, device)
}

fn shift_right_time(x: &Tensor) -> Result<Tensor> {
    // out[..., 1:] = x[..., :-1]; out[..., 0] = x[..., 0]
    let t = x.dims()[2];
    if t <= 1 {
        return Ok(x.clone());
    }
    let first = x.narrow(2, 0, 1)?;
    let rest = x.narrow(2, 0, t - 1)?;
    Ok(Tensor::cat(&[&first, &rest], 2)?.contiguous()?)
}

/// Runs the full forward pass, exposing every intermediate for parity tests.
pub fn forward(
    model: &StyleTts2Model,
    tokens: &[u32],
    ref_style: &Tensor,
    opts: &SynthesizeOptions,
    noise: &mut dyn NoiseProvider,
) -> Result<ForwardOutputs> {
    let device = ref_style.device();
    let seq = tokens.len();
    if seq == 0 {
        return Err(Error::msg(
            "no phoneme tokens (empty text after phonemization)",
        ));
    }
    if seq > MAX_TEXT_TOKENS {
        return Err(Error::msg(format!(
            "text has {seq} tokens but a single forward pass supports at most {MAX_TEXT_TOKENS}; use synthesize_long / split the text into sentences"
        )));
    }
    let tokens_t = Tensor::from_vec(tokens.to_vec(), (1, seq), device)?;

    let t_en = model.text_encoder.forward(&tokens_t)?; // (1, 512, T)
    let bert_dur = model.bert.forward(&tokens_t)?; // (1, T, 768)
    let d_en = model
        .bert_encoder
        .forward(&bert_dur)?
        .transpose(1, 2)?
        .contiguous()?; // (1, 512, T)

    // Style diffusion: initial noise (1, 1, 256)
    let init_noise = noise.standard_normal(&[1, 1, 256], device)?;
    let s_pred = sample_style(
        &model.diffusion,
        &init_noise,
        &bert_dur,
        ref_style,
        opts.diffusion_steps,
        opts.embedding_scale,
        model.cfg.diffusion.sigma_data,
        noise,
    )?
    .squeeze(1)?; // (1, 256)

    let s_raw = s_pred.narrow(1, 128, 128)?;
    let ref_raw = s_pred.narrow(1, 0, 128)?;
    let ref_s_ref = ref_style.narrow(1, 0, 128)?;
    let s_ref_style = ref_style.narrow(1, 128, 128)?;
    let refv = ((&ref_raw * opts.alpha)? + (&ref_s_ref * (1.0 - opts.alpha))?)?;
    let s = ((&s_raw * opts.beta)? + (&s_ref_style * (1.0 - opts.beta))?)?;

    let d = model.predictor.encode_text(&d_en, &s)?; // (1, T, 640)
    let pred_dur = model.predictor.predict_duration(&d)?;
    let total_frames: usize = pred_dur.iter().sum();

    // alignment matrix (T, F) -> (1, T, F) on device
    let mut aln_data = vec![0f32; seq * total_frames];
    let mut cur = 0usize;
    for (i, &dur) in pred_dur.iter().enumerate() {
        for j in cur..(cur + dur).min(total_frames) {
            aln_data[i * total_frames + j] = 1.0;
        }
        cur += dur;
    }
    let aln = Tensor::from_vec(aln_data, (1, seq, total_frames), device)?;

    let d_t = d.transpose(1, 2)?.contiguous()?; // (1, 640, T)
    let mut en = d_t.matmul(&aln)?; // (1, 640, F)
    en = shift_right_time(&en)?; // hifigan decoder shift
    let (f0_pred, n_pred) = model.predictor.f0n_train(&en, &s)?; // (1, 2F)

    let mut asr = t_en.matmul(&aln)?; // (1, 512, F)
    asr = shift_right_time(&asr)?;

    let out = model
        .decoder
        .forward(&asr, &f0_pred, &n_pred, &refv, noise)?; // (1, 1, L)
    let out = out.squeeze(0)?.squeeze(0)?; // (L,)
    let total = out.dims1()?;
    let keep = total.saturating_sub(opts.trim_end);
    let wav = out
        .narrow(0, 0, keep)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;

    Ok(ForwardOutputs {
        tokens: tokens.to_vec(),
        t_en,
        bert_dur,
        d_en,
        s_pred,
        refv,
        s,
        d,
        pred_dur,
        en,
        f0_pred,
        n_pred,
        asr,
        wav,
    })
}

/// Splits text into sentence-like chunks (similar in spirit to `txtsplit` used
/// by `watcher.py`), keeping each chunk within `max_tokens` StyleTTS2 tokens.
/// Very long sentences are greedily split on whitespace when necessary.
pub fn split_text_chunks(text: &str, max_tokens: usize) -> Result<Vec<String>> {
    let sentences = split_sentences(text);
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for sentence in sentences {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let candidate = if current.is_empty() {
            sentence.to_string()
        } else {
            format!("{current} {sentence}")
        };
        if styletts2_phonemize::text_to_ids(&candidate)?.len() <= max_tokens {
            current = candidate;
            continue;
        }
        if !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
        }
        if styletts2_phonemize::text_to_ids(sentence)?.len() <= max_tokens {
            current = sentence.to_string();
            continue;
        }
        // Single sentence longer than the limit: greedily split on words.
        let mut piece = String::new();
        for word in sentence.split_whitespace() {
            let candidate = if piece.is_empty() {
                word.to_string()
            } else {
                format!("{piece} {word}")
            };
            if styletts2_phonemize::text_to_ids(&candidate)?.len() <= max_tokens {
                piece = candidate;
            } else {
                if !piece.is_empty() {
                    chunks.push(std::mem::take(&mut piece));
                }
                if styletts2_phonemize::text_to_ids(word)?.len() > max_tokens {
                    return Err(Error::msg(format!(
                        "a single word ({word:?}) phonemizes to more than {max_tokens} tokens"
                    )));
                }
                piece = word.to_string();
            }
        }
        if !piece.is_empty() {
            current = piece;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    Ok(chunks)
}

/// Splits into sentence-like units, preserving punctuation. Avoids splitting
/// decimal numbers and common abbreviations.
fn split_sentences(text: &str) -> Vec<String> {
    const ABBREVIATIONS: &[&str] = &[
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "co", "fig",
        "no", "vol", "capt", "col", "gen", "lt", "sgt", "rev", "hon", "e.g", "i.e", "u.s", "u.k",
        "a.m", "p.m",
    ];
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let flush = |start: usize, end: usize, out: &mut Vec<String>| {
        let s: String = chars[start..end].iter().collect();
        let s = s.trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            flush(start, i, &mut out);
            start = i + 1;
            i += 1;
            continue;
        }
        if !matches!(c, '.' | '!' | '?' | '…') {
            i += 1;
            continue;
        }
        // Consume a run of terminal punctuation plus trailing closing quotes.
        let run_start = i;
        while i < chars.len() && matches!(chars[i], '.' | '!' | '?' | '…') {
            i += 1;
        }
        while i < chars.len() && matches!(chars[i], '"' | '\'' | ')' | ']' | '”' | '’') {
            i += 1;
        }
        let at_end = i >= chars.len();
        let followed_by_space = at_end || chars[i].is_whitespace();
        if !followed_by_space {
            continue;
        }
        // Do not split "3.14"; decimal points are between digits.
        let is_single_period = i == run_start + 1 && chars[run_start] == '.';
        if is_single_period {
            let prev_digit = run_start > 0 && chars[run_start - 1].is_ascii_digit();
            let next_digit = i < chars.len() && chars[i].is_ascii_digit();
            if prev_digit && next_digit {
                continue;
            }
            // Abbreviation check: look at the word preceding the period.
            let mut w = run_start;
            while w > start && (chars[w - 1].is_alphanumeric() || chars[w - 1] == '.') {
                w -= 1;
            }
            let word: String = chars[w..run_start]
                .iter()
                .collect::<String>()
                .to_lowercase();
            if ABBREVIATIONS.contains(&word.as_str()) || word.chars().count() == 1 {
                continue;
            }
        }
        flush(start, i, &mut out);
        start = i;
    }
    flush(start, chars.len(), &mut out);
    out
}

/// Text -> 24 kHz mono waveform. Long text is split into sentence chunks
/// (each within `CHUNK_TEXT_TOKENS`) and the audio chunks are concatenated,
/// mirroring `watcher.py`'s `txtsplit` + per-chunk `inference()` loop.
pub fn synthesize(
    model: &StyleTts2Model,
    text: &str,
    ref_style: &Tensor,
    opts: &SynthesizeOptions,
    noise: &mut dyn NoiseProvider,
) -> Result<Vec<f32>> {
    synthesize_long(model, text, ref_style, opts, noise)
}

/// Synthesizes text chunk by chunk and invokes `on_chunk` as soon as each
/// chunk's waveform is ready. This lets callers start playback (or stream
/// over HTTP) before the whole text has been synthesized. The waveform is
/// identical to [`synthesize_long`] when chunk sizes match.
pub fn synthesize_stream<F>(
    model: &StyleTts2Model,
    text: &str,
    ref_style: &Tensor,
    opts: &SynthesizeOptions,
    noise: &mut dyn NoiseProvider,
    max_chunk_tokens: usize,
    mut on_chunk: F,
) -> Result<()>
where
    F: FnMut(&[f32]) -> Result<()>,
{
    let max_tokens = max_chunk_tokens.max(1);
    let chunks = split_text_chunks(text, max_tokens)?;
    if chunks.is_empty() {
        return Err(Error::msg("text is empty"));
    }
    for chunk in &chunks {
        let tokens = styletts2_phonemize::text_to_ids(chunk)?;
        let out = forward(model, &tokens, ref_style, opts, noise)?;
        on_chunk(&out.wav)?;
    }
    Ok(())
}

/// Like [`synthesize`], with an explicit maximum tokens per chunk.
pub fn synthesize_long(
    model: &StyleTts2Model,
    text: &str,
    ref_style: &Tensor,
    opts: &SynthesizeOptions,
    noise: &mut dyn NoiseProvider,
) -> Result<Vec<f32>> {
    let chunks = split_text_chunks(text, CHUNK_TEXT_TOKENS)?;
    if chunks.is_empty() {
        return Err(Error::msg("text is empty"));
    }
    let mut wav: Vec<f32> = Vec::new();
    for chunk in &chunks {
        let tokens = styletts2_phonemize::text_to_ids(chunk)?;
        let out = forward(model, &tokens, ref_style, opts, noise)?;
        wav.extend_from_slice(&out.wav);
    }
    Ok(wav)
}
