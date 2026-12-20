//! StyleTTS2 synthesis pipeline for the LibriTTS (multispeaker + reference voice)
//! checkpoint, matching `styletts2importable.py`.

use crate::audio;
use crate::error::Result;
use crate::model::diffusion::sample_style;
use crate::model::StyleTts2Model;
use crate::rng::NoiseProvider;
use candle_core::{DType, Device, Tensor};
use candle_nn::Module;
use std::path::Path;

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

/// Text -> 24 kHz mono waveform.
pub fn synthesize(
    model: &StyleTts2Model,
    text: &str,
    ref_style: &Tensor,
    opts: &SynthesizeOptions,
    noise: &mut dyn NoiseProvider,
) -> Result<Vec<f32>> {
    let tokens = styletts2_phonemize::text_to_ids(text)?;
    let out = forward(model, &tokens, ref_style, opts, noise)?;
    Ok(out.wav)
}
