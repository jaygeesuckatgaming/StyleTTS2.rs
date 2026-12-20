//! StyleTTS2 model graphs.

pub mod albert;
pub mod diffusion;
pub mod hifigan;
pub mod lstm;
pub mod prosody;
pub mod style_encoder;
pub mod text_encoder;

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::model::albert::Albert;
use crate::model::diffusion::StyleTransformer1d;
use crate::model::hifigan::HifiGanDecoder;
use crate::model::prosody::ProsodyPredictor;
use crate::model::style_encoder::StyleEncoder;
use crate::model::text_encoder::TextEncoder;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, VarBuilder};
use std::path::Path;

pub struct StyleTts2Model {
    pub cfg: ModelConfig,
    pub text_encoder: TextEncoder,
    pub bert: Albert,
    pub bert_encoder: Linear,
    pub style_encoder: StyleEncoder,
    pub predictor_encoder: StyleEncoder,
    pub predictor: ProsodyPredictor,
    pub decoder: HifiGanDecoder,
    pub diffusion: StyleTransformer1d,
}

impl StyleTts2Model {
    /// Loads the converted safetensors checkpoint (see tools/convert_weights.py).
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let cfg = ModelConfig::libritts();
        if cfg.decoder.r#type != "hifigan" {
            return Err(Error::msg("only the hifigan decoder is implemented"));
        }
        let tensors = candle_core::safetensors::load(path, device)?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, device);

        let text_encoder = TextEncoder::load(vb.pp("text_encoder"))?;
        let bert = Albert::load(vb.pp("bert"))?;
        let bert_encoder =
            candle_nn::linear(cfg.plbert_hidden, cfg.hidden_dim, vb.pp("bert_encoder"))?;
        let style_encoder = StyleEncoder::load(vb.pp("style_encoder"))?;
        let predictor_encoder = StyleEncoder::load(vb.pp("predictor_encoder"))?;
        let predictor = ProsodyPredictor::load(
            vb.pp("predictor"),
            cfg.style_dim,
            cfg.hidden_dim,
            cfg.n_layer,
            cfg.max_dur,
            cfg.dropout,
        )?;
        let dilation_sizes: Vec<[usize; 3]> = cfg
            .decoder
            .resblock_dilation_sizes
            .iter()
            .map(|v| [v[0], v[1], v[2]])
            .collect();
        let decoder = HifiGanDecoder::load(
            vb.pp("decoder"),
            cfg.hidden_dim,
            cfg.style_dim,
            &cfg.decoder.upsample_rates,
            &cfg.decoder.upsample_kernel_sizes,
            cfg.decoder.upsample_initial_channel,
            &cfg.decoder.resblock_kernel_sizes,
            &dilation_sizes,
        )?;
        let diffusion = StyleTransformer1d::load(
            vb.pp("diffusion").pp("net"),
            cfg.style_dim * 2,
            cfg.style_dim * 2,
            cfg.plbert_hidden,
            &cfg.diffusion.transformer,
        )?;

        Ok(Self {
            cfg,
            text_encoder,
            bert,
            bert_encoder,
            style_encoder,
            predictor_encoder,
            predictor,
            decoder,
            diffusion,
        })
    }

    /// Computes the 256-dim reference style vector from normalised log-mel (80, T).
    pub fn compute_style_from_mel(
        &self,
        mel: Vec<f32>,
        frames: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let mel_t = Tensor::from_vec(mel, (1, 1, 80, frames), device)?;
        let style = self.style_encoder.forward(&mel_t)?;
        let pred = self.predictor_encoder.forward(&mel_t)?;
        Ok(Tensor::cat(&[&style, &pred], 1)?)
    }
}
