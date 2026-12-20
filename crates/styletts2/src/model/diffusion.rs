//! Style diffusion: `StyleTransformer1d` + Karras schedule + ADPM2 sampler,
//! following `Modules/diffusion/modules.py` and `sampler.py`.

use crate::error::Result;
use crate::ops;
use crate::rng::NoiseProvider;
use candle_core::{DType, Result as CResult, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

/// AdaLayerNorm from diffusion/modules.py: F.layer_norm(x, (C,), eps) followed by
/// (1 + gamma) * x + beta with gamma/beta produced from a style vector.
pub struct AdaLayerNormDiff {
    fc: Linear,
    channels: usize,
    eps: f64,
}

impl AdaLayerNormDiff {
    fn load(vb: VarBuilder, style_dim: usize, channels: usize) -> CResult<Self> {
        Ok(Self {
            fc: candle_nn::linear(style_dim, channels * 2, vb.pp("fc"))?,
            channels,
            eps: 1e-5,
        })
    }

    /// x: (B, T, C); s: (B, style_dim). Returns (B, T, C).
    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let h = self.fc.forward(s)?; // (B, 2C)
        let (b, _) = h.dims2()?;
        let h = h.reshape((b, 2 * self.channels, 1))?;
        // chunk(gamma, beta) then transpose(1,-1) -> (B, 1, C)
        let gamma = h
            .narrow(1, 0, self.channels)?
            .transpose(1, 2)?
            .contiguous()?;
        let beta = h
            .narrow(1, self.channels, self.channels)?
            .transpose(1, 2)?
            .contiguous()?;
        ops::adalayer_norm_3d(x, &gamma, &beta, self.eps)
    }
}

pub struct DiffusionAttention {
    norm: AdaLayerNormDiff,
    norm_context: AdaLayerNormDiff,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl DiffusionAttention {
    fn load(
        vb: VarBuilder,
        features: usize,
        style_dim: usize,
        num_heads: usize,
        head_features: usize,
    ) -> CResult<Self> {
        let mid = head_features * num_heads;
        let norm = AdaLayerNormDiff::load(vb.pp("norm"), style_dim, features)?;
        let norm_context = AdaLayerNormDiff::load(vb.pp("norm_context"), style_dim, features)?;
        let to_q = candle_nn::linear_no_bias(features, mid, vb.pp("to_q"))?;
        let to_kv = candle_nn::linear_no_bias(features, mid * 2, vb.pp("to_kv"))?;
        let to_out = candle_nn::linear(mid, features, vb.pp("attention").pp("to_out"))?;
        Ok(Self {
            norm,
            norm_context,
            to_q,
            to_kv,
            to_out,
            num_heads,
            head_dim: head_features,
        })
    }

    /// x: (B, T, F); s: (B, style_dim). Self-attention with style AdaLN.
    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let (b, t, _) = x.dims3()?;
        let xn = self.norm.forward(x, s)?;
        let cn = self.norm_context.forward(x, s)?;
        let q = self.to_q.forward(&xn)?;
        let kv = self.to_kv.forward(&cn)?;
        let (k, v) = ops::chunk_last2(&kv)?;
        let split = |z: &Tensor| -> CResult<Tensor> {
            z.reshape((b, t, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split(&q)?;
        let k = split(&k)?;
        let v = split(&v)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let sim = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&sim)?;
        let out = probs.matmul(&v)?;
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, t, self.num_heads * self.head_dim))?;
        self.to_out.forward(&out)
    }
}

pub struct StyleTransformerBlock {
    attention: DiffusionAttention,
    ff0: Linear,
    ff2: Linear,
}

impl StyleTransformerBlock {
    fn load(
        vb: VarBuilder,
        features: usize,
        style_dim: usize,
        num_heads: usize,
        head_features: usize,
        multiplier: usize,
    ) -> CResult<Self> {
        let attention = DiffusionAttention::load(
            vb.pp("attention"),
            features,
            style_dim,
            num_heads,
            head_features,
        )?;
        let ff0 = candle_nn::linear(
            features,
            features * multiplier,
            vb.pp("feed_forward").pp("0"),
        )?;
        let ff2 = candle_nn::linear(
            features * multiplier,
            features,
            vb.pp("feed_forward").pp("2"),
        )?;
        Ok(Self {
            attention,
            ff0,
            ff2,
        })
    }

    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let x = (&self.attention.forward(x, s)? + x)?;
        let f = self.ff0.forward(&x)?;
        let f = ops::gelu_exact(&f)?;
        let f = self.ff2.forward(&f)?;
        &f + &x
    }
}

pub struct StyleTransformer1d {
    blocks: Vec<StyleTransformerBlock>,
    to_out_w: Tensor, // (256, 1024, 1)
    to_out_b: Tensor, // (256,)
    to_mapping_0: Linear,
    to_mapping_2: Linear,
    time_weights: Tensor, // (128,)
    to_time_1: Linear,
    to_features_0: Linear,
    fixed_embedding_w: Tensor, // (512, 768)
    context_mapping_features: usize,
}

impl StyleTransformer1d {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        context_features: usize,
        context_embedding_features: usize,
        cfg: &crate::config::DiffusionTransformerConfig,
    ) -> CResult<Self> {
        let features = channels + context_embedding_features;
        let mut blocks = Vec::new();
        for i in 0..cfg.num_layers {
            blocks.push(StyleTransformerBlock::load(
                vb.pp("blocks").pp(i.to_string()),
                features,
                context_features,
                cfg.num_heads,
                cfg.head_features,
                cfg.multiplier,
            )?);
        }
        let to_out_w = vb
            .pp("to_out")
            .pp("1")
            .get((channels, features, 1), "weight")?;
        let to_out_b = vb.pp("to_out").pp("1").get(channels, "bias")?;
        let to_mapping_0 = candle_nn::linear(features, features, vb.pp("to_mapping").pp("0"))?;
        let to_mapping_2 = candle_nn::linear(features, features, vb.pp("to_mapping").pp("2"))?;
        let time_weights = vb.pp("to_time").pp("0").pp("0").get(128, "weights")?;
        let to_time_1 = candle_nn::linear(257, features, vb.pp("to_time").pp("0").pp("1"))?;
        let to_features_0 =
            candle_nn::linear(context_features, features, vb.pp("to_features").pp("0"))?;
        let fixed_embedding_w = vb
            .pp("fixed_embedding")
            .pp("embedding")
            .get((512, context_embedding_features), "weight")?;
        Ok(Self {
            blocks,
            to_out_w,
            to_out_b,
            to_mapping_0,
            to_mapping_2,
            time_weights,
            to_time_1,
            to_features_0,
            fixed_embedding_w,
            context_mapping_features: features,
        })
    }

    fn fixed_embedding(&self, b: usize, t: usize, device: &candle_core::Device) -> CResult<Tensor> {
        let pos = Tensor::arange(0u32, t as u32, device)?;
        let idx = self.fixed_embedding_w.index_select(&pos, 0)?; // (T, 768)
        idx.unsqueeze(0)?
            .expand((b, t, idx.dims()[1]))?
            .contiguous()
    }

    fn time_embedding(&self, time: &Tensor) -> CResult<Tensor> {
        // time: (B,) scalar tensor of c_noise values
        let b = time.dims()[0];
        let x = time.reshape((b, 1))?;
        let freqs = x.broadcast_mul(&self.time_weights.reshape((1, 128))?)?;
        let freqs = (freqs * (2.0 * std::f64::consts::PI))?;
        let f = Tensor::cat(&[&freqs.sin()?, &freqs.cos()?], 1)?; // (B, 256)
        let f = Tensor::cat(&[&x, &f], 1)?; // (B, 257)
        let h = self.to_time_1.forward(&f)?; // (B, 1024)
        ops::gelu_exact(&h)
    }

    fn get_mapping(&self, time: &Tensor, features: &Tensor) -> CResult<Tensor> {
        let t = self.time_embedding(time)?;
        let f = ops::gelu_exact(&self.to_features_0.forward(features)?)?;
        let sum = (&t + &f)?;
        let m = self.to_mapping_0.forward(&sum)?;
        let m = ops::gelu_exact(&m)?;
        let m = self.to_mapping_2.forward(&m)?;
        ops::gelu_exact(&m)
    }

    fn run(
        &self,
        x: &Tensor,
        time: &Tensor,
        embedding: &Tensor,
        features: &Tensor,
    ) -> CResult<Tensor> {
        let (b, t_emb, _c) = embedding.dims3()?;
        let mapping = self.get_mapping(time, features)?; // (B, 1024)
        let x_exp = x.expand((b, t_emb, x.dims()[2]))?;
        let mut x = Tensor::cat(&[&x_exp, embedding], 2)?.contiguous()?; // (B, T, 1024)
        let mapping = mapping
            .unsqueeze(1)?
            .expand((b, t_emb, self.context_mapping_features))?;
        for block in &self.blocks {
            x = (&x + &mapping)?;
            x = block.forward(&x, features)?;
        }
        // mean over tokens, keep dim, then to_out Conv1d
        let x = x.mean_keepdim(1)?; // (B, 1, 1024)
        let xt = x.transpose(1, 2)?.contiguous()?; // (B, 1024, 1)
        let y = ops::conv1d(&xt, &self.to_out_w, Some(&self.to_out_b), 0, 1, 1, 1)?; // (B, 256, 1)
        y.transpose(1, 2)?.contiguous() // (B, 1, 256)
    }

    /// x: (B, 1, 256) or (B, T, 256); time: (B,); embedding: (B, T, 768); features: (B, 256).
    pub fn forward(
        &self,
        x: &Tensor,
        time: &Tensor,
        embedding: &Tensor,
        features: &Tensor,
        embedding_scale: f64,
    ) -> CResult<Tensor> {
        let (b, t_emb, _) = embedding.dims3()?;
        let device = x.device();
        let fixed = self.fixed_embedding(b, t_emb, device)?;
        if embedding_scale != 1.0 {
            let out = self.run(x, time, embedding, features)?;
            let out_masked = self.run(x, time, &fixed, features)?;
            // out_masked + (out - out_masked) * scale
            let diff = (&out - &out_masked)?;
            &out_masked + (&diff * embedding_scale)?
        } else {
            self.run(x, time, embedding, features)
        }
    }
}

pub fn karras_schedule(num_steps: usize, sigma_min: f64, sigma_max: f64, rho: f64) -> Vec<f64> {
    let rho_inv = 1.0 / rho;
    let mut sigmas: Vec<f64> = (0..num_steps)
        .map(|i| {
            let a = sigma_max.powf(rho_inv);
            let b = sigma_min.powf(rho_inv);
            (a + (i as f64 / (num_steps as f64 - 1.0)) * (b - a)).powf(rho)
        })
        .collect();
    sigmas.push(0.0);
    sigmas
}

/// KDiffusion.denoise_fn with the StyleTransformer1d network.
fn denoise_fn(
    net: &StyleTransformer1d,
    x_noisy: &Tensor,
    sigma: f64,
    sigma_data: f64,
    embedding: &Tensor,
    features: &Tensor,
    embedding_scale: f64,
) -> CResult<Tensor> {
    let sd2 = sigma_data * sigma_data;
    let s2 = sigma * sigma;
    let denom = (s2 + sd2).sqrt();
    let c_skip = sd2 / (s2 + sd2);
    let c_out = sigma * sigma_data / denom;
    let c_in = 1.0 / denom;
    let c_noise = sigma.ln() * 0.25;
    let b = x_noisy.dims()[0];
    let time = Tensor::full(c_noise as f32, (b,), x_noisy.device())?;
    let x_in = (x_noisy * c_in)?;
    let x_pred = net.forward(&x_in, &time, embedding, features, embedding_scale)?;
    let a = (x_pred * c_out)?;
    let bb = (x_noisy * c_skip)?;
    &a + &bb
}

/// Runs the ADPM2 sampler (rho=1) with a Karras schedule matching StyleTTS2's
/// `DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
/// sigma_schedule=KarrasSchedule(0.0001, 3.0, 9.0), clamp=False)`.
#[allow(clippy::too_many_arguments)]
pub fn sample_style(
    net: &StyleTransformer1d,
    noise: &Tensor,
    embedding: &Tensor,
    features: &Tensor,
    num_steps: usize,
    embedding_scale: f64,
    sigma_data: f64,
    noise_provider: &mut dyn NoiseProvider,
) -> Result<Tensor> {
    let sigmas = karras_schedule(num_steps, 0.0001, 3.0, 9.0);
    let (b, seq, c) = noise.dims3()?;
    let device = noise.device();
    let mut x = (noise * sigmas[0])?;
    let rho = 1.0f64;
    // Python: for i in range(num_steps - 1)
    for i in 0..(num_steps - 1) {
        let sigma = sigmas[i];
        let sigma_next = sigmas[i + 1];
        let sigma_up = (sigma_next * sigma_next * (sigma * sigma - sigma_next * sigma_next)
            / (sigma * sigma))
            .max(0.0)
            .sqrt();
        let sigma_down = (sigma_next * sigma_next - sigma_up * sigma_up)
            .max(0.0)
            .sqrt();
        let sigma_mid = ((sigma.powf(1.0 / rho) + sigma_down.powf(1.0 / rho)) / 2.0).powf(rho);

        let den = denoise_fn(
            net,
            &x,
            sigma,
            sigma_data,
            embedding,
            features,
            embedding_scale,
        )?;
        let d = ((&x - &den)? / sigma)?;
        let x_mid = (&x + (&d * (sigma_mid - sigma))?)?;
        let den_mid = denoise_fn(
            net,
            &x_mid,
            sigma_mid,
            sigma_data,
            embedding,
            features,
            embedding_scale,
        )?;
        let d_mid = ((&x_mid - &den_mid)? / sigma_mid)?;
        let x_next_base = (&x + (&d_mid * (sigma_down - sigma))?)?;
        let eps = noise_provider.standard_normal(&[b, seq, c], device)?;
        let noise_term = (&eps * sigma_up)?;
        x = (&x_next_base + &noise_term)?;
    }
    let _ = DType::F32;
    Ok(x)
}
