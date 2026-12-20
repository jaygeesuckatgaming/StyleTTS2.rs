//! ProsodyPredictor and its building blocks from StyleTTS2 `models.py`.

use crate::model::lstm::Lstm;
use crate::ops;
use candle_core::{Result as CResult, Tensor};
use candle_nn::{ops as nn_ops, Linear, Module, VarBuilder};

/// `AdaIN1d` from models.py (InstanceNorm1d(affine=False) + style-conditioned affine).
pub struct AdaIN1d {
    fc: Linear,
    features: usize,
}

impl AdaIN1d {
    fn load(vb: VarBuilder, style_dim: usize, features: usize) -> CResult<Self> {
        let fc = candle_nn::linear(style_dim, features * 2, vb.pp("fc"))?;
        Ok(Self { fc, features })
    }

    /// x: (B, C, T); s: (B, style_dim). Returns (B, C, T).
    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let h = self.fc.forward(s)?; // (B, 2C)
        let (b, _) = h.dims2()?;
        let h = h.reshape((b, 2 * self.features, 1))?;
        let gamma = h.narrow(1, 0, self.features)?;
        let beta = h.narrow(1, self.features, self.features)?;
        let norm = ops::instance_norm1d(x, ops::LN_EPS)?;
        let scaled = norm.broadcast_mul(&(&gamma + 1.0)?)?;
        scaled.broadcast_add(&beta)
    }
}

/// `AdainResBlk1d` from models.py (used in ProsodyPredictor F0/N stacks).
pub struct AdainResBlk1d {
    conv1: (Tensor, Tensor), // weight (out, in, 3), bias
    conv2: (Tensor, Tensor), // weight (out, out, 3), bias
    norm1: AdaIN1d,
    norm2: AdaIN1d,
    conv1x1: Option<Tensor>,        // (out, in, 1) no bias
    pool: Option<(Tensor, Tensor)>, // depthwise ConvTranspose1d (in, 1, 3) + bias
    upsample: bool,
}

impl AdainResBlk1d {
    fn load(
        vb: VarBuilder,
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
    ) -> CResult<Self> {
        let conv1 = (
            vb.pp("conv1").get((dim_out, dim_in, 3), "weight")?,
            vb.pp("conv1").get(dim_out, "bias")?,
        );
        let conv2 = (
            vb.pp("conv2").get((dim_out, dim_out, 3), "weight")?,
            vb.pp("conv2").get(dim_out, "bias")?,
        );
        let norm1 = AdaIN1d::load(vb.pp("norm1"), style_dim, dim_in)?;
        let norm2 = AdaIN1d::load(vb.pp("norm2"), style_dim, dim_out)?;
        let conv1x1 = if dim_in != dim_out {
            Some(vb.pp("conv1x1").get((dim_out, dim_in, 1), "weight")?)
        } else {
            None
        };
        let pool = if upsample {
            let pvb = vb.pp("pool");
            Some((pvb.get((dim_in, 1, 3), "weight")?, pvb.get(dim_in, "bias")?))
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            norm1,
            norm2,
            conv1x1,
            pool,
            upsample,
        })
    }

    fn residual(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let mut h = self.norm1.forward(x, s)?;
        h = nn_ops::leaky_relu(&h, 0.2)?;
        if let Some((w, b)) = &self.pool {
            h = ops::conv_transpose1d(&h, w, Some(b), 1, 1, 2, 1, h.dims()[1])?;
        }
        h = ops::conv1d(&h, &self.conv1.0, Some(&self.conv1.1), 1, 1, 1, 1)?;
        h = self.norm2.forward(&h, s)?;
        h = nn_ops::leaky_relu(&h, 0.2)?;
        ops::conv1d(&h, &self.conv2.0, Some(&self.conv2.1), 1, 1, 1, 1)
    }

    fn shortcut(&self, x: &Tensor) -> CResult<Tensor> {
        let mut h = if self.upsample {
            ops::upsample_nearest1d(x, 2)?
        } else {
            x.clone()
        };
        if let Some(w) = &self.conv1x1 {
            h = ops::conv1d(&h, w, None, 0, 1, 1, 1)?;
        }
        Ok(h)
    }

    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let r = self.residual(x, s)?;
        let sc = self.shortcut(x)?;
        let out = (&r + &sc)?;
        out.affine(1.0 / 2.0f64.sqrt(), 0.0)
    }

    pub(crate) fn load_pub(
        vb: VarBuilder,
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
    ) -> CResult<Self> {
        Self::load(vb, dim_in, dim_out, style_dim, upsample)
    }

    pub(crate) fn forward_pub(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        self.forward(x, s)
    }

    pub(crate) fn is_upsample(&self) -> bool {
        self.upsample
    }
}

/// `AdaLayerNorm` from models.py (StyleTTS2 prosody DurationEncoder).
pub struct AdaNorm {
    fc: Linear,
    channels: usize,
    eps: f64,
}

impl AdaNorm {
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
        let gamma = h.narrow(1, 0, self.channels)?.unsqueeze(1)?; // (B, 1, C)
        let beta = h.narrow(1, self.channels, self.channels)?.unsqueeze(1)?;
        ops::adalayer_norm_3d(x, &gamma, &beta, self.eps)
    }
}

pub struct DurationEncoder {
    layers: Vec<DurationLayer>,
}

enum DurationLayer {
    Lstm(Lstm),
    Norm(AdaNorm),
}

impl DurationEncoder {
    fn load(vb: VarBuilder, style_dim: usize, d_model: usize, nlayers: usize) -> CResult<Self> {
        let mut layers = Vec::new();
        for i in 0..nlayers {
            let vb_lstm = vb.pp("lstms").pp((2 * i).to_string());
            let lstm = Lstm::load(vb_lstm, d_model + style_dim, d_model / 2, true)?;
            layers.push(DurationLayer::Lstm(lstm));
            let vb_norm = vb.pp("lstms").pp((2 * i + 1).to_string());
            let norm = AdaNorm::load(vb_norm, style_dim, d_model)?;
            layers.push(DurationLayer::Norm(norm));
        }
        Ok(Self { layers })
    }

    /// d_en: (B, 512, T) (the 512-dim text features after bert_encoder)
    /// OR d_en channels must match d_model. `s`: (B, style_dim).
    /// Returns (B, T, 640) (d_model + style_dim).
    fn forward(&self, x_ch_first: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let (b, _c, t) = x_ch_first.dims3()?;
        let device = x_ch_first.device();
        let mut x = x_ch_first.transpose(1, 2)?.contiguous()?; // (B, T, 512)
        let s_full = s.unsqueeze(1)?.expand((b, t, s.dims()[1]))?.contiguous()?;
        x = Tensor::cat(&[&x, &s_full], 2)?.contiguous()?; // (B, T, 640)
                                                           // mask (all valid tokens) applied as zeroing; nothing to do
        let _ = device;
        for layer in &self.layers {
            match layer {
                DurationLayer::Lstm(lstm) => {
                    x = lstm.forward(&x)?; // (B, T, 512)
                }
                DurationLayer::Norm(norm) => {
                    x = norm.forward(&x, s)?; // (B, T, 512)
                    x = Tensor::cat(&[&x, &s_full], 2)?.contiguous()?; // (B, T, 640)
                }
            }
        }
        Ok(x) // (B, T, 640)
    }
}

pub struct ProsodyPredictor {
    text_encoder: DurationEncoder,
    lstm: Lstm,
    duration_proj: Linear,
    shared: Lstm,
    f0: Vec<AdainResBlk1d>,
    n: Vec<AdainResBlk1d>,
    f0_proj: (Tensor, Tensor),
    n_proj: (Tensor, Tensor),
    style_dim: usize,
    d_hid: usize,
}

impl ProsodyPredictor {
    pub fn load(
        vb: VarBuilder,
        style_dim: usize,
        d_hid: usize,
        nlayers: usize,
        max_dur: usize,
        dropout: f64,
    ) -> CResult<Self> {
        let _ = dropout;
        let text_encoder = DurationEncoder::load(vb.pp("text_encoder"), style_dim, d_hid, nlayers)?;
        let lstm = Lstm::load(vb.pp("lstm"), d_hid + style_dim, d_hid / 2, true)?;
        let duration_proj =
            candle_nn::linear(d_hid, max_dur, vb.pp("duration_proj").pp("linear_layer"))?;
        let shared = Lstm::load(vb.pp("shared"), d_hid + style_dim, d_hid / 2, true)?;
        let mut f0 = Vec::new();
        let mut n = Vec::new();
        for (i, (din, dout, up)) in [
            (d_hid, d_hid, false),
            (d_hid, d_hid / 2, true),
            (d_hid / 2, d_hid / 2, false),
        ]
        .into_iter()
        .enumerate()
        {
            f0.push(AdainResBlk1d::load(
                vb.pp("F0").pp(i.to_string()),
                din,
                dout,
                style_dim,
                up,
            )?);
            n.push(AdainResBlk1d::load(
                vb.pp("N").pp(i.to_string()),
                din,
                dout,
                style_dim,
                up,
            )?);
        }
        let f0_proj = (
            vb.pp("F0_proj").get((1, d_hid / 2, 1), "weight")?,
            vb.pp("F0_proj").get(1, "bias")?,
        );
        let n_proj = (
            vb.pp("N_proj").get((1, d_hid / 2, 1), "weight")?,
            vb.pp("N_proj").get(1, "bias")?,
        );
        Ok(Self {
            text_encoder,
            lstm,
            duration_proj,
            shared,
            f0,
            n,
            f0_proj,
            n_proj,
            style_dim,
            d_hid,
        })
    }

    /// d_en: (B, 512, T); s: (B, 128). Returns d: (B, T, 640).
    pub fn encode_text(&self, d_en: &Tensor, s: &Tensor) -> CResult<Tensor> {
        self.text_encoder.forward(d_en, s)
    }

    /// d: (B, T, 640). Returns predicted duration per token in frames (>= 1).
    pub fn predict_duration(&self, d: &Tensor) -> CResult<Vec<usize>> {
        let x = self.lstm.forward(d)?; // (B, T, 512)
        let logits = self.duration_proj.forward(&x)?; // (B, T, max_dur)
        let probs = nn_ops::sigmoid(&logits)?;
        let last = probs.rank() - 1;
        let dur = probs.sum_keepdim(last)?.squeeze(last)?; // (B, T)
        let dur = dur.to_device(&candle_core::Device::Cpu)?;
        let rows = dur.to_vec2::<f32>()?;
        let mut out = Vec::with_capacity(rows[0].len());
        // StyleTTS2 inference works on batch size 1
        for &v in &rows[0] {
            let rounded = (v as f64).round_ties_even().max(1.0) as usize;
            out.push(rounded);
        }
        Ok(out)
    }

    /// Builds the (T, F) alignment matrix from per-token durations.
    pub fn alignment(&self, durations: &[usize]) -> CResult<Tensor> {
        let _ = self.style_dim;
        let _ = self.d_hid;
        let t = durations.len();
        let f: usize = durations.iter().sum();
        let mut data = vec![0f32; t * f];
        let mut cur = 0usize;
        for (i, &d) in durations.iter().enumerate() {
            for j in cur..(cur + d).min(f) {
                data[i * f + j] = 1.0;
            }
            cur += d;
        }
        // Note: candle tensors have no device passed here; callers move to device.
        // We create on CPU and return; the caller converts to the model device.
        Tensor::from_vec(data, (t, f), &candle_core::Device::Cpu)
    }

    /// en: (B, 640, F); s: (B, 128). Returns (F0_pred, N_pred) each (B, 2F).
    pub fn f0n_train(&self, en: &Tensor, s: &Tensor) -> CResult<(Tensor, Tensor)> {
        let x = self.shared.forward(&en.transpose(1, 2)?.contiguous()?)?; // (B, F, 512)
        let x = x.transpose(1, 2)?.contiguous()?; // (B, 512, F)
        let mut f0 = x.clone();
        for blk in &self.f0 {
            f0 = blk.forward(&f0, s)?;
        }
        let f0 = ops::conv1d(&f0, &self.f0_proj.0, Some(&self.f0_proj.1), 0, 1, 1, 1)?;
        let f0 = f0.squeeze(1)?; // (B, 2F)
        let mut n = x;
        for blk in &self.n {
            n = blk.forward(&n, s)?;
        }
        let n = ops::conv1d(&n, &self.n_proj.0, Some(&self.n_proj.1), 0, 1, 1, 1)?;
        let n = n.squeeze(1)?;
        Ok((f0, n))
    }
}
