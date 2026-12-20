//! TextEncoder from StyleTTS2 `models.py`:
//! embedding -> [Conv1d -> LayerNorm(channels) -> LeakyReLU(0.2)] x depth -> BiLSTM.
//! Returns channels-first (B, 512, T), as `TextEncoder.forward` does.

use crate::model::lstm::Lstm;
use crate::ops;
use candle_core::{Result as CResult, Tensor};
use candle_nn::{ops as nn_ops, Embedding, Module, VarBuilder};

struct CnnLayer {
    w: Tensor, // (C, C, 5)
    b: Tensor, // (C,)
    gamma: Tensor,
    beta: Tensor,
}

impl CnnLayer {
    fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        // x: (B, C, T)
        let x = ops::conv1d(x, &self.w, Some(&self.b), 2, 1, 1, 1)?;
        let xt = x.transpose(1, 2)?; // (B, T, C)
        let xt = ops::layer_norm(&xt, &self.gamma, &self.beta, ops::LN_EPS)?;
        let xt = nn_ops::leaky_relu(&xt, 0.2)?;
        xt.transpose(1, 2)
    }
}

pub struct TextEncoder {
    embedding: Embedding,
    layers: Vec<CnnLayer>,
    lstm: Lstm,
}

impl TextEncoder {
    pub fn load(vb: VarBuilder) -> CResult<Self> {
        let channels = 512;
        let embedding = candle_nn::embedding(178, channels, vb.pp("embedding"))?;
        let mut layers = Vec::new();
        for i in 0..3 {
            let c = vb.pp("cnn").pp(i.to_string()).pp("0");
            let w = c.get((channels, channels, 5), "weight")?;
            let b = c.get(channels, "bias")?;
            let ln = vb.pp("cnn").pp(i.to_string()).pp("1");
            let gamma = ln.get(channels, "gamma")?;
            let beta = ln.get(channels, "beta")?;
            layers.push(CnnLayer { w, b, gamma, beta });
        }
        let lstm = Lstm::load(vb.pp("lstm"), channels, channels / 2, true)?;
        Ok(Self {
            embedding,
            layers,
            lstm,
        })
    }

    /// tokens: (B, T) u32. Returns t_en (B, 512, T).
    pub fn forward(&self, tokens: &Tensor) -> CResult<Tensor> {
        let x = self.embedding.forward(tokens)?; // (B, T, C)
        let mut x = x.transpose(1, 2)?.contiguous()?; // (B, C, T)
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        let xt = x.transpose(1, 2)?.contiguous()?; // (B, T, C)
        let y = self.lstm.forward(&xt)?; // (B, T, C)
        y.transpose(1, 2)?.contiguous()
    }
}
