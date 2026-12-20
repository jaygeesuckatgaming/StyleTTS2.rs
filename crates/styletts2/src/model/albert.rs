//! PL-BERT (ALBERT) encoder, matching HuggingFace `AlbertModel` used by StyleTTS2.
//!
//! HF ALBERT:
//!   embeddings (word + position + token_type) -> LayerNorm (eps 1e-12)
//!   -> embedding_hidden_mapping_in (128 -> 768)
//!   -> num_hidden_layers iterations of the shared AlbertLayer:
//!        attention: post-LN(hidden + dense(attn(hidden)))
//!        ffn: ffn_output(gelu_new(ffn(attention_output)))
//!        full_layer_layer_norm(ffn + attention_output)
//!   -> last_hidden_state
//!
//! `gelu_new` is the tanh approximation of GELU.

use crate::ops;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Embedding, Linear, Module, VarBuilder};

fn act_gelu_new(x: &Tensor) -> candle_core::Result<Tensor> {
    ops::gelu_tanh(x)
}

pub struct AlbertEmbeddings {
    word: Embedding,
    position: Embedding,
    token_type: Embedding,
    layer_norm_w: Tensor,
    layer_norm_b: Tensor,
    eps: f64,
}

impl AlbertEmbeddings {
    fn load(vb: VarBuilder) -> candle_core::Result<Self> {
        let vb = vb.pp("embeddings");
        let word = candle_nn::embedding(178, 128, vb.pp("word_embeddings"))?;
        let position = candle_nn::embedding(512, 128, vb.pp("position_embeddings"))?;
        let token_type = candle_nn::embedding(2, 128, vb.pp("token_type_embeddings"))?;
        let ln = vb.pp("LayerNorm");
        let layer_norm_w = ln.get(128, "weight")?;
        let layer_norm_b = ln.get(128, "bias")?;
        Ok(Self {
            word,
            position,
            token_type,
            layer_norm_w,
            layer_norm_b,
            eps: 1e-12,
        })
    }

    /// input_ids: (B, T) u32 tensor. Returns (B, T, 128).
    fn forward(
        &self,
        input_ids: &Tensor,
        seq_len: usize,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let x = self.word.forward(input_ids)?; // (B, T, 128)
        let pos_ids = Tensor::arange(0u32, seq_len as u32, device)?.unsqueeze(0)?;
        let pos = self.position.forward(&pos_ids)?; // (1, T, 128)
        let tt_ids = Tensor::zeros((1, seq_len), DType::U32, device)?;
        let tt = self.token_type.forward(&tt_ids)?;
        let x = x.broadcast_add(&pos)?.broadcast_add(&tt)?;
        ops::layer_norm(&x, &self.layer_norm_w, &self.layer_norm_b, self.eps)
    }
}

pub struct AlbertAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    dense: Linear,
    ln_w: Tensor,
    ln_b: Tensor,
    num_heads: usize,
    head_dim: usize,
    eps: f64,
}

impl AlbertAttention {
    fn load(vb: VarBuilder, hidden: usize, heads: usize) -> candle_core::Result<Self> {
        let vb = vb.pp("attention");
        let query = candle_nn::linear(hidden, hidden, vb.pp("query"))?;
        let key = candle_nn::linear(hidden, hidden, vb.pp("key"))?;
        let value = candle_nn::linear(hidden, hidden, vb.pp("value"))?;
        let dense = candle_nn::linear(hidden, hidden, vb.pp("dense"))?;
        let ln = vb.pp("LayerNorm");
        Ok(Self {
            query,
            key,
            value,
            dense,
            ln_w: ln.get(hidden, "weight")?,
            ln_b: ln.get(hidden, "bias")?,
            num_heads: heads,
            head_dim: hidden / heads,
            eps: 1e-12,
        })
    }

    /// x: (B, T, H). No padding mask needed for single full-length sequences.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, h) = x.dims3()?;
        let q = self.query.forward(x)?;
        let k = self.key.forward(x)?;
        let v = self.value.forward(x)?;
        // (B, T, H) -> (B, heads, T, head_dim)
        let split = |z: &Tensor| -> candle_core::Result<Tensor> {
            z.reshape((b, t, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split(&q)?;
        let k = split(&k)?;
        let v = split(&v)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?; // (B, heads, T, head_dim)
        let ctx = ctx.transpose(1, 2)?.contiguous()?.reshape((b, t, h))?;
        let attn = self.dense.forward(&ctx)?;
        let res = (x + attn)?;
        ops::layer_norm(&res, &self.ln_w, &self.ln_b, self.eps)
    }
}

pub struct AlbertLayer {
    attention: AlbertAttention,
    ffn: Linear,
    ffn_output: Linear,
    full_ln_w: Tensor,
    full_ln_b: Tensor,
    eps: f64,
}

impl AlbertLayer {
    fn load(
        vb: VarBuilder,
        hidden: usize,
        intermediate: usize,
        heads: usize,
    ) -> candle_core::Result<Self> {
        let attention = AlbertAttention::load(vb.clone(), hidden, heads)?;
        let ffn = candle_nn::linear(hidden, intermediate, vb.pp("ffn"))?;
        let ffn_output = candle_nn::linear(intermediate, hidden, vb.pp("ffn_output"))?;
        let fln = vb.pp("full_layer_layer_norm");
        Ok(Self {
            attention,
            ffn,
            ffn_output,
            full_ln_w: fln.get(hidden, "weight")?,
            full_ln_b: fln.get(hidden, "bias")?,
            eps: 1e-12,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let attn_out = self.attention.forward(x)?;
        let f = self.ffn.forward(&attn_out)?;
        let f = act_gelu_new(&f)?;
        let f = self.ffn_output.forward(&f)?;
        let res = (&f + &attn_out)?;
        ops::layer_norm(&res, &self.full_ln_w, &self.full_ln_b, self.eps)
    }
}

pub struct Albert {
    embeddings: AlbertEmbeddings,
    mapping_in: Linear,
    layer: AlbertLayer, // shared across all 12 layers (num_hidden_groups=1, inner_group_num=1)
    num_hidden_layers: usize,
}

impl Albert {
    pub fn load(vb: VarBuilder) -> candle_core::Result<Self> {
        // `vb` points at `bert.`
        let embeddings = AlbertEmbeddings::load(vb.clone())?;
        let enc = vb.pp("encoder");
        let mapping_in = candle_nn::linear(128, 768, enc.pp("embedding_hidden_mapping_in"))?;
        let layer_vb = enc
            .pp("albert_layer_groups")
            .pp("0")
            .pp("albert_layers")
            .pp("0");
        let layer = AlbertLayer::load(layer_vb, 768, 2048, 12)?;
        Ok(Self {
            embeddings,
            mapping_in,
            layer,
            num_hidden_layers: 12,
        })
    }

    /// input_ids (B, T) u32. Returns last_hidden_state (B, T, 768).
    pub fn forward(&self, input_ids: &Tensor) -> candle_core::Result<Tensor> {
        let (_, t) = input_ids.dims2()?;
        let device = input_ids.device();
        let x = self.embeddings.forward(input_ids, t, device)?;
        let mut x = self.mapping_in.forward(&x)?;
        for _ in 0..self.num_hidden_layers {
            x = self.layer.forward(&x)?;
        }
        Ok(x)
    }
}
