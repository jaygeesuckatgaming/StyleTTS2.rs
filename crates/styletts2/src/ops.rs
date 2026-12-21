//! Small tensor helpers shared by the model modules.

use candle_core::{Result as CResult, Tensor};
use candle_nn::ops as nn_ops;

/// LayerNorm epsilon used throughout StyleTTS2 (PyTorch default for nn.LayerNorm).
pub const LN_EPS: f64 = 1e-5;

/// Conv1d with optional bias (candle's raw Tensor::conv1d has no bias).
pub fn conv1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> CResult<Tensor> {
    let y = x.conv1d(w, padding, stride, dilation, groups)?;
    match b {
        Some(b) => {
            let c = y.dims()[1];
            y.broadcast_add(&b.reshape((1, c, 1))?)
        }
        None => Ok(y),
    }
}

/// Conv2d with optional bias.
pub fn conv2d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    padding: usize,
    stride: usize,
    groups: usize,
) -> CResult<Tensor> {
    let y = x.conv2d(w, padding, stride, 1, groups)?;
    match b {
        Some(b) => {
            let c = y.dims()[1];
            y.broadcast_add(&b.reshape((1, c, 1, 1))?)
        }
        None => Ok(y),
    }
}

/// ConvTranspose1d with optional bias.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    padding: usize,
    output_padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> CResult<Tensor> {
    let y = x.conv_transpose1d(w, padding, output_padding, stride, dilation, groups)?;
    match b {
        Some(b) => {
            let c = y.dims()[1];
            y.broadcast_add(&b.reshape((1, c, 1))?)
        }
        None => Ok(y),
    }
}

/// InstanceNorm1d with affine=False over the time dimension. x: (B, C, T)
pub fn instance_norm1d(x: &Tensor, eps: f64) -> CResult<Tensor> {
    let mean = x.mean_keepdim(2)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(2)?;
    let denom = (var + eps)?.sqrt()?;
    xc.broadcast_div(&denom)
}

/// InstanceNorm2d with affine=False over (H, W). x: (B, C, H, W)
pub fn instance_norm2d(x: &Tensor, eps: f64) -> CResult<Tensor> {
    let mean = x.mean_keepdim((2, 3))?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim((2, 3))?;
    let denom = (var + eps)?.sqrt()?;
    xc.broadcast_div(&denom)
}

/// PyTorch `nn.GELU()` (exact erf version).
pub fn gelu_exact(x: &Tensor) -> CResult<Tensor> {
    x.gelu_erf()
}

/// PyTorch `nn.GELU(approximate='tanh')` (ALBERT default `gelu_new`).
pub fn gelu_tanh(x: &Tensor) -> CResult<Tensor> {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    let c = 0.7978845608028654f64; // sqrt(2/pi)
    let inner = (x + (x.powf(3.0)? * 0.044715)?)?;
    let t = (inner * c)?.tanh()?;
    (x * 0.5)? * (t + 1.0)?
}

/// Snake activation: x + (1 / alpha) * sin(alpha * x)^2
pub fn snake(x: &Tensor, alpha: &Tensor) -> CResult<Tensor> {
    let ax = x.broadcast_mul(alpha)?;
    let s = ax.sin()?;
    let term = s.sqr()?.broadcast_div(alpha)?;
    x + term
}

/// Nearest-neighbour upsample of a (B, C, T) tensor by an integer factor.
/// Implemented with expand+reshape because candle's CUDA backend does not
/// support the native `interpolate1d` op.
pub fn upsample_nearest1d(x: &Tensor, scale: usize) -> CResult<Tensor> {
    if scale == 1 {
        return Ok(x.clone());
    }
    let (b, c, t) = x.dims3()?;
    let y = x.unsqueeze(3)?.expand((b, c, t, scale))?.contiguous()?;
    y.reshape((b, c, t * scale))
}

/// Linear interpolation along the last dimension matching
/// `F.interpolate(mode="linear", scale_factor=scale)` with `align_corners=False`
/// on a (B, C, L) tensor.
pub fn upsample_linear1d(x: &Tensor, scale: usize) -> CResult<Tensor> {
    let l = x.dims()[2];
    linear_interpolate1d(x, l * scale, scale as f64)
}

/// Generic align_corners=False linear interpolation with an arbitrary
/// (possibly fractional) `scale` = output_size / input_size.
pub fn linear_interpolate1d(x: &Tensor, out_len: usize, scale: f64) -> CResult<Tensor> {
    let (b, c, l) = x.dims3()?;
    let device = x.device();
    let inv_scale = 1.0 / scale;
    let mut lows = Vec::with_capacity(out_len);
    let mut highs = Vec::with_capacity(out_len);
    let mut weights = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = ((i as f64 + 0.5) * inv_scale - 0.5).max(0.0);
        let low_f = src.floor();
        let low = (low_f as usize).min(l - 1);
        let high = (low + 1).min(l - 1);
        let w = if low == l - 1 {
            0.0
        } else {
            (src - low_f).clamp(0.0, 1.0) as f32
        };
        lows.push(low as u32);
        highs.push(high as u32);
        weights.push(w);
    }
    let low_idx = Tensor::from_vec(lows, out_len, device)?;
    let high_idx = Tensor::from_vec(highs, out_len, device)?;
    let low = x.index_select(&low_idx, 2)?;
    let high = x.index_select(&high_idx, 2)?;
    let w = Tensor::from_vec(weights, (1, 1, out_len), device)?;
    let one_minus = (1.0 - &w)?;
    let out = (low.broadcast_mul(&one_minus)? + high.broadcast_mul(&w)?)?;
    out.reshape((b, c, out_len))
}

/// Concatenate tensors along dim 1 (channels).
pub fn cat_channels(items: &[&Tensor]) -> CResult<Tensor> {
    Tensor::cat(items, 1)
}

/// `F.layer_norm` over the last dimension using candle's fused op.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CResult<Tensor> {
    nn_ops::layer_norm(&x.contiguous()?, weight, bias, eps as f32)
}

/// (1 + gamma) * layer_norm(x) + beta where gamma/beta are shaped (B, C or C, 1, 1).
pub fn adalayer_norm_3d(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> CResult<Tensor> {
    // x: (B, T, C); gamma/beta: (B, 1, C). Mirrors diffusion AdaLayerNorm:
    // F.layer_norm(x, (C,), eps) without affine params, then (1+gamma)*x + beta.
    let last = x.rank() - 1;
    let mean = x.mean_keepdim(last)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(last)?;
    let denom = (var + eps)?.sqrt()?;
    let norm = xc.broadcast_div(&denom)?;
    let scaled = norm.broadcast_mul(&(gamma + 1.0)?)?;
    scaled.broadcast_add(beta)
}

/// Splits the last dimension in two halves (torch.chunk(x, 2, dim=-1)).
pub fn chunk_last2(x: &Tensor) -> CResult<(Tensor, Tensor)> {
    let d = x.dims();
    let last = *d.last().unwrap();
    let half = last / 2;
    let a = x.narrow(d.len() - 1, 0, half)?;
    let b = x.narrow(d.len() - 1, half, last - half)?;
    Ok((a, b))
}
