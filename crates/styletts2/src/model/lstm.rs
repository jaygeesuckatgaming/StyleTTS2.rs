//! Minimal PyTorch-compatible LSTM / bidirectional LSTM implemented with candle
//! tensor ops (weights use PyTorch gate order i, f, g, o).

use candle_core::{Result as CResult, Tensor};
use candle_nn::VarBuilder;

pub struct LstmDir {
    w_ih_t: Tensor, // (C, 4H)
    w_hh_t: Tensor, // (H, 4H)
    bias: Tensor,   // (4H,)
    hidden: usize,
    reverse: bool,
}

impl LstmDir {
    fn load(vb: VarBuilder, input: usize, hidden: usize, reverse: bool) -> CResult<Self> {
        let suffix = if reverse { "_reverse" } else { "" };
        let w_ih = vb.get((4 * hidden, input), &format!("weight_ih_l0{}", suffix))?;
        let w_hh = vb.get((4 * hidden, hidden), &format!("weight_hh_l0{}", suffix))?;
        let b_ih = vb.get(4 * hidden, &format!("bias_ih_l0{}", suffix))?;
        let b_hh = vb.get(4 * hidden, &format!("bias_hh_l0{}", suffix))?;
        Ok(Self {
            w_ih_t: w_ih.t()?.contiguous()?,
            w_hh_t: w_hh.t()?.contiguous()?,
            bias: (&b_ih + &b_hh)?,
            hidden,
            reverse,
        })
    }

    fn step(&self, x_t: &Tensor, h: &Tensor, c: &Tensor) -> CResult<(Tensor, Tensor)> {
        // x_t: (B, C); h,c: (B, H)
        let gates = (x_t.matmul(&self.w_ih_t)? + h.matmul(&self.w_hh_t)?)?;
        let gates = gates.broadcast_add(&self.bias)?;
        let hd = self.hidden;
        let i = candle_nn::ops::sigmoid(&gates.narrow(1, 0, hd)?)?;
        let f = candle_nn::ops::sigmoid(&gates.narrow(1, hd, hd)?)?;
        let g = gates.narrow(1, 2 * hd, hd)?.tanh()?;
        let o = candle_nn::ops::sigmoid(&gates.narrow(1, 3 * hd, hd)?)?;
        let c_new = ((f * c)? + (i * g)?)?;
        let h_new = (o * c_new.tanh()?)?;
        Ok((h_new, c_new))
    }

    /// x: (B, T, C). Returns (B, T, H).
    fn forward(&self, x: &Tensor, device: &candle_core::Device) -> CResult<Tensor> {
        let (b, t, _) = x.dims3()?;
        let hd = self.hidden;
        let mut h = Tensor::zeros((b, hd), candle_core::DType::F32, device)?;
        let mut c = Tensor::zeros((b, hd), candle_core::DType::F32, device)?;
        let mut outputs: Vec<Tensor> = Vec::with_capacity(t);
        for step in 0..t {
            let idx = if self.reverse { t - 1 - step } else { step };
            let x_t = x.narrow(1, idx, 1)?.squeeze(1)?; // (B, C)
            let (hn, cn) = self.step(&x_t, &h, &c)?;
            h = hn;
            c = cn;
            outputs.push(h.clone());
        }
        if self.reverse {
            outputs.reverse();
        }
        let refs: Vec<&Tensor> = outputs.iter().collect();
        let stacked = Tensor::stack(&refs, 1)?; // (B, T, H)
        Ok(stacked)
    }
}

pub struct Lstm {
    dirs: Vec<LstmDir>,
    pub hidden: usize,
    pub bidirectional: bool,
}

impl Lstm {
    pub fn load(vb: VarBuilder, input: usize, hidden: usize, bidirectional: bool) -> CResult<Self> {
        let mut dirs = Vec::new();
        dirs.push(LstmDir::load(vb.clone(), input, hidden, false)?);
        if bidirectional {
            dirs.push(LstmDir::load(vb, input, hidden, true)?);
        }
        Ok(Self {
            dirs,
            hidden,
            bidirectional,
        })
    }

    /// x: (B, T, C). Returns (B, T, H) or (B, T, 2H) when bidirectional.
    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let device = x.device();
        let mut outs = Vec::new();
        for d in &self.dirs {
            outs.push(d.forward(x, device)?);
        }
        if outs.len() == 1 {
            Ok(outs.remove(0))
        } else {
            let refs: Vec<&Tensor> = outs.iter().collect();
            Tensor::cat(&refs, 2)
        }
    }
}
