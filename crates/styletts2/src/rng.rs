//! Seeded Gaussian / uniform noise generation and a scripted provider used by
//! parity tests (the Python reference records every random tensor it consumes).

use crate::error::{Error, Result};
use candle_core::{DType, Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

pub trait NoiseProvider {
    /// Standard normal tensor of the given shape.
    fn standard_normal(&mut self, shape: &[usize], device: &Device) -> Result<Tensor>;
    /// Uniform [0, 1) tensor of the given shape.
    fn uniform(&mut self, shape: &[usize], device: &Device) -> Result<Tensor>;
}

/// Deterministic seeded noise source (ChaCha12, Box-Muller normals).
pub struct SeededNoise {
    rng: StdRng,
}

impl SeededNoise {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn next_f64(&mut self) -> f64 {
        // 53 bits of precision in [0, 1)
        let v: u64 = self.rng.gen();
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl NoiseProvider for SeededNoise {
    fn standard_normal(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n);
        while data.len() < n {
            let u1 = self.next_f64().max(1e-300);
            let u2 = self.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            data.push((r * theta.cos()) as f32);
            if data.len() < n {
                data.push((r * theta.sin()) as f32);
            }
        }
        Ok(Tensor::from_vec(data, shape, device)?)
    }

    fn uniform(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(self.next_f64() as f32);
        }
        Ok(Tensor::from_vec(data, shape, device)?)
    }
}

/// Replays a fixed sequence of tensors (recorded by the Python reference).
pub struct ScriptedNoise {
    queue: VecDeque<Tensor>,
}

impl ScriptedNoise {
    pub fn new(tensors: Vec<Tensor>) -> Self {
        Self {
            queue: tensors.into(),
        }
    }

    fn pop(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        let t = self
            .queue
            .pop_front()
            .ok_or_else(|| Error::msg("scripted noise queue exhausted"))?;
        if t.shape().dims() != shape {
            return Err(Error::msg(format!(
                "scripted noise shape mismatch: expected {:?}, got {:?}",
                shape,
                t.shape().dims()
            )));
        }
        Ok(t.to_dtype(DType::F32)?.to_device(device)?)
    }
}

impl NoiseProvider for ScriptedNoise {
    fn standard_normal(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        self.pop(shape, device)
    }

    fn uniform(&mut self, shape: &[usize], device: &Device) -> Result<Tensor> {
        self.pop(shape, device)
    }
}
