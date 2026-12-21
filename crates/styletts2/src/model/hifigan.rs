//! HifiGAN decoder with NSF source (StyleTTS2 `Modules/hifigan.py`).
//! Used by the LibriTTS checkpoint (`decoder.type: hifigan`).

use crate::error::Result;
use crate::model::prosody::AdainResBlk1d;
use crate::ops;
use crate::rng::NoiseProvider;
use candle_core::{DType, Result as CResult, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

pub struct AdaIN1d {
    fc: Linear,
    features: usize,
}

impl AdaIN1d {
    fn load(vb: VarBuilder, style_dim: usize, features: usize) -> CResult<Self> {
        Ok(Self {
            fc: candle_nn::linear(style_dim, features * 2, vb.pp("fc"))?,
            features,
        })
    }

    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let h = self.fc.forward(s)?;
        let (b, _) = h.dims2()?;
        let h = h.reshape((b, 2 * self.features, 1))?;
        let gamma = h.narrow(1, 0, self.features)?;
        let beta = h.narrow(1, self.features, self.features)?;
        let norm = ops::instance_norm1d(x, ops::LN_EPS)?;
        let scaled = norm.broadcast_mul(&(&gamma + 1.0)?)?;
        scaled.broadcast_add(&beta)
    }
}

/// `AdaINResBlock1` from hifigan.py (Snake + AdaIN residual block with 3 dilations).
pub struct AdaINResBlock1 {
    kernel: usize,
    dilations: [usize; 3],
    convs1: Vec<(Tensor, Tensor)>,
    convs2: Vec<(Tensor, Tensor)>,
    adain1: Vec<AdaIN1d>,
    adain2: Vec<AdaIN1d>,
    alpha1: Vec<Tensor>,
    alpha2: Vec<Tensor>,
}

impl AdaINResBlock1 {
    fn load(
        vb: VarBuilder,
        channels: usize,
        kernel: usize,
        dilations: [usize; 3],
        style_dim: usize,
    ) -> CResult<Self> {
        let mut convs1 = Vec::new();
        let mut convs2 = Vec::new();
        let mut adain1 = Vec::new();
        let mut adain2 = Vec::new();
        let mut alpha1 = Vec::new();
        let mut alpha2 = Vec::new();
        for i in 0..3 {
            let c1 = vb.pp("convs1").pp(i.to_string());
            convs1.push((
                c1.get((channels, channels, kernel), "weight")?,
                c1.get(channels, "bias")?,
            ));
            let c2 = vb.pp("convs2").pp(i.to_string());
            convs2.push((
                c2.get((channels, channels, kernel), "weight")?,
                c2.get(channels, "bias")?,
            ));
            adain1.push(AdaIN1d::load(
                vb.pp("adain1").pp(i.to_string()),
                style_dim,
                channels,
            )?);
            adain2.push(AdaIN1d::load(
                vb.pp("adain2").pp(i.to_string()),
                style_dim,
                channels,
            )?);
            alpha1.push(vb.pp("alpha1").get((1, channels, 1), &i.to_string())?);
            alpha2.push(vb.pp("alpha2").get((1, channels, 1), &i.to_string())?);
        }
        Ok(Self {
            kernel,
            dilations,
            convs1,
            convs2,
            adain1,
            adain2,
            alpha1,
            alpha2,
        })
    }

    fn forward(&self, x: &Tensor, s: &Tensor) -> CResult<Tensor> {
        let mut x = x.clone();
        for i in 0..3 {
            let d = self.dilations[i];
            let pad1 = (self.kernel - 1) * d / 2;
            let pad2 = (self.kernel - 1) / 2;
            let mut xt = self.adain1[i].forward(&x, s)?;
            xt = ops::snake(&xt, &self.alpha1[i])?;
            xt = ops::conv1d(
                &xt,
                &self.convs1[i].0,
                Some(&self.convs1[i].1),
                pad1,
                1,
                d,
                1,
            )?;
            xt = self.adain2[i].forward(&xt, s)?;
            xt = ops::snake(&xt, &self.alpha2[i])?;
            xt = ops::conv1d(
                &xt,
                &self.convs2[i].0,
                Some(&self.convs2[i].1),
                pad2,
                1,
                1,
                1,
            )?;
            x = (&xt + &x)?;
        }
        Ok(x)
    }
}

/// `SourceModuleHnNSF` / `SineGen`.
pub struct SourceModule {
    sampling_rate: f64,
    upsample_scale: usize,
    sine_amp: f64,
    noise_std: f64,
    harmonic_num: usize,
    voiced_threshold: f64,
    l_linear: Linear,
}

impl SourceModule {
    fn load(vb: VarBuilder, upsample_scale: usize) -> CResult<Self> {
        let l_linear = candle_nn::linear(9, 1, vb.pp("l_linear"))?;
        Ok(Self {
            sampling_rate: 24000.0,
            upsample_scale,
            sine_amp: 0.1,
            noise_std: 0.003,
            harmonic_num: 8,
            voiced_threshold: 10.0,
            l_linear,
        })
    }

    /// f0: (B, L, 1). Returns (sine_merge (B,L,1), uv (B,L,1)).
    fn forward(&self, f0: &Tensor, noise: &mut dyn NoiseProvider) -> Result<(Tensor, Tensor)> {
        let (b, l, _) = f0.dims3()?;
        let device = f0.device();
        let dim = self.harmonic_num + 1;
        // fn = f0 * [1, 2, ..., dim]
        let mult = Tensor::arange(1u32, dim as u32 + 1, device)?.to_dtype(DType::F32)?;
        let mult = mult.reshape((1, 1, dim))?;
        let fn_vals = f0.broadcast_mul(&mult)?; // (B, L, dim)

        // _f02sine
        let rad0 = fn_vals.affine(1.0 / self.sampling_rate, 0.0)?;
        let rad_floor = rad0.floor()?;
        let mut rad_values = (&rad0 - &rad_floor)?; // x % 1 (all positive)

        // initial phase noise: rand_ini (B, dim), first harmonic is zero
        let rand_ini = noise.uniform(&[b, dim], device)?;
        let zero_col = Tensor::zeros((b, 1), DType::F32, device)?;
        let rest = rand_ini.narrow(1, 1, dim - 1)?;
        let rand_ini = Tensor::cat(&[&zero_col, &rest], 1)?;
        // rad_values[:, 0, :] += rand_ini
        let first = rad_values
            .narrow(1, 0, 1)?
            .broadcast_add(&rand_ini.unsqueeze(1)?)?;
        let tail = rad_values.narrow(1, 1, l - 1)?;
        rad_values = Tensor::cat(&[&first, &tail], 1)?;

        // downsample by linear interpolation (scale 1/upsample_scale) then cumsum then upsample
        let down_len = ((l as f64) / (self.upsample_scale as f64)).floor() as usize;
        let scale_down = (down_len as f64) / (l as f64);
        // rad_values.transpose(1,2): (B, dim, L)
        let t = rad_values.transpose(1, 2)?.contiguous()?;
        let t = ops::linear_interpolate1d(&t, down_len, scale_down)?;
        let t = t.transpose(1, 2)?.contiguous()?; // (B, down_len, dim)
        let phase = t.cumsum(1)?;
        let phase = (phase * (2.0 * std::f64::consts::PI))?;
        // phase.transpose(1,2) * upsample_scale -> interpolate scale upsample_scale -> transpose
        let pt = phase.transpose(1, 2)?.contiguous()?;
        let pt = (pt * (self.upsample_scale as f64))?;
        let pt = ops::linear_interpolate1d(&pt, l, self.upsample_scale as f64)?;
        let phase = pt.transpose(1, 2)?.contiguous()?; // (B, L, dim)
        let sines = phase.sin()?;
        let sine_waves = (sines * self.sine_amp)?;

        // uv = (f0 > voiced_threshold)
        let uv = f0.gt(self.voiced_threshold)?.to_dtype(DType::F32)?; // (B, L, 1)
                                                                      // noise_amp = uv * noise_std + (1 - uv) * sine_amp / 3
        let one_minus_uv = ((&uv * -1.0)? + 1.0)?;
        let uv_term = (&uv * self.noise_std)?;
        let other_term = (&one_minus_uv * (self.sine_amp / 3.0))?;
        let noise_amp = (&uv_term + &other_term)?;
        let n = noise.standard_normal(&[b, l, dim], device)?;
        let n = noise_amp.broadcast_mul(&n)?;
        let sw_uv = sine_waves.broadcast_mul(&uv)?;
        let sine_waves = (&sw_uv + &n)?;

        let sine_merge = self.l_linear.forward(&sine_waves)?.tanh()?; // (B, L, 1)
                                                                      // SourceModule noise branch (unused by Generator except returned): draws randn_like(uv)
        let _extra_noise = noise.standard_normal(&[b, l, 1], device)?;
        Ok((sine_merge, uv))
    }
}

struct Conv1dW {
    w: Tensor,
    b: Tensor,
    padding: usize,
    stride: usize,
}

impl Conv1dW {
    fn load(
        vb: VarBuilder,
        out_c: usize,
        in_c: usize,
        k: usize,
        padding: usize,
        stride: usize,
    ) -> CResult<Self> {
        Ok(Self {
            w: vb.get((out_c, in_c, k), "weight")?,
            b: vb.get(out_c, "bias")?,
            padding,
            stride,
        })
    }

    fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        ops::conv1d(x, &self.w, Some(&self.b), self.padding, self.stride, 1, 1)
    }
}

struct ConvT1dW {
    w: Tensor,
    b: Tensor,
    padding: usize,
    output_padding: usize,
    stride: usize,
}

impl ConvT1dW {
    fn load(
        vb: VarBuilder,
        in_c: usize,
        out_c: usize,
        k: usize,
        padding: usize,
        output_padding: usize,
        stride: usize,
    ) -> CResult<Self> {
        Ok(Self {
            w: vb.get((in_c, out_c, k), "weight")?,
            b: vb.get(out_c, "bias")?,
            padding,
            output_padding,
            stride,
        })
    }

    fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        ops::conv_transpose1d(
            x,
            &self.w,
            Some(&self.b),
            self.padding,
            self.output_padding,
            self.stride,
            1,
            1,
        )
    }
}

pub struct Generator {
    m_source: SourceModule,
    #[allow(dead_code)]
    noise_convs: Vec<Conv1dW>,
    noise_res: Vec<AdaINResBlock1>,
    ups: Vec<ConvT1dW>,
    resblocks: Vec<Vec<AdaINResBlock1>>,
    alphas: Vec<Tensor>,
    conv_post: Conv1dW,
    upsample_rates: Vec<usize>,
    num_kernels: usize,
}

impl Generator {
    fn load(
        vb: VarBuilder,
        upsample_rates: &[usize],
        upsample_kernel_sizes: &[usize],
        upsample_initial_channel: usize,
        resblock_kernel_sizes: &[usize],
        resblock_dilation_sizes: &[[usize; 3]],
        style_dim: usize,
    ) -> CResult<Self> {
        let total_scale: usize = upsample_rates.iter().product();
        let m_source = SourceModule::load(vb.pp("m_source"), total_scale)?;
        let n_ups = upsample_rates.len();
        let mut noise_convs = Vec::new();
        let mut noise_res = Vec::new();
        let mut ups = Vec::new();
        let mut alphas = Vec::new();
        alphas.push(vb.pp("alphas").get((1, upsample_initial_channel, 1), "0")?);
        for i in 0..n_ups {
            let u = upsample_rates[i];
            let k = upsample_kernel_sizes[i];
            let in_c = upsample_initial_channel / (1 << i);
            let out_c = upsample_initial_channel / (1 << (i + 1));
            let padding = u / 2 + u % 2;
            let output_padding = u % 2;
            ups.push(ConvT1dW::load(
                vb.pp("ups").pp(i.to_string()),
                in_c,
                out_c,
                k,
                padding,
                output_padding,
                u,
            )?);
            if i + 1 < n_ups {
                let stride_f0: usize = upsample_rates[i + 1..].iter().product();
                noise_convs.push(Conv1dW::load(
                    vb.pp("noise_convs").pp(i.to_string()),
                    out_c,
                    1,
                    stride_f0 * 2,
                    stride_f0.div_ceil(2),
                    stride_f0,
                )?);
                noise_res.push(AdaINResBlock1::load(
                    vb.pp("noise_res").pp(i.to_string()),
                    out_c,
                    7,
                    [1, 3, 5],
                    style_dim,
                )?);
            } else {
                noise_convs.push(Conv1dW::load(
                    vb.pp("noise_convs").pp(i.to_string()),
                    out_c,
                    1,
                    1,
                    0,
                    1,
                )?);
                noise_res.push(AdaINResBlock1::load(
                    vb.pp("noise_res").pp(i.to_string()),
                    out_c,
                    11,
                    [1, 3, 5],
                    style_dim,
                )?);
            }
            alphas.push(vb.pp("alphas").get((1, out_c, 1), &(i + 1).to_string())?);
        }
        let mut resblocks = Vec::new();
        for i in 0..n_ups {
            let ch = upsample_initial_channel / (1 << (i + 1));
            let mut level = Vec::new();
            for j in 0..resblock_kernel_sizes.len() {
                let k = resblock_kernel_sizes[j];
                let d = resblock_dilation_sizes[j];
                let vbr = vb
                    .pp("resblocks")
                    .pp((i * resblock_kernel_sizes.len() + j).to_string());
                level.push(AdaINResBlock1::load(vbr, ch, k, d, style_dim)?);
            }
            resblocks.push(level);
        }
        let conv_post = Conv1dW::load(
            vb.pp("conv_post"),
            1,
            upsample_initial_channel / (1 << n_ups),
            7,
            3,
            1,
        )?;
        Ok(Self {
            m_source,
            noise_convs,
            noise_res,
            ups,
            resblocks,
            alphas,
            conv_post,
            upsample_rates: upsample_rates.to_vec(),
            num_kernels: resblock_kernel_sizes.len(),
        })
    }

    /// x: (B, 512, 2F): features; s: (B,128); f0_curve: (B, 2F).
    fn forward(
        &self,
        x: &Tensor,
        s: &Tensor,
        f0_curve: &Tensor,
        noise: &mut dyn NoiseProvider,
    ) -> Result<Tensor> {
        let n_ups = self.ups.len();
        let (b, _, t) = x.dims3()?;
        let device = x.device();
        let total_scale: usize = self.upsample_rates.iter().product();
        // f0_upsamp: (B, 1, 2F) -> nearest x total_scale -> (B, 1, 2F*scale) -> transpose -> (B, L, 1)
        let f0 = f0_curve.unsqueeze(1)?;
        let f0 = ops::upsample_nearest1d(&f0, total_scale)?;
        let _ = t;
        let f0 = f0.transpose(1, 2)?.contiguous()?;
        let (har_source, _uv) = self.m_source.forward(&f0, noise)?;
        let har_source = har_source.transpose(1, 2)?.contiguous()?; // (B, 1, L)
        let mut x = x.clone();
        for i in 0..n_ups {
            x = ops::snake(&x, &self.alphas[i])?;
            let mut x_source = self.noise_convs[i].forward(&har_source)?;
            x_source = self.noise_res[i].forward(&x_source, s)?;
            x = self.ups[i].forward(&x)?;
            x = (&x + &x_source)?;
            let mut xs: Option<Tensor> = None;
            for j in 0..self.num_kernels {
                let r = self.resblocks[i][j].forward(&x, s)?;
                xs = Some(match xs {
                    None => r,
                    Some(acc) => (&acc + &r)?,
                });
            }
            x = (xs.unwrap() / (self.num_kernels as f64))?;
        }
        x = ops::snake(&x, &self.alphas[n_ups])?;
        let x = self.conv_post.forward(&x)?;
        let _ = (b, device);
        Ok(x.tanh()?)
    }
}

pub struct HifiGanDecoder {
    encode: AdainResBlk1d,
    decode: Vec<AdainResBlk1d>,
    f0_conv: Conv1dW,
    n_conv: Conv1dW,
    asr_res: Conv1dW,
    generator: Generator,
}

impl HifiGanDecoder {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: VarBuilder,
        hidden_dim: usize,
        style_dim: usize,
        upsample_rates: &[usize],
        upsample_kernel_sizes: &[usize],
        upsample_initial_channel: usize,
        resblock_kernel_sizes: &[usize],
        resblock_dilation_sizes: &[[usize; 3]],
    ) -> CResult<Self> {
        let decode_ch_in = 1024 + 2 + 64;
        let encode =
            AdainResBlk1d::load_pub(vb.pp("encode"), hidden_dim + 2, 1024, style_dim, false)?;
        let mut decode = Vec::new();
        for i in 0..3 {
            decode.push(AdainResBlk1d::load_pub(
                vb.pp("decode").pp(i.to_string()),
                decode_ch_in,
                1024,
                style_dim,
                false,
            )?);
        }
        decode.push(AdainResBlk1d::load_pub(
            vb.pp("decode").pp("3"),
            decode_ch_in,
            512,
            style_dim,
            true,
        )?);
        let f0_conv = Conv1dW::load(vb.pp("F0_conv"), 1, 1, 3, 1, 2)?;
        let n_conv = Conv1dW::load(vb.pp("N_conv"), 1, 1, 3, 1, 2)?;
        let asr_res = Conv1dW::load(vb.pp("asr_res").pp("0"), 64, hidden_dim, 1, 0, 1)?;
        let generator = Generator::load(
            vb.pp("generator"),
            upsample_rates,
            upsample_kernel_sizes,
            upsample_initial_channel,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            style_dim,
        )?;
        Ok(Self {
            encode,
            decode,
            f0_conv,
            n_conv,
            asr_res,
            generator,
        })
    }

    /// asr: (B, 512, F); f0_curve/n: (B, 2F); s: (B, 128).
    /// Returns (B, 1, out_len).
    pub fn forward(
        &self,
        asr: &Tensor,
        f0_curve: &Tensor,
        n: &Tensor,
        s: &Tensor,
        noise: &mut dyn NoiseProvider,
    ) -> Result<Tensor> {
        let f0 = self.f0_conv.forward(&f0_curve.unsqueeze(1)?)?;
        let n_c = self.n_conv.forward(&n.unsqueeze(1)?)?;
        let x = Tensor::cat(&[asr, &f0, &n_c], 1)?.contiguous()?;
        let mut x = self.encode.forward_pub(&x, s)?;
        let asr_res = self.asr_res.forward(asr)?;
        let mut res = true;
        for block in &self.decode {
            if res {
                x = Tensor::cat(&[&x, &asr_res, &f0, &n_c], 1)?.contiguous()?;
            }
            x = block.forward_pub(&x, s)?;
            if block.is_upsample() {
                res = false;
            }
        }
        self.generator.forward(&x, s, f0_curve, noise)
    }
}
