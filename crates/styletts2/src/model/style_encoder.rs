//! StyleEncoder from StyleTTS2 `models.py` (spectral-norm weights already folded
//! into plain `weight` tensors by tools/convert_weights.py).

use candle_core::{Result as CResult, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

pub struct Conv2dW {
    w: Tensor,
    b: Option<Tensor>,
    stride: usize,
    padding: usize,
    groups: usize,
}

impl Conv2dW {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: VarBuilder,
        out_c: usize,
        in_c: usize,
        k: usize,
        groups: usize,
        has_bias: bool,
        stride: usize,
        padding: usize,
    ) -> CResult<Self> {
        let w = vb.get((out_c, in_c / groups, k, k), "weight")?;
        let b = if has_bias {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self {
            w,
            b,
            stride,
            padding,
            groups,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        crate::ops::conv2d(
            x,
            &self.w,
            self.b.as_ref(),
            self.padding,
            self.stride,
            self.groups,
        )
    }
}

pub struct StyleResBlk {
    conv1: Conv2dW,
    conv2: Conv2dW,
    downsample_res: Conv2dW,
    conv1x1: Option<Conv2dW>,
}

impl StyleResBlk {
    fn load(vb: VarBuilder, dim_in: usize, dim_out: usize) -> CResult<Self> {
        let conv1 = Conv2dW::load(vb.pp("conv1"), dim_in, dim_in, 3, 1, true, 1, 1)?;
        let conv2 = Conv2dW::load(vb.pp("conv2"), dim_out, dim_in, 3, 1, true, 1, 1)?;
        let downsample_res = Conv2dW::load(
            vb.pp("downsample_res").pp("conv"),
            dim_in,
            dim_in,
            3,
            dim_in,
            true,
            2,
            1,
        )?;
        let conv1x1 = if dim_in != dim_out {
            Some(Conv2dW::load(
                vb.pp("conv1x1"),
                dim_out,
                dim_in,
                1,
                1,
                false,
                1,
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            downsample_res,
            conv1x1,
        })
    }

    fn avg_pool_half(x: &Tensor) -> CResult<Tensor> {
        // DownSample('half'): pad time dim with its last column if odd, then 2x2 avg pool.
        let (b, c, h, w) = x.dims4()?;
        let x = if w % 2 != 0 {
            let last = x.narrow(3, w - 1, 1)?;
            Tensor::cat(&[x, &last], 3)?
        } else {
            x.clone()
        };
        let w2 = x.dims()[3] / 2;
        let x = x.reshape((b, c, h / 2, 2, w2, 2))?;
        let x = x.mean_keepdim(3)?.mean_keepdim(5)?;
        x.reshape((b, c, h / 2, w2))
    }

    fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        // shortcut
        let mut sc = if let Some(c1) = &self.conv1x1 {
            c1.forward(x)?
        } else {
            x.clone()
        };
        sc = Self::avg_pool_half(&sc)?;
        // residual
        let r = candle_nn::ops::leaky_relu(x, 0.2)?;
        let r = self.conv1.forward(&r)?;
        let r = self.downsample_res.forward(&r)?;
        let r = candle_nn::ops::leaky_relu(&r, 0.2)?;
        let r = self.conv2.forward(&r)?;
        let out = (&sc + &r)?;
        out.affine(1.0 / 2.0f64.sqrt(), 0.0)
    }
}

pub struct StyleEncoder {
    shared0: Conv2dW,
    blocks: Vec<StyleResBlk>,
    shared6: Conv2dW,
    unshared: Linear,
}

impl StyleEncoder {
    pub fn load(vb: VarBuilder) -> CResult<Self> {
        let shared = vb.pp("shared");
        let shared0 = Conv2dW::load(shared.pp("0"), 64, 1, 3, 1, true, 1, 1)?;
        let dims = [(64usize, 128usize), (128, 256), (256, 512), (512, 512)];
        let mut blocks = Vec::new();
        for (i, &(din, dout)) in dims.iter().enumerate() {
            blocks.push(StyleResBlk::load(
                shared.pp((i + 1).to_string()),
                din,
                dout,
            )?);
        }
        let shared6 = Conv2dW::load(shared.pp("6"), 512, 512, 5, 1, true, 1, 0)?;
        let unshared = candle_nn::linear(512, 128, vb.pp("unshared"))?;
        Ok(Self {
            shared0,
            blocks,
            shared6,
            unshared,
        })
    }

    /// x: mel tensor (B, 1, 80, T). Returns (B, 128).
    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let mut h = self.shared0.forward(x)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = candle_nn::ops::leaky_relu(&h, 0.2)?;
        let mut h = self.shared6.forward(&h)?;
        // AdaptiveAvgPool2d(1): mean over H and W
        h = h.mean_keepdim((2, 3))?;
        h = candle_nn::ops::leaky_relu(&h, 0.2)?;
        let (b, c, _, _) = h.dims4()?;
        let h = h.reshape((b, c))?;
        self.unshared.forward(&h)
    }
}
