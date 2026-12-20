use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecoderConfig {
    /// "hifigan" (LibriTTS checkpoint) or "istftnet" (LJSpeech checkpoint).
    pub r#type: String,
    pub resblock_kernel_sizes: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub upsample_kernel_sizes: Vec<usize>,
    #[serde(default)]
    pub gen_istft_n_fft: usize,
    #[serde(default)]
    pub gen_istft_hop_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionTransformerConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_features: usize,
    pub multiplier: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionConfig {
    pub embedding_mask_proba: f64,
    pub transformer: DiffusionTransformerConfig,
    pub sigma_data: f64,
    pub dist_mean: f64,
    pub dist_std: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub multispeaker: bool,
    pub dim_in: usize,
    pub hidden_dim: usize,
    pub max_conv_dim: usize,
    pub n_layer: usize,
    pub n_mels: usize,
    pub n_token: usize,
    pub max_dur: usize,
    pub style_dim: usize,
    pub dropout: f64,
    pub decoder: DecoderConfig,
    pub diffusion: DiffusionConfig,
    pub plbert_hidden: usize,
    pub plbert_heads: usize,
    pub plbert_layers: usize,
    pub plbert_intermediate: usize,
    pub plbert_embedding_size: usize,
    pub plbert_vocab: usize,
    pub plbert_max_position: usize,
    pub plbert_num_hidden_groups: usize,
    pub plbert_inner_group_num: usize,
}

impl ModelConfig {
    /// Matches `yl4579/StyleTTS2-LibriTTS` (`epochs_2nd_00020.pth` + config.yml).
    pub fn libritts() -> Self {
        Self {
            multispeaker: true,
            dim_in: 64,
            hidden_dim: 512,
            max_conv_dim: 512,
            n_layer: 3,
            n_mels: 80,
            n_token: 178,
            max_dur: 50,
            style_dim: 128,
            dropout: 0.2,
            decoder: DecoderConfig {
                r#type: "hifigan".into(),
                resblock_kernel_sizes: vec![3, 7, 11],
                upsample_rates: vec![10, 5, 3, 2],
                upsample_initial_channel: 512,
                resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
                upsample_kernel_sizes: vec![20, 10, 6, 4],
                gen_istft_n_fft: 0,
                gen_istft_hop_size: 0,
            },
            diffusion: DiffusionConfig {
                embedding_mask_proba: 0.1,
                transformer: DiffusionTransformerConfig {
                    num_layers: 3,
                    num_heads: 8,
                    head_features: 64,
                    multiplier: 2,
                },
                sigma_data: 0.19926648961191362,
                dist_mean: -3.0,
                dist_std: 1.0,
            },
            plbert_hidden: 768,
            plbert_heads: 12,
            plbert_layers: 12,
            plbert_intermediate: 2048,
            plbert_embedding_size: 128,
            plbert_vocab: 178,
            plbert_max_position: 512,
            plbert_num_hidden_groups: 1,
            plbert_inner_group_num: 1,
        }
    }
}
