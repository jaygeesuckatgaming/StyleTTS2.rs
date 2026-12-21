//! Local Whisper speech-to-text in pure Rust using candle.
//!
//! Loads a Hugging Face `openai/whisper-*` checkpoint (`config.json`,
//! `tokenizer.json`, `model.safetensors`) and runs greedy decoding. The same
//! `candle-core` device (CPU or CUDA) as the StyleTTS2 model is used.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as m, audio, Config};
use std::path::Path;
use tokenizers::Tokenizer;

pub mod streaming;

const MEL_FILTERS_80_BYTES: &[u8] = include_bytes!("../assets/melfilters.bytes");
const MEL_FILTERS_128_BYTES: &[u8] = include_bytes!("../assets/melfilters128.bytes");

/// Selects the mel filter bank matching `config.num_mel_bins` (80 for
/// whisper-base/small/medium and their distil variants, 128 for large-v3 and
/// distil-large-v3).
fn load_mel_filters(num_mel_bins: usize) -> Result<Vec<f32>> {
    let bytes = match num_mel_bins {
        80 => MEL_FILTERS_80_BYTES,
        128 => MEL_FILTERS_128_BYTES,
        other => bail!("unsupported num_mel_bins={other} (supported: 80, 128)"),
    };
    if bytes.len() != num_mel_bins * 201 * 4 {
        bail!(
            "mel filter bank size mismatch for num_mel_bins={num_mel_bins}: {} bytes",
            bytes.len()
        );
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn token_id(tokenizer: &Tokenizer, token: &str) -> Option<u32> {
    tokenizer.token_to_id(token)
}

pub struct WhisperRecognizer {
    model: m::model::Whisper,
    tokenizer: Tokenizer,
    config: Config,
    device: Device,
    mel_filters: Vec<f32>,
    /// Precomputed logits bias: -inf for tokens suppressed by the model config.
    suppress: Tensor,
    /// Extra bias applied only on the first decoding step (`begin_suppress_tokens`).
    begin_suppress: Option<Tensor>,
    sot_token: u32,
    eot_token: u32,
    transcribe_token: Option<u32>,
    no_timestamps_token: Option<u32>,
    language_token: Option<u32>,
    multilingual: bool,
}

impl WhisperRecognizer {
    /// Loads a Hugging Face Whisper checkpoint directory on `device`.
    /// `language` is only used for multilingual models (e.g. "en"); ignore for `*.en`.
    pub fn load(model_dir: &Path, device: &Device, language: Option<&str>) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(&config_path)
                .with_context(|| format!("reading {}", config_path.display()))?,
        )
        .with_context(|| format!("parsing {}", config_path.display()))?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow!("loading {}: {e}", tokenizer_path.display()))?;

        let weights_path = model_dir.join("model.safetensors");
        let tensors = candle_core::safetensors::load(&weights_path, device)
            .with_context(|| format!("loading {}", weights_path.display()))?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
        let model = m::model::Whisper::load(&vb, config.clone())?;

        let sot_token = token_id(&tokenizer, m::SOT_TOKEN)
            .ok_or_else(|| anyhow!("tokenizer has no {}", m::SOT_TOKEN))?;
        let eot_token = token_id(&tokenizer, m::EOT_TOKEN)
            .ok_or_else(|| anyhow!("tokenizer has no {}", m::EOT_TOKEN))?;
        let transcribe_token = token_id(&tokenizer, m::TRANSCRIBE_TOKEN);
        let no_timestamps_token = token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN);
        let multilingual = transcribe_token.is_some() && config.vocab_size >= 51865;
        let language_token = if multilingual {
            let lang = language.unwrap_or("en").to_lowercase();
            let tok = format!("<|{lang}|>");
            Some(
                token_id(&tokenizer, &tok)
                    .ok_or_else(|| anyhow!("tokenizer has no language token {tok}"))?,
            )
        } else {
            None
        };

        let suppress_vec: Vec<f32> = (0..config.vocab_size as u32)
            .map(|i| {
                if config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let suppress = Tensor::from_vec(suppress_vec, config.vocab_size, device)?;

        // begin_suppress_tokens from generation_config.json / config.json (if present)
        let gen_cfg_path = model_dir.join("generation_config.json");
        let begin_suppress_ids: Option<Vec<u32>> = std::fs::read_to_string(&gen_cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                v.get("begin_suppress_tokens").and_then(|b| {
                    b.as_array().map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as u32))
                            .collect()
                    })
                })
            })
            .or_else(|| {
                // whisper-base.en config.json carries begin_suppress_tokens too
                serde_json::from_str::<serde_json::Value>(
                    &std::fs::read_to_string(&config_path).ok()?,
                )
                .ok()?
                .get("begin_suppress_tokens")
                .and_then(|b| {
                    b.as_array().map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as u32))
                            .collect()
                    })
                })
            });
        let begin_suppress = match begin_suppress_ids {
            Some(ids) if !ids.is_empty() => {
                let v: Vec<f32> = (0..config.vocab_size as u32)
                    .map(|i| {
                        if ids.contains(&i) {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                    .collect();
                Some(Tensor::from_vec(v, config.vocab_size, device)?)
            }
            _ => None,
        };

        let mel_filters = load_mel_filters(config.num_mel_bins)?;
        Ok(Self {
            model,
            tokenizer,
            config,
            device: device.clone(),
            mel_filters,
            suppress,
            begin_suppress,
            sot_token,
            eot_token,
            transcribe_token,
            no_timestamps_token,
            language_token,
            multilingual,
        })
    }

    pub fn is_multilingual(&self) -> bool {
        self.multilingual
    }

    fn is_text_token(&self, id: u32) -> bool {
        self.tokenizer
            .id_to_token(id)
            .map(|token| !token.starts_with("<|"))
            .unwrap_or(false)
    }

    /// Decodes text token IDs (skipping special tokens) to trimmed text.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        let text = self
            .tokenizer
            .decode(tokens, true)
            .map_err(|e| anyhow!("whisper tokenizer decode: {e}"))?;
        Ok(text.trim().to_string())
    }

    /// Transcribes mono 16 kHz f32 audio (padded/truncated to 30 s) to text.
    pub fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String> {
        let (_, text) = self.transcribe_tokens(audio_16k, None)?;
        Ok(text)
    }

    /// Transcribes a window and returns the generated text tokens together
    /// with the decoded text. `initial_prompt` is optional preceding context
    /// (used by the streaming processor when an old audio buffer is trimmed).
    pub fn transcribe_tokens(
        &mut self,
        audio_16k: &[f32],
        initial_prompt: Option<&str>,
    ) -> Result<(Vec<u32>, String)> {
        if audio_16k.is_empty() {
            return Ok((Vec::new(), String::new()));
        }
        // Whisper processes 30 s windows; cap the input at 30 s.
        let mut samples = audio_16k;
        let max_samples = m::CHUNK_LENGTH * m::SAMPLE_RATE;
        if samples.len() > max_samples {
            samples = &samples[..max_samples];
        }
        let mel = audio::pcm_to_mel(&self.config, samples, &self.mel_filters);
        let n_frames = mel.len() / self.config.num_mel_bins;
        let mel = Tensor::from_vec(mel, (1, self.config.num_mel_bins, n_frames), &self.device)?;

        let audio_features = self.model.encoder.forward(&mel, true)?;
        let mut tokens: Vec<u32> = vec![self.sot_token];
        if let Some(lang) = self.language_token {
            tokens.push(lang);
        }
        if let (Some(t), true) = (self.transcribe_token, self.multilingual) {
            tokens.push(t);
        } else if let Some(t) = self.transcribe_token {
            tokens.push(t);
        }
        if let Some(nt) = self.no_timestamps_token {
            tokens.push(nt);
        }
        let prefix_len = tokens.len();
        if let Some(prompt) = initial_prompt.map(str::trim).filter(|p| !p.is_empty()) {
            // Match OpenAI Whisper: prompts are encoded with a leading space so
            // the first token carries a word boundary.
            let encoded = self
                .tokenizer
                .encode(format!(" {prompt}"), false)
                .map_err(|e| anyhow!("whisper tokenizer encode prompt: {e}"))?;
            let mut ids: Vec<u32> = encoded
                .get_ids()
                .iter()
                .copied()
                .filter(|id| self.is_text_token(*id))
                .collect();
            // Whisper's context is 448 positions; keep the prompt short and use
            // the most recent words.
            const MAX_PROMPT_TOKENS: usize = 96;
            if ids.len() > MAX_PROMPT_TOKENS {
                ids = ids[ids.len() - MAX_PROMPT_TOKENS..].to_vec();
            }
            tokens.extend(ids);
        }
        let sample_len = self
            .config
            .max_target_positions
            .saturating_sub(tokens.len())
            .min(self.config.max_target_positions / 2)
            .max(1);

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let ys = self
                .model
                .decoder
                .forward(&tokens_t, &audio_features, i == 0)?;
            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;
            let logits = logits.broadcast_add(&self.suppress)?;
            let logits = if i == 0 {
                match &self.begin_suppress {
                    Some(bs) => logits.broadcast_add(bs)?,
                    None => logits,
                }
            } else {
                logits
            };
            let logits_cpu = logits.to_device(&Device::Cpu)?;
            let logits_v = logits_cpu.to_vec1::<f32>()?;
            let next_token = logits_v
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(self.eot_token);
            if next_token == self.eot_token {
                break;
            }
            tokens.push(next_token);
        }
        let generated: Vec<u32> = tokens[prefix_len..]
            .iter()
            .copied()
            .filter(|id| self.is_text_token(*id))
            .collect();
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("whisper tokenizer decode: {e}"))?;
        Ok((generated, text.trim().to_string()))
    }
}

/// Transcribes audio using a caller-provided resampler to 16 kHz.
pub fn transcribe_with<F>(
    rec: &mut WhisperRecognizer,
    samples: &[f32],
    sample_rate: u32,
    resample: F,
) -> Result<String>
where
    F: FnOnce(&[f32], u32, u32) -> Result<Vec<f32>>,
{
    if sample_rate == 16000 {
        rec.transcribe(samples)
    } else {
        let resampled = resample(samples, sample_rate, 16000)?;
        rec.transcribe(&resampled)
    }
}
