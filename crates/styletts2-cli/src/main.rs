//! `styletts2-rs` command line interface.

use anyhow::{bail, Context, Result};
use candle_core::Device;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "styletts2-rs",
    version,
    about = "StyleTTS 2 inference in Rust (LibriTTS multispeaker checkpoint)"
)]
struct Cli {
    /// Directory with model.safetensors (converted by tools/convert_weights.py)
    #[arg(long, global = true, default_value = "models/styletts2-libritts")]
    model_dir: PathBuf,

    /// Device to run on: cpu
    #[arg(long, global = true, default_value = "cpu")]
    device: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Phonemize text like StyleTTS2's front-end (IPA, tokens, ids)
    Phonemize {
        text: String,
        /// Print JSON instead of a human readable summary
        #[arg(long)]
        json: bool,
    },
    /// Compute a reference-voice style vector and optionally save it as JSON
    Style {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Synthesize speech to a 24 kHz mono WAV file
    Synth {
        #[arg(long)]
        text: String,
        /// Reference voice wav used to clone the timbre/pitch (librosa-compatible pre-processing)
        #[arg(long)]
        reference: PathBuf,
        #[arg(long, short)]
        out: PathBuf,
        /// Style diffusion steps (watcher.py default: 10)
        #[arg(long, default_value_t = 10)]
        steps: usize,
        /// Classifier-free guidance scale (watcher.py default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// Reference style blending alpha (watcher.py default: 0.05)
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
        /// Style blending beta (watcher.py default: 0.7)
        #[arg(long, default_value_t = 0.7)]
        beta: f64,
        /// Random seed for diffusion and decoder noise
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional precomputed style JSON (from the `style` subcommand)
        #[arg(long)]
        style_file: Option<PathBuf>,
    },
    /// Print checkpoint / configuration information
    Info,
}

fn device_from_str(s: &str) -> Result<Device> {
    match s {
        "cpu" => Ok(Device::Cpu),
        other => bail!("unsupported device '{other}' (this build only enables CPU; rebuild candle with cuda/metal features to add GPU)"),
    }
}

fn style_to_json(t: &candle_core::Tensor) -> Result<String> {
    let v = t.flatten_all()?.to_vec1::<f32>()?;
    Ok(serde_json::to_string(&v)?)
}

fn style_from_json(s: &str, device: &Device) -> Result<candle_core::Tensor> {
    let v: Vec<f32> = serde_json::from_str(s)?;
    if v.len() != 256 {
        bail!("style JSON must contain 256 floats, found {}", v.len());
    }
    Ok(candle_core::Tensor::from_vec(v, (1, 256), device)?)
}

fn main() -> Result<()> {
    styletts2_phonemize::auto_detect_data_dir();
    let cli = Cli::parse();
    let device = device_from_str(&cli.device)?;

    match cli.cmd {
        Cmd::Phonemize { text, json } => {
            let ipa = styletts2_phonemize::phonemize(&text)?;
            let joined = styletts2_phonemize::phonemize_for_styletts2(&text)?;
            let ids = styletts2_phonemize::symbols::encode_for_styletts2(&joined);
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "text": text, "ipa": ipa, "joined": joined, "ids": ids
                    })
                );
            } else {
                println!("ipa   : {ipa}");
                println!("tokens: {joined}");
                println!("ids   : {ids:?}");
            }
        }
        Cmd::Style { reference, out } => {
            let model =
                styletts2::StyleTts2Model::load(&cli.model_dir.join("model.safetensors"), &device)
                    .with_context(|| format!("loading model from {}", cli.model_dir.display()))?;
            let style = styletts2::compute_style(&model, &reference, &device)?;
            let json = style_to_json(&style)?;
            if let Some(p) = out {
                std::fs::write(&p, &json)?;
                println!("wrote style vector to {}", p.display());
            } else {
                println!("{json}");
            }
        }
        Cmd::Synth {
            text,
            reference,
            out,
            steps,
            scale,
            alpha,
            beta,
            seed,
            style_file,
        } => {
            let model =
                styletts2::StyleTts2Model::load(&cli.model_dir.join("model.safetensors"), &device)
                    .with_context(|| format!("loading model from {}", cli.model_dir.display()))?;
            let style = if let Some(path) = style_file {
                let content = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading style file {}", path.display()))?;
                style_from_json(&content, &device)?
            } else {
                styletts2::compute_style(&model, &reference, &device)?
            };
            let opts = styletts2::SynthesizeOptions {
                diffusion_steps: steps,
                embedding_scale: scale,
                alpha,
                beta,
                trim_end: 50,
            };
            let mut noise = styletts2::rng::SeededNoise::new(seed);
            let wav = styletts2::synthesize(&model, &text, &style, &opts, &mut noise)?;
            styletts2::audio::write_wav(&out, &wav, styletts2::audio::TARGET_SR)?;
            println!(
                "wrote {} ({} samples, {:.2}s at {} Hz)",
                out.display(),
                wav.len(),
                wav.len() as f64 / styletts2::audio::TARGET_SR as f64,
                styletts2::audio::TARGET_SR
            );
        }
        Cmd::Info => {
            let cfg = styletts2::config::ModelConfig::libritts();
            println!("model_dir: {}", cli.model_dir.display());
            println!("checkpoint: yl4579/StyleTTS2-LibriTTS (epochs_2nd_00020)");
            println!(
                "decoder: {} upsample_rates={:?} kernels={:?}",
                cfg.decoder.r#type, cfg.decoder.upsample_rates, cfg.decoder.upsample_kernel_sizes
            );
            println!(
                "hidden_dim={} style_dim={} layers={} mel={} tokens={}",
                cfg.hidden_dim, cfg.style_dim, cfg.n_layer, cfg.n_mels, cfg.n_token
            );
            println!(
                "diffusion: layers={} heads={} head_features={} sigma_data={}",
                cfg.diffusion.transformer.num_layers,
                cfg.diffusion.transformer.num_heads,
                cfg.diffusion.transformer.head_features,
                cfg.diffusion.sigma_data
            );
            let model_path = cli.model_dir.join("model.safetensors");
            println!("weights present: {}", model_path.exists());
        }
    }
    Ok(())
}
