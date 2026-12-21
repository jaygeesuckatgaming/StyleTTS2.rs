//! `styletts2-rs` command line interface.

mod fetch;
mod serve;
mod voice;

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

    /// Device to run on: auto (cuda if available), cpu, cuda, cuda:N, metal
    #[arg(long, global = true, default_value = "auto")]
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
    /// Synthesize speech, play it from memory immediately, and optionally save a 24 kHz WAV
    Synth {
        #[arg(long)]
        text: String,
        /// Reference voice wav used to clone the timbre/pitch (librosa-compatible pre-processing)
        #[arg(long)]
        reference: Option<PathBuf>,
        /// Optional WAV output path (synthesis itself happens entirely in RAM)
        #[arg(long, short)]
        out: Option<PathBuf>,
        /// Do not play the synthesized audio through the default output device
        #[arg(long)]
        no_play: bool,
        /// Output device name substring for playback (default: system default output)
        #[arg(long)]
        output_device: Option<String>,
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
        /// Output volume multiplier applied before saving/playing (1.0 = unchanged, 2.0 = +6 dB)
        #[arg(long, default_value_t = 1.0)]
        volume: f32,
        /// Precomputed style JSON (from the `style` subcommand); alternative to --reference
        #[arg(long)]
        style_file: Option<PathBuf>,
    },
    /// Optional: download Whisper + StyleTTS2 models (requires internet) and convert them
    FetchModels {
        /// Directory for the Whisper model files
        #[arg(long, default_value = "models/whisper-base.en")]
        whisper_dir: PathBuf,
        /// Re-download and re-convert even if the files already exist
        #[arg(long)]
        force: bool,
    },
    /// Run the watcher.py-compatible HTTP server (/tts, /settings)
    Serve {
        /// Path to settings.ini (same schema as watcher.py)
        #[arg(long, default_value = "settings.ini")]
        settings: PathBuf,
        /// Directory for server_output.wav (default: ./tts_output)
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Live voice changer: microphone -> Whisper transcription -> StyleTTS2 voice output
    Voice {
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        style_file: Option<PathBuf>,
        /// Whisper checkpoint directory (config.json, tokenizer.json, model.safetensors)
        #[arg(long, default_value = "models/whisper-base.en")]
        whisper_dir: PathBuf,
        /// Language for multilingual Whisper models (ignored for *.en models)
        #[arg(long)]
        language: Option<String>,
        /// Microphone device name substring (default: system default input)
        #[arg(long)]
        input_device: Option<String>,
        /// Output device name substring for playback (default: system default output)
        #[arg(long)]
        output_device: Option<String>,
        /// List audio input/output devices and exit
        #[arg(long)]
        list_devices: bool,
        /// Energy VAD threshold in dBFS
        #[arg(long, allow_hyphen_values = true, default_value_t = -45.0)]
        vad_db: f32,
        /// Silence duration (ms) that ends an utterance
        #[arg(long, default_value_t = 800)]
        silence_ms: u64,
        /// Minimum speech duration (ms) to accept an utterance
        #[arg(long, default_value_t = 250)]
        min_speech_ms: u64,
        /// Maximum utterance duration (s) before forced processing
        #[arg(long, default_value_t = 20.0)]
        max_utterance_s: f32,
        /// Style diffusion steps
        #[arg(long, default_value_t = 10)]
        steps: usize,
        /// Classifier-free guidance scale
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
        #[arg(long, default_value_t = 0.7)]
        beta: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Output volume multiplier applied before playback/saving (1.0 = unchanged, 2.0 = +6 dB)
        #[arg(long, default_value_t = 1.0)]
        volume: f32,
        /// Save every utterance wav + transcript into this directory
        #[arg(long)]
        save_dir: Option<PathBuf>,
        /// Stop after processing one utterance
        #[arg(long)]
        once: bool,
        /// Test mode: process this WAV file through the STT -> TTS -> playback pipeline instead of the microphone
        #[arg(long)]
        test_wav: Option<PathBuf>,
        /// Do not play the synthesized audio
        #[arg(long)]
        no_play: bool,
        /// Disable streaming and use the old wait-for-utterance-end pipeline
        #[arg(long)]
        batch: bool,
        /// Play committed chunks immediately while still listening
        /// (headphones recommended; speakers can feed the output back into the mic)
        #[arg(long)]
        full_duplex: bool,
        /// Minimum new audio before a streaming Whisper update (ms)
        #[arg(long, default_value_t = 600)]
        min_chunk_ms: u64,
        /// Maximum tokens per streaming StyleTTS2 synthesis chunk
        #[arg(long, default_value_t = 48)]
        chunk_tokens: usize,
        /// Flush a committed phrase for pre-synthesis after this many words
        #[arg(long, default_value_t = 8)]
        chunk_words: usize,
    },
    /// Print checkpoint / configuration information
    Info,
}

fn device_from_str(s: &str) -> Result<Device> {
    let new_cuda = |idx: usize| -> Result<Device> {
        #[cfg(feature = "cuda")]
        {
            Device::new_cuda(idx).with_context(|| format!("initializing CUDA device {idx}"))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = idx;
            bail!(
                "this build was compiled without the 'cuda' feature; rebuild with --features cuda"
            )
        }
    };
    match s {
        "cpu" => Ok(Device::Cpu),
        "cuda" => new_cuda(0),
        s if s.starts_with("cuda:") => {
            let idx: usize = s[5..].parse().context("invalid CUDA device index")?;
            new_cuda(idx)
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).context("initializing Metal device 0")
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("this build was compiled without the 'metal' feature")
            }
        }
        "auto" => match new_cuda(0) {
            Ok(dev) => Ok(dev),
            Err(_) => {
                eprintln!("CUDA device unavailable, falling back to CPU");
                Ok(Device::Cpu)
            }
        },
        other => bail!("unsupported device '{other}' (expected auto, cpu, cuda, cuda:N or metal)"),
    }
}

fn describe_device(device: &Device) -> String {
    match device {
        Device::Cpu => "cpu".to_string(),
        Device::Cuda(_) => "cuda".to_string(),
        Device::Metal(_) => "metal".to_string(),
    }
}

fn style_to_json(t: &candle_core::Tensor) -> Result<String> {
    let v = t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(serde_json::to_string(&v)?)
}

fn style_from_json(s: &str, device: &Device) -> Result<candle_core::Tensor> {
    let v: Vec<f32> = serde_json::from_str(s)?;
    if v.len() != 256 {
        bail!("style JSON must contain 256 floats, found {}", v.len());
    }
    Ok(candle_core::Tensor::from_vec(v, (1, 256), device)?)
}

/// Applies a linear output gain and hard-limits to [-1, 1].
fn apply_volume(samples: &mut [f32], gain: f32) {
    if (gain - 1.0).abs() > 1e-6 {
        let g = gain.max(0.0);
        for sample in samples.iter_mut() {
            *sample = (*sample * g).clamp(-1.0, 1.0);
        }
    }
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
            no_play,
            output_device,
            steps,
            scale,
            alpha,
            beta,
            seed,
            volume,
            style_file,
        } => {
            let output_choice = match output_device.as_deref() {
                Some(needle) => {
                    let host = cpal::default_host();
                    Some(
                        voice::pick_output_device(&host, Some(needle))?.ok_or_else(|| {
                            anyhow::anyhow!("no output device matching '{needle}'")
                        })?,
                    )
                }
                None => None,
            };
            let t_load = std::time::Instant::now();
            let model =
                styletts2::StyleTts2Model::load(&cli.model_dir.join("model.safetensors"), &device)
                    .with_context(|| format!("loading model from {}", cli.model_dir.display()))?;
            let load_s = t_load.elapsed().as_secs_f64();

            let t_style = std::time::Instant::now();
            let style = if let Some(path) = style_file {
                let content = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading style file {}", path.display()))?;
                style_from_json(&content, &device)?
            } else {
                let reference = reference.as_ref().context(
                    "either --reference <voice.wav> or --style-file <style.json> is required",
                )?;
                styletts2::compute_style(&model, reference, &device)?
            };
            let style_s = t_style.elapsed().as_secs_f64();

            let opts = styletts2::SynthesizeOptions {
                diffusion_steps: steps,
                embedding_scale: scale,
                alpha,
                beta,
                trim_end: 50,
            };
            let mut noise = styletts2::rng::SeededNoise::new(seed);
            let t_synth = std::time::Instant::now();
            let mut wav = styletts2::synthesize(&model, &text, &style, &opts, &mut noise)?;
            let synth_s = t_synth.elapsed().as_secs_f64();
            apply_volume(&mut wav, volume);
            let audio_s = wav.len() as f64 / styletts2::audio::TARGET_SR as f64;
            println!(
                "synthesized {:.2}s of audio at {} Hz in {:.2}s (RTF {:.2}) | load {:.2}s, style {:.2}s | device={}",
                audio_s,
                styletts2::audio::TARGET_SR,
                synth_s,
                synth_s / audio_s.max(1e-6),
                load_s,
                style_s,
                describe_device(&device)
            );

            if let Some(out_path) = out {
                let t_write = std::time::Instant::now();
                styletts2::audio::write_wav(&out_path, &wav, styletts2::audio::TARGET_SR)?;
                println!(
                    "wrote {} ({:.2}s write)",
                    out_path.display(),
                    t_write.elapsed().as_secs_f64()
                );
            }

            if !no_play {
                // Play straight from the in-memory float samples (no file round-trip).
                let t_play = std::time::Instant::now();
                let mut stream_handle = match &output_choice {
                    Some(dev) => rodio::DeviceSinkBuilder::from_device(dev.clone())
                        .map_err(|e| anyhow::anyhow!("output device: {e}"))?
                        .open_stream()
                        .map_err(|e| anyhow::anyhow!("opening output stream: {e}"))?,
                    None => rodio::DeviceSinkBuilder::open_default_sink().context(
                        "opening default audio output device (use --no-play to disable playback)",
                    )?,
                };
                stream_handle.log_on_drop(false);
                let player = rodio::Player::connect_new(stream_handle.mixer());
                let source = rodio::buffer::SamplesBuffer::new(
                    std::num::NonZeroU16::new(1).unwrap(),
                    std::num::NonZeroU32::new(styletts2::audio::TARGET_SR).unwrap(),
                    wav,
                );
                player.append(source);
                player.sleep_until_end();
                println!("playback finished ({:.2}s)", t_play.elapsed().as_secs_f64());
            }
        }
        Cmd::FetchModels { whisper_dir, force } => {
            fetch::run_fetch_models(&cli.model_dir, &whisper_dir, force)?;
        }
        Cmd::Serve {
            settings,
            output_dir,
        } => {
            serve::run(&cli.model_dir, &device, &settings, output_dir)?;
        }
        Cmd::Voice {
            reference,
            style_file,
            whisper_dir,
            language,
            input_device,
            output_device,
            list_devices,
            vad_db,
            silence_ms,
            min_speech_ms,
            max_utterance_s,
            steps,
            scale,
            alpha,
            beta,
            seed,
            volume,
            save_dir,
            once,
            test_wav,
            no_play,
            batch,
            full_duplex,
            min_chunk_ms,
            chunk_tokens,
            chunk_words,
        } => {
            let args = voice::VoiceArgs {
                model_dir: cli.model_dir.clone(),
                device,
                reference,
                style_file,
                whisper_dir,
                language,
                input_device,
                output_device,
                list_devices,
                vad_db,
                silence_ms,
                min_speech_ms,
                max_utterance_s,
                opts: styletts2::SynthesizeOptions {
                    diffusion_steps: steps,
                    embedding_scale: scale,
                    alpha,
                    beta,
                    trim_end: 50,
                },
                seed,
                volume,
                save_dir,
                once,
                test_wav,
                no_play,
                batch,
                full_duplex,
                min_chunk_ms,
                chunk_tokens,
                chunk_words,
            };
            voice::run(args)?;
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
