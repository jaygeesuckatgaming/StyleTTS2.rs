//! `styletts2-rs voice` — live microphone -> Whisper transcription -> StyleTTS2
//! voice output loop.
//!
//! Flow: capture mono microphone audio (cpal) -> energy VAD segments utterances ->
//! resample to 16 kHz -> local Whisper (candle, GPU or CPU) -> StyleTTS2 synthesis
//! with the chosen reference voice -> playback through the output device.
//!
//! Half-duplex: incoming mic audio is ignored/drained while an utterance is being
//! transcribed, synthesized and played, so the output does not re-trigger the mic.

use anyhow::{anyhow, Context, Result};
use candle_core::{Device, Tensor};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};
use styletts2::{StyleTts2Model, SynthesizeOptions};
use whisper_local::WhisperRecognizer;

fn device_name(d: &cpal::Device) -> String {
    d.description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| "<unknown>".into())
}

pub struct VoiceArgs {
    pub model_dir: PathBuf,
    pub device: Device,
    pub reference: Option<PathBuf>,
    pub style_file: Option<PathBuf>,
    pub whisper_dir: PathBuf,
    pub language: Option<String>,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub list_devices: bool,
    pub vad_db: f32,
    pub silence_ms: u64,
    pub min_speech_ms: u64,
    pub max_utterance_s: f32,
    pub opts: SynthesizeOptions,
    pub seed: u64,
    /// Linear output volume multiplier applied before playback/saving.
    pub volume: f32,
    pub save_dir: Option<PathBuf>,
    pub once: bool,
    pub test_wav: Option<PathBuf>,
    pub no_play: bool,
}

fn list_devices() -> Result<()> {
    let host = cpal::default_host();
    println!("Input devices:");
    for (i, d) in host.input_devices()?.enumerate() {
        println!("  [{i}] {}", device_name(&d));
    }
    println!("Output devices:");
    for (i, d) in host.output_devices()?.enumerate() {
        println!("  [{i}] {}", device_name(&d));
    }
    Ok(())
}

fn pick_input_device(host: &cpal::Host, needle: Option<&str>) -> Result<cpal::Device> {
    match needle {
        None => host
            .default_input_device()
            .ok_or_else(|| anyhow!("no default input device")),
        Some(needle) => {
            let needle_l = needle.to_lowercase();
            let devices: Vec<cpal::Device> = host.input_devices()?.collect();
            let names: Vec<String> = devices.iter().map(device_name).collect();
            devices
                .into_iter()
                .zip(names.iter())
                .find(|(_, name)| name.to_lowercase().contains(&needle_l))
                .map(|(d, _)| d)
                .ok_or_else(|| anyhow!("no input device matching '{needle}'. Available: {names:?}"))
        }
    }
}

fn pick_output_device(host: &cpal::Host, needle: Option<&str>) -> Result<Option<cpal::Device>> {
    match needle {
        None => Ok(None),
        Some(needle) => {
            let needle_l = needle.to_lowercase();
            let devices: Vec<cpal::Device> = host.output_devices()?.collect();
            let names: Vec<String> = devices.iter().map(device_name).collect();
            let found = devices
                .into_iter()
                .zip(names.iter())
                .find(|(_, name)| name.to_lowercase().contains(&needle_l))
                .map(|(d, _)| d)
                .ok_or_else(|| {
                    anyhow!("no output device matching '{needle}'. Available: {names:?}")
                })?;
            Ok(Some(found))
        }
    }
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    tx: Sender<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: SizedSample + Sample,
    f32: Sample + FromSample<T>,
{
    let last_warn = std::sync::Arc::new(std::sync::Mutex::new(
        Instant::now() - Duration::from_secs(60),
    ));
    let err_fn = move |err: cpal::Error| {
        match err.kind() {
            // WASAPI shared-mode capture occasionally reports a buffer
            // overrun/underrun (e.g. while the GPU is busy); the stream keeps
            // running, so report it as a rate-limited warning instead of a
            // fatal-looking error.
            cpal::ErrorKind::Xrun => {
                if let Ok(mut last) = last_warn.lock() {
                    if last.elapsed() >= Duration::from_secs(10) {
                        *last = Instant::now();
                        println!(
                            "[warn] microphone glitch (buffer overrun/underrun) - audio continues"
                        );
                    }
                }
            }
            cpal::ErrorKind::DeviceChanged => {
                println!("[warn] input device changed: {err}");
            }
            _ => eprintln!("input stream error: {err}"),
        }
    };
    let stream = device.build_input_stream(
        config.clone(),
        move |data: &[T], _: &_| {
            let ch = channels.max(1);
            let mut mono = Vec::with_capacity(data.len() / ch);
            for frame in data.chunks(ch) {
                let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
                mono.push(sum / frame.len() as f32);
            }
            let _ = tx.send(mono);
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}

fn start_capture(device: &cpal::Device) -> Result<(Receiver<Vec<f32>>, cpal::Stream, u32)> {
    let supported = device
        .default_input_config()
        .context("querying default input config")?;
    let sample_rate = supported.sample_rate();
    let channels = supported.channels() as usize;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let stream = match format {
        SampleFormat::F32 => build_input_stream::<f32>(device, &config, channels, tx)?,
        SampleFormat::I16 => build_input_stream::<i16>(device, &config, channels, tx)?,
        SampleFormat::U16 => build_input_stream::<u16>(device, &config, channels, tx)?,
        SampleFormat::I32 => build_input_stream::<i32>(device, &config, channels, tx)?,
        other => return Err(anyhow!("unsupported input sample format {other}")),
    };
    stream.play().context("starting input stream")?;
    Ok((rx, stream, sample_rate))
}

fn rms_db(frame: &[f32]) -> f32 {
    let sum: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = (sum / frame.len().max(1) as f64).sqrt();
    (20.0 * (rms + 1e-10).log10()) as f32
}

fn drain(rx: &Receiver<Vec<f32>>) {
    while rx.try_recv().is_ok() {}
}

fn play_samples(samples: &[f32], output_device: Option<&cpal::Device>) -> Result<()> {
    let mut sink = match output_device {
        Some(dev) => rodio::DeviceSinkBuilder::from_device(dev.clone())
            .map_err(|e| anyhow!("output device: {e}"))?
            .open_stream()
            .map_err(|e| anyhow!("opening output stream: {e}"))?,
        None => rodio::DeviceSinkBuilder::open_default_sink()
            .map_err(|e| anyhow!("opening default output device: {e}"))?,
    };
    sink.log_on_drop(false);
    let player = rodio::Player::connect_new(sink.mixer());
    let source = rodio::buffer::SamplesBuffer::new(
        std::num::NonZeroU16::new(1).unwrap(),
        std::num::NonZeroU32::new(styletts2::audio::TARGET_SR).unwrap(),
        samples.to_vec(),
    );
    player.append(source);
    player.sleep_until_end();
    Ok(())
}

struct Pipeline {
    tts_model: StyleTts2Model,
    _tts_device: Device,
    ref_style: Tensor,
    whisper: WhisperRecognizer,
    args: VoiceArgs,
    output_device: Option<cpal::Device>,
    utterance_count: usize,
}

impl Pipeline {
    fn handle_utterance(&mut self, mic_samples: &[f32], mic_sr: u32) -> Result<()> {
        let resampled = if mic_sr == 16000 {
            mic_samples.to_vec()
        } else {
            styletts2::audio::resample(mic_samples, mic_sr, 16000)?
        };
        println!(
            "\n[mic] utterance: {:.2}s captured ({} samples @ {} Hz)",
            mic_samples.len() as f64 / mic_sr as f64,
            mic_samples.len(),
            mic_sr
        );
        let t0 = Instant::now();
        let text = self.whisper.transcribe(&resampled)?;
        let stt_s = t0.elapsed().as_secs_f64();
        if text.trim().is_empty() {
            println!("[stt {stt_s:.2}s] <no speech recognized>");
            return Ok(());
        }
        println!("[stt {stt_s:.2}s] {text}");

        let mut noise = styletts2::rng::SeededNoise::new(self.args.seed);
        let t1 = Instant::now();
        let mut wav = styletts2::synthesize(
            &self.tts_model,
            &text,
            &self.ref_style,
            &self.args.opts,
            &mut noise,
        )?;
        let synth_s = t1.elapsed().as_secs_f64();
        if (self.args.volume - 1.0).abs() > 1e-6 {
            let g = self.args.volume.max(0.0);
            for sample in wav.iter_mut() {
                *sample = (*sample * g).clamp(-1.0, 1.0);
            }
        }
        let audio_s = wav.len() as f64 / styletts2::audio::TARGET_SR as f64;
        println!(
            "[tts {synth_s:.2}s] {audio_s:.2}s audio (RTF {:.2})",
            synth_s / audio_s.max(1e-6)
        );

        self.utterance_count += 1;
        if let Some(dir) = &self.args.save_dir {
            std::fs::create_dir_all(dir).ok();
            let wav_path = dir.join(format!("utterance_{:04}.wav", self.utterance_count));
            styletts2::audio::write_wav(&wav_path, &wav, styletts2::audio::TARGET_SR)?;
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("transcripts.txt"))?;
            writeln!(f, "{:04}: {}", self.utterance_count, text)?;
            println!("saved {} and appended transcript", wav_path.display());
        }

        if self.args.no_play {
            println!("[play] skipped (--no-play)");
        } else {
            let t2 = Instant::now();
            play_samples(&wav, self.output_device.as_ref())?;
            println!("[play] finished in {:.2}s", t2.elapsed().as_secs_f64());
        }
        Ok(())
    }
}

pub fn run(args: VoiceArgs) -> Result<()> {
    if args.list_devices {
        return list_devices();
    }
    let host = cpal::default_host();
    let (input_device, output_device, input_name) = if args.test_wav.is_some() {
        (
            None,
            pick_output_device(&host, args.output_device.as_deref())?,
            "<test wav>".to_string(),
        )
    } else {
        let input = pick_input_device(&host, args.input_device.as_deref())?;
        let name = device_name(&input);
        let output = pick_output_device(&host, args.output_device.as_deref())?;
        (Some(input), output, name)
    };
    println!("input device : {input_name}");
    if let Some(d) = &output_device {
        println!("output device: {}", device_name(d));
    } else {
        println!("output device: <system default>");
    }

    // --- StyleTTS2 model + reference style (loaded once)
    let t0 = Instant::now();
    let tts_model = StyleTts2Model::load(&args.model_dir.join("model.safetensors"), &args.device)
        .with_context(|| {
        format!("loading StyleTTS2 model from {}", args.model_dir.display())
    })?;
    let ref_style = if let Some(path) = &args.style_file {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("reading style file {}", path.display()))?;
        let v: Vec<f32> = serde_json::from_str(&content)?;
        if v.len() != 256 {
            return Err(anyhow!(
                "style JSON must contain 256 floats, got {}",
                v.len()
            ));
        }
        Tensor::from_vec(v, (1, 256), &args.device)?
    } else {
        let reference = args.reference.as_ref().ok_or_else(|| {
            anyhow!("either --reference <voice.wav> or --style-file <style.json> is required")
        })?;
        styletts2::compute_style(&tts_model, reference, &args.device)?
    };
    println!("StyleTTS2 ready in {:.2}s", t0.elapsed().as_secs_f64());

    // --- Whisper model (loaded once)
    let t1 = Instant::now();
    let whisper =
        WhisperRecognizer::load(&args.whisper_dir, &args.device, args.language.as_deref())
            .with_context(|| {
                format!("loading Whisper model from {}", args.whisper_dir.display())
            })?;
    println!("Whisper ready in {:.2}s", t1.elapsed().as_secs_f64());

    let test_wav = args.test_wav.clone();
    let mut pipeline = Pipeline {
        tts_model,
        _tts_device: args.device.clone(),
        ref_style,
        whisper,
        args,
        output_device,
        utterance_count: 0,
    };

    if let Some(wav_path) = test_wav {
        let samples = styletts2::audio::load_wav_mono(&wav_path, Some(16000))?;
        println!(
            "test mode: processing {} ({:.2}s @ 16 kHz)",
            wav_path.display(),
            samples.len() as f64 / 16000.0
        );
        pipeline.handle_utterance(&samples, 16000)?;
        return Ok(());
    }

    let input_device = input_device.expect("input device is present outside test mode");
    let (rx, _stream, sample_rate) = start_capture(&input_device)?;
    println!(
        "listening on '{input_name}' @ {sample_rate} Hz (vad {:.0} dBFS, silence {} ms, min speech {} ms, max {:.0}s)",
        pipeline.args.vad_db, pipeline.args.silence_ms, pipeline.args.min_speech_ms, pipeline.args.max_utterance_s
    );
    println!("speak into the microphone; press Ctrl+C to stop\n");

    // VAD state (20 ms frames)
    let frame_ms = 20u64;
    let sr = sample_rate;
    let frame_len = ((sr as u64 * frame_ms / 1000).max(1)) as usize;
    let pre_roll_frames = 15usize; // 300 ms pre-roll
    let silence_limit_frames =
        ((pipeline.args.silence_ms + frame_ms - 1) / frame_ms).max(1) as usize;
    let min_speech_frames =
        ((pipeline.args.min_speech_ms + frame_ms - 1) / frame_ms).max(1) as usize;
    let max_frames =
        ((pipeline.args.max_utterance_s * 1000.0 / frame_ms as f32).ceil()).max(1.0) as usize;

    let mut pending: Vec<f32> = Vec::new();
    let mut pre_roll: Vec<Vec<f32>> = Vec::new();
    let mut in_speech = false;
    let mut utterance: Vec<f32> = Vec::new();
    let mut silence_frames = 0usize;
    let mut speech_frames = 0usize;
    let mut utterance_frames = 0usize;

    'outer: while let Ok(chunk) = rx.recv() {
        pending.extend_from_slice(&chunk);
        while pending.len() >= frame_len {
            let frame: Vec<f32> = pending.drain(..frame_len).collect();
            let level = rms_db(&frame);
            if !in_speech {
                if level > pipeline.args.vad_db {
                    in_speech = true;
                    utterance.clear();
                    for f in pre_roll.drain(..) {
                        utterance.extend_from_slice(&f);
                    }
                    utterance.extend_from_slice(&frame);
                    utterance_frames = pre_roll_frames.min(utterance.len() / frame_len) + 1;
                    speech_frames = 1;
                    silence_frames = 0;
                } else {
                    pre_roll.push(frame);
                    if pre_roll.len() > pre_roll_frames {
                        pre_roll.remove(0);
                    }
                }
            } else {
                utterance.extend_from_slice(&frame);
                utterance_frames += 1;
                if level > pipeline.args.vad_db {
                    speech_frames += 1;
                    silence_frames = 0;
                } else {
                    silence_frames += 1;
                }
                let end_of_utterance =
                    silence_frames >= silence_limit_frames || utterance_frames >= max_frames;
                if end_of_utterance {
                    let enough_speech = speech_frames >= min_speech_frames;
                    let captured = std::mem::take(&mut utterance);
                    in_speech = false;
                    utterance_frames = 0;
                    speech_frames = 0;
                    silence_frames = 0;
                    pre_roll.clear();
                    pending.clear();
                    if enough_speech {
                        if let Err(e) = pipeline.handle_utterance(&captured, sr) {
                            eprintln!("utterance error: {e:#}");
                        }
                        // Ignore anything the mic picked up while we were speaking.
                        drain(&rx);
                        std::thread::sleep(Duration::from_millis(250));
                        drain(&rx);
                        if pipeline.args.once {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
