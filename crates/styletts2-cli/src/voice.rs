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
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};
use styletts2::rng::SeededNoise;
use styletts2::{StyleTts2Model, SynthesizeOptions};
use whisper_local::streaming::{StreamingAsr, StreamingConfig};
use whisper_local::WhisperRecognizer;

fn device_name(d: &cpal::Device) -> String {
    d.description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| "<unknown>".into())
}

#[derive(Clone)]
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
    /// Disable streaming and use the old wait-for-utterance-end pipeline.
    pub batch: bool,
    /// Play committed chunks immediately while still listening (headphones
    /// recommended; speakers can feed the synthesized voice back into the mic).
    pub full_duplex: bool,
    /// Minimum new audio before a streaming Whisper update (ms).
    pub min_chunk_ms: u64,
    /// Maximum tokens per StyleTTS2 streaming synthesis chunk.
    pub chunk_tokens: usize,
    /// Flush a committed phrase for pre-synthesis after this many words
    /// (sentence punctuation flushes earlier).
    pub chunk_words: usize,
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

pub(crate) fn pick_output_device(
    host: &cpal::Host,
    needle: Option<&str>,
) -> Result<Option<cpal::Device>> {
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
        *config,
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

// ---------------------------------------------------------------------------
// Streaming voice path (Whisper-Streaming-style LocalAgreement -> StyleTTS2)
// ---------------------------------------------------------------------------

enum WorkerCmd {
    StartTurn { turn: u64, sample_rate: u32 },
    Audio { turn: u64, samples: Vec<f32> },
    FinishTurn { turn: u64 },
    CancelTurn { turn: u64 },
}

enum WorkerEvent {
    Ready,
    Audio { samples: Vec<f32> },
    TurnDone,
    Error(String),
}

fn scale_volume(samples: &mut [f32], volume: f32) {
    if (volume - 1.0).abs() > 1e-6 {
        let g = volume.max(0.0);
        for sample in samples.iter_mut() {
            *sample = (*sample * g).clamp(-1.0, 1.0);
        }
    }
}

fn append_text(buf: &mut String, delta: &str) {
    let delta = delta.trim();
    if delta.is_empty() {
        return;
    }
    if !buf.is_empty()
        && !buf.ends_with(char::is_whitespace)
        && !delta.starts_with(|c: char| {
            matches!(
                c,
                '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '\'' | '"'
            )
        })
    {
        buf.push(' ');
    }
    buf.push_str(delta);
}

/// Pull the next phrase ready for TTS. Complete sentences flush as soon as
/// their terminal punctuation is committed; otherwise flush after `min_words`
/// words or when `final_flush` is true.
fn next_phrase(buf: &mut String, min_words: usize, final_flush: bool) -> Option<String> {
    if final_flush {
        let out = buf.trim().to_string();
        buf.clear();
        return if out.is_empty() { None } else { Some(out) };
    }
    // Look for sentence punctuation, avoiding decimals like 3.5.
    let chars: Vec<(usize, char)> = buf.char_indices().collect();
    let mut boundary: Option<usize> = None;
    for (k, (idx, c)) in chars.iter().enumerate() {
        if matches!(c, '.' | '!' | '?' | '\n') {
            let skip_decimal = *c == '.'
                && k > 0
                && k + 1 < chars.len()
                && chars[k - 1].1.is_ascii_digit()
                && chars[k + 1].1.is_ascii_digit();
            if !skip_decimal {
                boundary = Some(idx + c.len_utf8());
            }
        }
    }
    if let Some(start) = boundary {
        // Include closing punctuation/quotes immediately after the terminator.
        let mut close_end = start;
        for (idx, c) in buf[start..].char_indices() {
            if matches!(c, '"' | '\'' | ')' | ']') {
                close_end = start + idx + c.len_utf8();
            } else {
                break;
            }
        }
        let end = if buf[close_end..].starts_with(' ') {
            close_end + 1
        } else {
            close_end
        };
        let out = buf[..end].trim().to_string();
        let rest = buf[end..].trim_start().to_string();
        *buf = rest;
        if !out.is_empty() {
            return Some(out);
        }
    }
    if buf.split_whitespace().count() >= min_words.max(1) {
        // Prefer splitting at the last comma/clause inside a long run.
        let mut cut = buf.len();
        if let Some(pos) = buf.rfind([',', ';', ':']) {
            if buf[pos + 1..].split_whitespace().count() >= 3 {
                cut = pos + 1;
            }
        }
        let out = buf[..cut].trim().to_string();
        let rest = buf[cut..].trim_start().to_string();
        *buf = rest;
        if !out.is_empty() {
            return Some(out);
        }
    }
    None
}

struct StreamWorker {
    model: StyleTts2Model,
    ref_style: Tensor,
    streaming: StreamingAsr,
    args: VoiceArgs,
    evt_tx: Sender<WorkerEvent>,
    turn: u64,
    sample_rate: u32,
    active: bool,
    raw: Vec<f32>,
    last_asr_raw: usize,
    last_16k_len: usize,
    phrase: String,
    noise: SeededNoise,
    turn_wav: Vec<f32>,
    utterance_count: usize,
    last_partial_logged: String,
}

impl StreamWorker {
    fn new(args: VoiceArgs, evt_tx: Sender<WorkerEvent>) -> Result<Self> {
        let t0 = Instant::now();
        let model = StyleTts2Model::load(&args.model_dir.join("model.safetensors"), &args.device)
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
            styletts2::compute_style(&model, reference, &args.device)?
        };
        println!("StyleTTS2 ready in {:.2}s", t0.elapsed().as_secs_f64());

        let t1 = Instant::now();
        let whisper =
            WhisperRecognizer::load(&args.whisper_dir, &args.device, args.language.as_deref())
                .with_context(|| {
                    format!("loading Whisper model from {}", args.whisper_dir.display())
                })?;
        println!("Whisper ready in {:.2}s", t1.elapsed().as_secs_f64());

        let config = StreamingConfig {
            min_chunk_ms: args.min_chunk_ms.max(50),
            max_buffer_s: 28.0,
            agreement_n: 2,
        };
        let streaming = StreamingAsr::new(Box::new(whisper), config);
        Ok(Self {
            model,
            ref_style,
            streaming,
            noise: SeededNoise::new(args.seed),
            args,
            evt_tx,
            turn: 0,
            sample_rate: 16_000,
            active: false,
            raw: Vec::new(),
            last_asr_raw: 0,
            last_16k_len: 0,
            phrase: String::new(),
            turn_wav: Vec::new(),
            utterance_count: 0,
            last_partial_logged: String::new(),
        })
    }

    fn start_turn(&mut self, turn: u64, sample_rate: u32) {
        self.turn = turn;
        self.sample_rate = sample_rate.max(8000);
        self.active = true;
        self.streaming.reset();
        self.raw.clear();
        self.last_asr_raw = 0;
        self.last_16k_len = 0;
        self.phrase.clear();
        self.noise = SeededNoise::new(self.args.seed);
        self.turn_wav.clear();
        self.last_partial_logged.clear();
    }

    fn resample_delta(&mut self) -> Result<()> {
        let pcm16 = if self.sample_rate == 16_000 {
            self.raw.clone()
        } else {
            styletts2::audio::resample(&self.raw, self.sample_rate, 16_000)?
        };
        if pcm16.len() > self.last_16k_len {
            self.streaming.push_audio(&pcm16[self.last_16k_len..]);
            self.last_16k_len = pcm16.len();
        }
        Ok(())
    }

    fn on_audio(&mut self, turn: u64, samples: Vec<f32>) -> Result<()> {
        if !self.active || turn != self.turn || samples.is_empty() {
            return Ok(());
        }
        self.raw.extend_from_slice(&samples);
        let min_raw =
            (self.sample_rate as usize * self.args.min_chunk_ms.max(50) as usize / 1000).max(1);
        if self.raw.len() >= self.last_asr_raw + min_raw {
            self.last_asr_raw = self.raw.len();
            self.resample_delta()?;
            if let Some(update) = self.streaming.process()? {
                if !update.new_text.trim().is_empty() {
                    println!(
                        "[stt {:.2}s] +{}",
                        update.audio_secs,
                        update.new_text.trim()
                    );
                    self.handle_committed(&update.new_text)?;
                }
            }
            let partial = self.streaming.last_partial_text().trim().to_string();
            if !partial.is_empty() && partial != self.last_partial_logged {
                println!(
                    "[stt partial {:.2}s] {}",
                    self.streaming.buffered_secs(),
                    partial
                );
                self.last_partial_logged = partial;
            }
        }
        Ok(())
    }

    fn handle_committed(&mut self, new_text: &str) -> Result<()> {
        append_text(&mut self.phrase, new_text);
        while let Some(phrase) = next_phrase(&mut self.phrase, self.args.chunk_words, false) {
            self.speak_phrase(&phrase)?;
        }
        Ok(())
    }

    fn speak_phrase(&mut self, phrase: &str) -> Result<()> {
        let phrase = phrase.trim();
        if phrase.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let opts = self.args.opts.clone();
        let volume = self.args.volume;
        let chunk_tokens = self.args.chunk_tokens.max(8);
        let evt_tx = &self.evt_tx;
        let turn_wav = &mut self.turn_wav;
        let noise = &mut self.noise;
        let mut produced = 0usize;
        let mut chunks = 0usize;
        styletts2::synthesize_stream(
            &self.model,
            phrase,
            &self.ref_style,
            &opts,
            noise,
            chunk_tokens,
            |samples| {
                let mut out = samples.to_vec();
                scale_volume(&mut out, volume);
                produced += out.len();
                chunks += 1;
                turn_wav.extend_from_slice(&out);
                let _ = evt_tx.send(WorkerEvent::Audio { samples: out });
                Ok(())
            },
        )?;
        let audio_s = produced as f64 / styletts2::audio::TARGET_SR as f64;
        let wall = t0.elapsed().as_secs_f64();
        println!(
            "[tts {wall:.2}s] {audio_s:.2}s audio in {chunks} chunk(s) (RTF {:.2}) - {}",
            wall / audio_s.max(1e-6),
            phrase.chars().take(56).collect::<String>()
        );
        Ok(())
    }

    fn finish_turn(&mut self, turn: u64) {
        if self.active && turn == self.turn {
            let result = (|| -> Result<()> {
                self.resample_delta()?;
                let update = self.streaming.finish()?;
                if !update.new_text.trim().is_empty() {
                    self.handle_committed(&update.new_text)?;
                }
                if let Some(rest) = next_phrase(&mut self.phrase, self.args.chunk_words, true) {
                    self.speak_phrase(&rest)?;
                }
                let final_text = update.committed_text.trim().to_string();
                println!(
                    "[stt final {:.2}s] {}",
                    update.audio_secs,
                    if final_text.is_empty() {
                        "<no speech recognized>"
                    } else {
                        final_text.as_str()
                    }
                );
                if let Some(dir) = &self.args.save_dir {
                    if !self.turn_wav.is_empty() {
                        std::fs::create_dir_all(dir).ok();
                        self.utterance_count += 1;
                        let wav_path =
                            dir.join(format!("utterance_{:04}.wav", self.utterance_count));
                        styletts2::audio::write_wav(
                            &wav_path,
                            &self.turn_wav,
                            styletts2::audio::TARGET_SR,
                        )?;
                        use std::io::Write;
                        let mut f = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(dir.join("transcripts.txt"))?;
                        writeln!(f, "{:04}: {}", self.utterance_count, final_text)?;
                        println!("saved {} and appended transcript", wav_path.display());
                    }
                }
                Ok(())
            })();
            if let Err(e) = result {
                eprintln!("stream turn error: {e:#}");
                let _ = self.evt_tx.send(WorkerEvent::Error(format!("{e:#}")));
            }
        }
        self.active = false;
        let _ = self.evt_tx.send(WorkerEvent::TurnDone);
    }

    fn cancel_turn(&mut self, turn: u64) {
        if turn == self.turn {
            self.active = false;
            self.streaming.reset();
            self.raw.clear();
            self.phrase.clear();
            self.turn_wav.clear();
        }
    }
}

fn worker_loop(mut worker: StreamWorker, cmd_rx: Receiver<WorkerCmd>) {
    let _ = worker.evt_tx.send(WorkerEvent::Ready);
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCmd::StartTurn { turn, sample_rate } => worker.start_turn(turn, sample_rate),
            WorkerCmd::Audio { turn, samples } => {
                if let Err(e) = worker.on_audio(turn, samples) {
                    eprintln!("stream audio error: {e:#}");
                }
            }
            WorkerCmd::FinishTurn { turn } => worker.finish_turn(turn),
            WorkerCmd::CancelTurn { turn } => worker.cancel_turn(turn),
        }
    }
}

fn append_player_chunk(player: &Option<rodio::Player>, samples: Vec<f32>) {
    if let Some(player) = player {
        if samples.is_empty() {
            return;
        }
        let source = rodio::buffer::SamplesBuffer::new(
            std::num::NonZeroU16::new(1).unwrap(),
            std::num::NonZeroU32::new(styletts2::audio::TARGET_SR).unwrap(),
            samples,
        );
        player.append(source);
    }
}

fn run_test_wav_streaming(
    args: &VoiceArgs,
    wav_path: &std::path::Path,
    cmd_tx: &Sender<WorkerCmd>,
    evt_rx: &Receiver<WorkerEvent>,
    player: &Option<rodio::Player>,
) -> Result<()> {
    let samples = styletts2::audio::load_wav_mono(wav_path, Some(16000))?;
    println!(
        "test mode (streaming): processing {} ({:.2}s @ 16 kHz)",
        wav_path.display(),
        samples.len() as f64 / 16000.0
    );
    let turn = 1u64;
    cmd_tx
        .send(WorkerCmd::StartTurn {
            turn,
            sample_rate: 16000,
        })
        .map_err(|_| anyhow!("stream worker exited"))?;
    for chunk in samples.chunks(1600) {
        cmd_tx
            .send(WorkerCmd::Audio {
                turn,
                samples: chunk.to_vec(),
            })
            .map_err(|_| anyhow!("stream worker exited"))?;
    }
    cmd_tx
        .send(WorkerCmd::FinishTurn { turn })
        .map_err(|_| anyhow!("stream worker exited"))?;
    let mut done = false;
    loop {
        match evt_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(WorkerEvent::Audio { samples }) => {
                if !args.no_play {
                    append_player_chunk(player, samples);
                }
            }
            Ok(WorkerEvent::TurnDone) => done = true,
            Ok(WorkerEvent::Error(e)) => return Err(anyhow!("{e}")),
            Ok(WorkerEvent::Ready) => {}
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return Err(anyhow!("stream worker disconnected"))
            }
        }
        if done && (args.no_play || player.as_ref().map(|p| p.empty()).unwrap_or(true)) {
            break;
        }
    }
    Ok(())
}

fn run_streaming(
    args: VoiceArgs,
    input_device: Option<cpal::Device>,
    output_device: Option<cpal::Device>,
    input_name: String,
) -> Result<()> {
    let mut output_sink = if args.no_play {
        None
    } else {
        let sink = match &output_device {
            Some(dev) => rodio::DeviceSinkBuilder::from_device(dev.clone())
                .map_err(|e| anyhow!("output device: {e}"))?
                .open_stream()
                .map_err(|e| anyhow!("opening output stream: {e}"))?,
            None => rodio::DeviceSinkBuilder::open_default_sink()
                .map_err(|e| anyhow!("opening default output device: {e}"))?,
        };
        Some(sink)
    };
    if let Some(sink) = output_sink.as_mut() {
        sink.log_on_drop(false);
    }
    let player = output_sink
        .as_ref()
        .map(|sink| rodio::Player::connect_new(sink.mixer()));

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
    let worker_args = args.clone();
    std::thread::spawn(
        move || match StreamWorker::new(worker_args, evt_tx.clone()) {
            Ok(worker) => worker_loop(worker, cmd_rx),
            Err(e) => {
                let _ = evt_tx.send(WorkerEvent::Error(format!("{e:#}")));
            }
        },
    );
    match evt_rx.recv() {
        Ok(WorkerEvent::Ready) => {}
        Ok(WorkerEvent::Error(e)) => return Err(anyhow!(e)),
        Ok(_) => {}
        Err(_) => return Err(anyhow!("stream worker exited during startup")),
    }

    if let Some(wav_path) = args.test_wav.clone() {
        return run_test_wav_streaming(&args, &wav_path, &cmd_tx, &evt_rx, &player);
    }

    let input_device = input_device.expect("input device is present outside test mode");
    let (rx, _stream, sample_rate) = start_capture(&input_device)?;
    println!(
        "listening on '{input_name}' @ {sample_rate} Hz streaming (vad {:.0} dBFS, silence {} ms, min speech {} ms, max {:.0}s, chunk {} ms{})",
        args.vad_db,
        args.silence_ms,
        args.min_speech_ms,
        args.max_utterance_s,
        args.min_chunk_ms,
        if args.full_duplex { ", full-duplex" } else { ", turn-streaming" }
    );
    println!("speak into the microphone; press Ctrl+C to stop\n");

    let frame_ms = 20u64;
    let sr = sample_rate;
    let frame_len = ((sr as u64 * frame_ms / 1000).max(1)) as usize;
    let pre_roll_frames = 15usize;
    let silence_limit_frames = args.silence_ms.div_ceil(frame_ms).max(1) as usize;
    let min_speech_frames = args.min_speech_ms.div_ceil(frame_ms).max(1) as usize;
    let max_frames = ((args.max_utterance_s * 1000.0 / frame_ms as f32).ceil()).max(1.0) as usize;

    let mut pending: Vec<f32> = Vec::new();
    let mut pre_roll: Vec<Vec<f32>> = Vec::new();
    let mut in_speech = false;
    let mut silence_frames = 0usize;
    let mut speech_frames = 0usize;
    let mut utterance_frames = 0usize;
    let mut turn: u64 = 0;
    let mut active_turn: Option<u64> = None;
    let mut pending_audio: Vec<Vec<f32>> = Vec::new();
    let mut worker_done = true;

    let handle_event = |ev: WorkerEvent,
                        pending_audio: &mut Vec<Vec<f32>>,
                        worker_done: &mut bool,
                        playing_now: bool| {
        match ev {
            WorkerEvent::Audio { samples } => {
                if (args.full_duplex || playing_now) && !args.no_play {
                    append_player_chunk(&player, samples);
                } else {
                    pending_audio.push(samples);
                }
            }
            WorkerEvent::TurnDone => *worker_done = true,
            WorkerEvent::Error(e) => eprintln!("stream worker error: {e}"),
            WorkerEvent::Ready => {}
        }
    };

    'outer: while let Ok(chunk) = rx.recv() {
        while let Ok(ev) = evt_rx.try_recv() {
            handle_event(ev, &mut pending_audio, &mut worker_done, false);
        }
        pending.extend_from_slice(&chunk);
        while pending.len() >= frame_len {
            let frame: Vec<f32> = pending.drain(..frame_len).collect();
            let level = rms_db(&frame);
            if !in_speech {
                if level > args.vad_db {
                    in_speech = true;
                    turn += 1;
                    active_turn = Some(turn);
                    pending_audio.clear();
                    worker_done = false;
                    let mut start_audio = Vec::new();
                    for f in pre_roll.drain(..) {
                        start_audio.extend_from_slice(&f);
                    }
                    start_audio.extend_from_slice(&frame);
                    utterance_frames = pre_roll_frames.min(start_audio.len() / frame_len) + 1;
                    speech_frames = 1;
                    silence_frames = 0;
                    let _ = cmd_tx.send(WorkerCmd::StartTurn { turn, sample_rate });
                    let _ = cmd_tx.send(WorkerCmd::Audio {
                        turn,
                        samples: start_audio,
                    });
                } else {
                    pre_roll.push(frame);
                    if pre_roll.len() > pre_roll_frames {
                        pre_roll.remove(0);
                    }
                }
            } else {
                if let Some(t) = active_turn {
                    let _ = cmd_tx.send(WorkerCmd::Audio {
                        turn: t,
                        samples: frame,
                    });
                }
                utterance_frames += 1;
                if level > args.vad_db {
                    speech_frames += 1;
                    silence_frames = 0;
                } else {
                    silence_frames += 1;
                }
                let end_of_utterance =
                    silence_frames >= silence_limit_frames || utterance_frames >= max_frames;
                if end_of_utterance {
                    let enough_speech = speech_frames >= min_speech_frames;
                    let t = active_turn.take().unwrap_or(turn);
                    in_speech = false;
                    utterance_frames = 0;
                    speech_frames = 0;
                    silence_frames = 0;
                    pre_roll.clear();
                    pending.clear();
                    if enough_speech {
                        let _ = cmd_tx.send(WorkerCmd::FinishTurn { turn: t });
                        if args.full_duplex {
                            // Keep listening; audio chunks are appended as they
                            // arrive and the mic stays live (use headphones).
                            if args.once {
                                // Wait for the turn's audio to finish queued.
                                while !worker_done {
                                    match evt_rx.recv_timeout(Duration::from_millis(50)) {
                                        Ok(ev) => handle_event(
                                            ev,
                                            &mut pending_audio,
                                            &mut worker_done,
                                            true,
                                        ),
                                        Err(RecvTimeoutError::Timeout) => {}
                                        Err(RecvTimeoutError::Disconnected) => break,
                                    }
                                }
                                break 'outer;
                            }
                            continue;
                        }
                        // Turn-streaming: playback was pre-synthesized silently
                        // while speaking. Start it now and append tail chunks
                        // as the worker finishes the final ASR pass.
                        if !args.no_play {
                            for samples in pending_audio.drain(..) {
                                append_player_chunk(&player, samples);
                            }
                        } else {
                            pending_audio.clear();
                        }
                        loop {
                            while let Ok(ev) = evt_rx.try_recv() {
                                handle_event(ev, &mut pending_audio, &mut worker_done, true);
                            }
                            let player_done = if args.no_play {
                                true
                            } else {
                                player.as_ref().map(|p| p.empty()).unwrap_or(true)
                            };
                            if worker_done && player_done {
                                break;
                            }
                            match rx.recv_timeout(Duration::from_millis(5)) {
                                Ok(_) => {}
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                        drain(&rx);
                        std::thread::sleep(Duration::from_millis(250));
                        drain(&rx);
                        if args.once {
                            break 'outer;
                        }
                    } else {
                        pending_audio.clear();
                        let _ = cmd_tx.send(WorkerCmd::CancelTurn { turn: t });
                    }
                }
            }
        }
    }
    Ok(())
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

    if !args.batch {
        return run_streaming(args, input_device, output_device, input_name);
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
    let silence_limit_frames = pipeline.args.silence_ms.div_ceil(frame_ms).max(1) as usize;
    let min_speech_frames = pipeline.args.min_speech_ms.div_ceil(frame_ms).max(1) as usize;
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

#[cfg(test)]
mod streaming_text_tests {
    use super::*;

    #[test]
    fn append_text_places_spaces_around_committed_fragments() {
        let mut buf = String::new();
        append_text(&mut buf, "Hello");
        append_text(&mut buf, "world");
        append_text(&mut buf, ", this is");
        append_text(&mut buf, "a test.");
        assert_eq!(buf, "Hello world, this is a test.");
    }

    #[test]
    fn next_phrase_flushes_sentences_first_and_keeps_the_tail() {
        let mut buf = "Hello world. How are".to_string();
        assert_eq!(
            next_phrase(&mut buf, 8, false).as_deref(),
            Some("Hello world.")
        );
        assert_eq!(buf, "How are");
        assert!(next_phrase(&mut buf, 8, false).is_none());
        assert_eq!(next_phrase(&mut buf, 8, true).as_deref(), Some("How are"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_phrase_does_not_split_decimals_and_flushes_long_runs() {
        let mut buf = "3.5 is a number".to_string();
        assert!(next_phrase(&mut buf, 8, false).is_none());
        let mut buf = "one two three four five six".to_string();
        assert_eq!(
            next_phrase(&mut buf, 4, false).as_deref(),
            Some("one two three four five six")
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn next_phrase_keeps_closing_quotes_with_the_sentence() {
        let mut buf = "He said \"hello.\" Next one".to_string();
        assert_eq!(
            next_phrase(&mut buf, 8, false).as_deref(),
            Some("He said \"hello.\"")
        );
        assert_eq!(buf, "Next one");
    }
}
