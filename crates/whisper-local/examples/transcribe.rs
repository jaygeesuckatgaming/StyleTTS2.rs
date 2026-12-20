//! Transcribe a WAV file with local Whisper.
//! Usage: transcribe <whisper_model_dir> <audio.wav> [cpu|cuda] [language]

use anyhow::Result;
use candle_core::Device;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: transcribe <whisper_model_dir> <audio.wav> [cpu|cuda] [language]");
        std::process::exit(2);
    }
    let model_dir = std::path::Path::new(&args[0]);
    let wav_path = std::path::Path::new(&args[1]);
    let device = match args.get(2).map(|s| s.as_str()) {
        Some("cuda") => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };
    let language = args.get(3).map(|s| s.as_str());
    let mut rec = whisper_local::WhisperRecognizer::load(model_dir, &device, language)?;
    let audio = styletts2::audio::load_wav_mono(wav_path, Some(16000))?;
    let t0 = std::time::Instant::now();
    let text = whisper_local::transcribe_with(&mut rec, &audio, 16000, |s, from, to| {
        Ok(styletts2::audio::resample(s, from, to)?)
    })?;
    println!("[{:.2}s] {text}", t0.elapsed().as_secs_f64());
    Ok(())
}
