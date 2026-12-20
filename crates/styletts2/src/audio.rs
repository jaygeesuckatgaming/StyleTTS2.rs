//! Audio front-end matching the Python reference:
//! - WAV decode (hound) + resample to 24 kHz (rubato)
//! - `librosa.effects.trim(top_db=30)` equivalent (RMS frames, hop 512, frame 2048)
//! - `torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200,
//!   hop_length=300)` with its **default** sample_rate=16000 for the filterbank
//! - StyleTTS2 normalisation `(ln(1e-5 + mel) - (-4)) / 4`

use crate::error::{Error, Result};
use rustfft::{num_complex::Complex32, FftPlanner};
use std::path::Path;

pub const TARGET_SR: u32 = 24000;
pub const N_FFT: usize = 2048;
pub const WIN_LENGTH: usize = 1200;
pub const HOP_LENGTH: usize = 300;
pub const N_MELS: usize = 80;
pub const MEL_SAMPLE_RATE: f64 = 16000.0;
pub const MEL_F_MAX: f64 = 8000.0;

/// Loads an audio file as mono f32 in [-1, 1), resampled to `target_sr` if needed.
pub fn load_wav_mono(path: &Path, target_sr: Option<u32>) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::msg(format!("wav open {}: {e}", path.display())))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let mut interleaved: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                interleaved.push(s.map_err(|e| Error::msg(format!("wav read: {e}")))?);
            }
        }
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let scale = if bits <= 16 {
                1.0 / 32768.0f32
            } else if bits <= 24 {
                1.0 / 8388608.0f32
            } else {
                1.0 / 2147483648.0f32
            };
            for s in reader.samples::<i32>() {
                interleaved
                    .push(s.map_err(|e| Error::msg(format!("wav read: {e}")))? as f32 * scale);
            }
        }
    }
    let mut mono = Vec::with_capacity(interleaved.len() / channels.max(1));
    for frame in interleaved.chunks(channels.max(1)) {
        let sum: f32 = frame.iter().sum();
        mono.push(sum / channels.max(1) as f32);
    }
    match target_sr {
        Some(t) if t != spec.sample_rate => resample(&mono, spec.sample_rate, t),
        _ => Ok(mono),
    }
}

/// Resamples mono audio with rubato's FFT resampler.
pub fn resample(input: &[f32], sr_in: u32, sr_out: u32) -> Result<Vec<f32>> {
    if sr_in == sr_out || input.is_empty() {
        return Ok(input.to_vec());
    }
    use rubato::{FftFixedInOut, Resampler};
    let mut resampler = FftFixedInOut::<f32>::new(sr_in as usize, sr_out as usize, 1024, 1)
        .map_err(|e| Error::msg(format!("resampler init: {e}")))?;
    let needed = input.len();
    let mut out =
        Vec::with_capacity((needed as u64 * sr_out as u64 / sr_in as u64) as usize + 2048);
    let mut pos = 0usize;
    loop {
        let chunk = resampler.input_frames_next();
        // feed fixed-size chunks, zero-padding the last one
        let mut block = vec![0f32; chunk];
        let take = (needed - pos).min(chunk);
        if take > 0 {
            block[..take].copy_from_slice(&input[pos..pos + take]);
        }
        let waves = vec![block];
        let res = resampler
            .process(&waves, None)
            .map_err(|e| Error::msg(format!("resample: {e}")))?;
        out.extend_from_slice(&res[0]);
        pos += take;
        if pos >= needed {
            // trim expected output length
            let expected = (needed as f64 * sr_out as f64 / sr_in as f64).round() as usize;
            out.truncate(expected.max(1));
            break;
        }
    }
    Ok(out)
}

/// Port of `librosa.effects.trim(y, top_db=30)` with default frame/hop.
pub fn trim_silence(y: &[f32], top_db: f32, frame_length: usize, hop_length: usize) -> Vec<f32> {
    if y.is_empty() {
        return Vec::new();
    }
    let pad = frame_length / 2;
    let padded_len = y.len() + 2 * pad;
    let num_frames = if padded_len >= frame_length {
        (padded_len - frame_length) / hop_length + 1
    } else {
        0
    };
    let mut rms = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let start = f * hop_length;
        let mut acc = 0.0f64;
        for i in 0..frame_length {
            let idx = start + i;
            let v = if idx < pad {
                0.0
            } else if idx >= pad + y.len() {
                0.0
            } else {
                y[idx - pad] as f64
            };
            acc += v * v;
        }
        rms.push((acc / frame_length as f64).sqrt());
    }
    let amin = 1e-5f64;
    let max_rms = rms.iter().cloned().fold(0.0f64, f64::max).max(amin);
    let ref_db = 20.0 * max_rms.log10();
    let threshold = ref_db - top_db as f64;
    let mut first = None;
    let mut last = None;
    for (i, &m) in rms.iter().enumerate() {
        let db = 20.0 * m.max(amin).log10();
        if db > threshold {
            if first.is_none() {
                first = Some(i);
            }
            last = Some(i);
        }
    }
    match (first, last) {
        (Some(a), Some(b)) => {
            let start = a * hop_length;
            let end = ((b + 1) * hop_length).min(y.len());
            y[start..end].to_vec()
        }
        _ => Vec::new(),
    }
}

fn hz_to_mel_htk(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz_htk(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// torchaudio `melscale_fbanks` with mel_scale="htk", norm=None.
pub fn mel_filterbank(
    n_mels: usize,
    n_freqs: usize,
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
) -> Vec<f32> {
    let mut all_freqs = Vec::with_capacity(n_freqs);
    for j in 0..n_freqs {
        all_freqs.push(j as f64 * (sample_rate / 2.0) / (n_freqs as f64 - 1.0));
    }
    let m_min = hz_to_mel_htk(f_min);
    let m_max = hz_to_mel_htk(f_max);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * i as f64 / (n_mels as f64 + 1.0);
        f_pts.push(mel_to_hz_htk(m));
    }
    let mut f_diff = Vec::with_capacity(n_mels + 1);
    for i in 0..(n_mels + 1) {
        f_diff.push(f_pts[i + 1] - f_pts[i]);
    }
    let mut fb = vec![0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        for (j, &f) in all_freqs.iter().enumerate() {
            let lower = (f - f_pts[m]) / f_diff[m];
            let upper = (f_pts[m + 2] - f) / f_diff[m + 1];
            let v = lower.min(upper).max(0.0);
            fb[m * n_freqs + j] = v as f32;
        }
    }
    fb
}

/// Computes the normalised log-mel spectrogram (80, frames) exactly as the
/// StyleTTS2 inference code does for reference audio.
pub fn log_mel_spectrogram(audio: &[f32]) -> (Vec<f32>, usize) {
    let n_freqs = N_FFT / 2 + 1;
    let pad = N_FFT / 2;
    // reflect pad both sides (torch reflects without repeating the edge sample):
    // left[k] = y[pad - k], right[k] = y[len - 2 - k]
    let len = audio.len();
    let mut padded = Vec::with_capacity(len + 2 * pad);
    if len <= 1 {
        padded.resize(len + 2 * pad, audio.first().copied().unwrap_or(0.0));
    } else {
        for k in 0..pad {
            padded.push(audio[(pad - k).min(len - 1)]);
        }
        padded.extend_from_slice(audio);
        for k in 0..pad {
            padded.push(audio[len.saturating_sub(2 + k)]);
        }
    }

    // periodic Hann window of win_length, centred in n_fft
    let mut window = vec![0f32; N_FFT];
    let off = (N_FFT - WIN_LENGTH) / 2;
    for n in 0..WIN_LENGTH {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / WIN_LENGTH as f64).cos();
        window[off + n] = w as f32;
    }

    let frames = 1 + len / HOP_LENGTH;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let fb = mel_filterbank(N_MELS, n_freqs, MEL_SAMPLE_RATE, 0.0, MEL_F_MAX);
    let mut mel = vec![0f32; N_MELS * frames];
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
    let mut power = vec![0f32; n_freqs];
    for f in 0..frames {
        let start = f * HOP_LENGTH;
        for i in 0..N_FFT {
            let v = padded.get(start + i).copied().unwrap_or(0.0) * window[i];
            buf[i] = Complex32::new(v, 0.0);
        }
        fft.process(&mut buf);
        for k in 0..n_freqs {
            power[k] = buf[k].norm_sqr();
        }
        for m in 0..N_MELS {
            let row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let mut acc = 0f32;
            for k in 0..n_freqs {
                acc += row[k] * power[k];
            }
            mel[m * frames + f] = acc;
        }
    }
    // StyleTTS2 normalization: (log(1e-5 + mel) - (-4)) / 4
    for v in mel.iter_mut() {
        *v = ((1e-5f32 + *v).ln() + 4.0) / 4.0;
    }
    (mel, frames)
}

/// Full reference-style pre-processing: load, (resample), trim, log-mel.
pub fn reference_mel(path: &Path) -> Result<(Vec<f32>, usize)> {
    let wav = load_wav_mono(path, Some(TARGET_SR))?;
    let trimmed = trim_silence(&wav, 30.0, 2048, 512);
    if trimmed.is_empty() {
        return Err(Error::msg("reference audio is silent"));
    }
    Ok(log_mel_spectrogram(&trimmed))
}

/// Encodes mono f32 audio as a 16-bit PCM WAV byte buffer in memory.
pub fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut bytes = Vec::new();
    {
        let cursor = std::io::Cursor::new(&mut bytes);
        let mut writer = hound::WavWriter::new(cursor, spec)
            .map_err(|e| Error::msg(format!("wav encode: {e}")))?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer
                .write_sample(v)
                .map_err(|e| Error::msg(format!("wav encode: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| Error::msg(format!("wav finalize: {e}")))?;
    }
    Ok(bytes)
}

/// Writes mono f32 audio as 16-bit PCM WAV.
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| Error::msg(format!("wav create: {e}")))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer
            .write_sample(v)
            .map_err(|e| Error::msg(format!("wav write: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| Error::msg(format!("wav finalize: {e}")))?;
    Ok(())
}
