//! StyleTTS 2 inference in pure Rust (candle).
//!
//! v1 targets the `yl4579/StyleTTS2-LibriTTS` multispeaker checkpoint with the
//! HifiGAN decoder and a reference-voice style vector, mirroring
//! `styletts2importable.py` / `watcher.py`.

pub mod audio;
pub mod config;
pub mod error;
pub mod model;
pub mod ops;
pub mod rng;
pub mod synth;

pub use error::{Error, Result};
pub use model::StyleTts2Model;
pub use styletts2_phonemize as phonemize;
pub use synth::{
    compute_style, forward, split_text_chunks, synthesize, synthesize_long, synthesize_stream,
    ForwardOutputs, SynthesizeOptions, CHUNK_TEXT_TOKENS, MAX_TEXT_TOKENS,
};
