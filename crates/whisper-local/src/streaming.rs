//! Streaming Whisper policy: repeated window decoding + LocalAgreement commit.
//!
//! Whisper itself is a batch model (30 s padded window). Following the
//! Whisper-Streaming / LocalAgreement-2 idea, we run it repeatedly on the
//! audio received so far for the current turn and commit only the token prefix
//! that two consecutive hypotheses agree on. Committed text can be sent to TTS
//! while the speaker is still talking.

use crate::WhisperRecognizer;
use anyhow::Result;
use std::collections::VecDeque;

/// Output of one Whisper window pass.
#[derive(Debug, Clone)]
pub struct TranscribeWindow {
    /// Text tokens only (special/timestamp tokens removed).
    pub tokens: Vec<u32>,
    /// Decoded hypothesis text.
    pub text: String,
}

/// Backend used by [`StreamingAsr`]; usually [`WhisperRecognizer`], or a mock
/// in unit tests.
pub trait WindowTranscriber: Send {
    fn transcribe_window(
        &mut self,
        audio_16k: &[f32],
        initial_prompt: Option<&str>,
    ) -> Result<TranscribeWindow>;
    fn decode_tokens(&self, tokens: &[u32]) -> Result<String>;
}

impl WindowTranscriber for WhisperRecognizer {
    fn transcribe_window(
        &mut self,
        audio_16k: &[f32],
        initial_prompt: Option<&str>,
    ) -> Result<TranscribeWindow> {
        let (tokens, text) = self.transcribe_tokens(audio_16k, initial_prompt)?;
        Ok(TranscribeWindow { tokens, text })
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        WhisperRecognizer::decode_tokens(self, tokens)
    }
}

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// How often the caller should call `process()` (kept here for callers
    /// that share one config struct; the policy itself is driven by calls).
    pub min_chunk_ms: u64,
    /// A turn longer than this is trimmed at the front; the already committed
    /// text becomes the decoder prompt for the remaining audio.
    pub max_buffer_s: f32,
    /// Number of consecutive hypotheses that must agree (default 2).
    pub agreement_n: usize,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            min_chunk_ms: 600,
            max_buffer_s: 28.0,
            agreement_n: 2,
        }
    }
}

/// Result of a streaming update.
#[derive(Debug, Clone)]
pub struct AsrUpdate {
    /// All text committed so far for this turn (across prompt context + current
    /// buffer).
    pub committed_text: String,
    /// Only the newly committed text since the previous update (what TTS
    /// should consume).
    pub new_text: String,
    /// Latest (possibly uncommitted) full hypothesis for the current buffer,
    /// combined with committed context for display.
    pub partial_text: String,
    /// True when produced by `finish()`.
    pub is_final: bool,
    /// Audio length held in the streaming buffer at this update.
    pub audio_secs: f32,
}

pub struct StreamingAsr {
    recognizer: Box<dyn WindowTranscriber>,
    config: StreamingConfig,
    /// 16 kHz mono samples for the current buffer.
    buffer: Vec<f32>,
    /// Text before the current buffer's start (only set if the buffer was
    /// trimmed); passed to Whisper as `initial_prompt`.
    context_text: String,
    /// Committed token IDs for the current buffer.
    committed_ids: Vec<u32>,
    /// Decoded committed token IDs for the current buffer.
    committed_buffer_text: String,
    /// Total committed text = context_text + committed_buffer_text.
    committed_text: String,
    /// Recent hypotheses (text token IDs) for LocalAgreement-N.
    recent: VecDeque<Vec<u32>>,
    /// Latest hypothesis text for the current buffer.
    last_hyp_text: String,
}

impl StreamingAsr {
    pub fn new(recognizer: Box<dyn WindowTranscriber>, config: StreamingConfig) -> Self {
        let agreement_n = config.agreement_n.max(1);
        Self {
            recognizer,
            config: StreamingConfig {
                agreement_n,
                ..config
            },
            buffer: Vec::new(),
            context_text: String::new(),
            committed_ids: Vec::new(),
            committed_buffer_text: String::new(),
            committed_text: String::new(),
            recent: VecDeque::new(),
            last_hyp_text: String::new(),
        }
    }

    pub fn config(&self) -> &StreamingConfig {
        &self.config
    }

    pub fn buffered_secs(&self) -> f32 {
        self.buffer.len() as f32 / 16_000.0
    }

    pub fn committed_text(&self) -> &str {
        &self.committed_text
    }

    pub fn last_partial_text(&self) -> &str {
        if self.last_hyp_text.is_empty() {
            &self.committed_text
        } else if self.context_text.is_empty() {
            &self.last_hyp_text
        } else {
            // Partial display with prompt context is approximated by the
            // committed text; callers mostly use it for logs.
            &self.committed_text
        }
    }

    /// Append 16 kHz mono audio. If the buffer exceeds the configured cap,
    /// the oldest audio is dropped and the committed text becomes context for
    /// the remaining audio.
    pub fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        self.buffer.extend_from_slice(samples_16k);
        let max_samples = (self.config.max_buffer_s.max(1.0) * 16_000.0) as usize;
        if self.buffer.len() > max_samples {
            let drop = self.buffer.len() - max_samples;
            self.buffer.drain(..drop);
            if !self.committed_text.is_empty() {
                self.context_text = self.committed_text.clone();
            }
            self.committed_ids.clear();
            self.committed_buffer_text.clear();
            self.recent.clear();
            self.last_hyp_text.clear();
            // Keep context prompt bounded (Whisper's prompt cap is smaller).
            if self.context_text.chars().count() > 800 {
                let skip = self.context_text.chars().count() - 800;
                self.context_text = self.context_text.chars().skip(skip).collect::<String>();
            }
        }
    }

    fn prompt(&self) -> Option<&str> {
        if self.context_text.is_empty() {
            None
        } else {
            Some(self.context_text.as_str())
        }
    }

    fn total_committed(&self, buffer_text: &str) -> String {
        if self.context_text.is_empty() {
            buffer_text.to_string()
        } else if buffer_text.is_empty() {
            self.context_text.clone()
        } else {
            format!("{} {}", self.context_text.trim_end(), buffer_text)
        }
    }

    /// Run one window transcription. Returns `Some(update)` when new tokens were
    /// committed by LocalAgreement; `None` when the result was not stable yet.
    pub fn process(&mut self) -> Result<Option<AsrUpdate>> {
        if self.buffer.len() < 1_600 {
            return Ok(None);
        }
        let prompt = self.prompt().map(str::to_string);
        let out = self
            .recognizer
            .transcribe_window(&self.buffer, prompt.as_deref())?;
        self.last_hyp_text = out.text.clone();
        self.recent.push_back(out.tokens.clone());
        while self.recent.len() > self.config.agreement_n {
            self.recent.pop_front();
        }
        if self.recent.len() < self.config.agreement_n || self.config.agreement_n <= 1 {
            // With agreement_n == 1 the first hypothesis is immediately stable.
            if self.config.agreement_n != 1 {
                return Ok(None);
            }
        }
        let lcp = common_prefix_all(&self.recent);
        if lcp <= self.committed_ids.len() {
            return Ok(None);
        }
        let new_ids = out.tokens[self.committed_ids.len()..lcp].to_vec();
        if new_ids.is_empty() {
            return Ok(None);
        }
        self.committed_ids.extend_from_slice(&new_ids);
        let buffer_text = self.recognizer.decode_tokens(&self.committed_ids)?;
        self.committed_buffer_text = buffer_text.clone();
        let total = self.total_committed(&buffer_text);
        let delta = text_delta(&self.committed_text, &total);
        if delta.is_empty() {
            return Ok(None);
        }
        self.committed_text = total.clone();
        Ok(Some(AsrUpdate {
            committed_text: total,
            new_text: delta,
            partial_text: out.text,
            is_final: false,
            audio_secs: self.buffered_secs(),
        }))
    }

    /// Final pass at the end of a turn: commit everything the final hypothesis
    /// contains, even if no second agreeing hypothesis was seen yet.
    pub fn finish(&mut self) -> Result<AsrUpdate> {
        if self.buffer.is_empty() {
            return Ok(AsrUpdate {
                committed_text: self.committed_text.clone(),
                new_text: String::new(),
                partial_text: self.committed_text.clone(),
                is_final: true,
                audio_secs: 0.0,
            });
        }
        let prompt = self.prompt().map(str::to_string);
        let out = self
            .recognizer
            .transcribe_window(&self.buffer, prompt.as_deref())?;
        self.last_hyp_text = out.text.clone();
        // Prefer to keep the committed prefix; if the final hypothesis still
        // contains it, append the remaining tokens. If the model revised an
        // uncommitted boundary, use the final hypothesis' tail after the
        // common prefix (committed words are never taken back).
        let mut final_ids = self.committed_ids.clone();
        if out.tokens.len() >= self.committed_ids.len()
            && out.tokens[..self.committed_ids.len()] == self.committed_ids[..]
        {
            final_ids = out.tokens.clone();
        } else {
            let common = common_prefix_len(&self.committed_ids, &out.tokens);
            final_ids.extend_from_slice(&out.tokens[common..]);
        }
        self.committed_ids = final_ids;
        let buffer_text = self.recognizer.decode_tokens(&self.committed_ids)?;
        let total = self.total_committed(&buffer_text);
        let delta = text_delta(&self.committed_text, &total);
        self.committed_buffer_text = buffer_text;
        self.committed_text = total.clone();
        Ok(AsrUpdate {
            committed_text: total,
            new_text: delta,
            partial_text: out.text,
            is_final: true,
            audio_secs: self.buffered_secs(),
        })
    }

    /// Clear everything for the next utterance/turn.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.context_text.clear();
        self.committed_ids.clear();
        self.committed_buffer_text.clear();
        self.committed_text.clear();
        self.recent.clear();
        self.last_hyp_text.clear();
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn common_prefix_all(hyps: &VecDeque<Vec<u32>>) -> usize {
    let mut iter = hyps.iter();
    let Some(first) = iter.next() else {
        return 0;
    };
    let mut len = first.len();
    for h in iter {
        len = len.min(common_prefix_len(&first[..len], &h[..len.min(h.len())]));
    }
    len
}

/// New text appended at the end relative to `old`. Normally `new` starts with
/// `old`; if BPE decoding changed a boundary, keep the longest common prefix.
fn text_delta(old: &str, new: &str) -> String {
    if new == old {
        return String::new();
    }
    if let Some(rest) = new.strip_prefix(old) {
        return rest.trim_start().to_string();
    }
    let common = old
        .chars()
        .zip(new.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum::<usize>();
    new[common..].trim_start().to_string()
}

/// Small helper for callers: does this update contain meaningful text?
pub fn has_text(update: &AsrUpdate) -> bool {
    !update.new_text.trim().is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct MockTranscriber {
        responses: VecDeque<Result<TranscribeWindow>>,
        vocab: Vec<&'static str>,
    }

    impl MockTranscriber {
        fn new(responses: Vec<Vec<u32>>) -> Self {
            let vocab = vec![
                "off", "hello", "world", "this", "is", "a", "test", "again", "done",
            ];
            let responses = responses
                .into_iter()
                .map(|tokens| {
                    let text = tokens
                        .iter()
                        .map(|id| vocab[*id as usize])
                        .collect::<Vec<_>>()
                        .join(" ");
                    Ok(TranscribeWindow { tokens, text })
                })
                .collect();
            Self { responses, vocab }
        }
    }

    impl WindowTranscriber for MockTranscriber {
        fn transcribe_window(
            &mut self,
            _audio_16k: &[f32],
            _initial_prompt: Option<&str>,
        ) -> Result<TranscribeWindow> {
            self.responses.pop_front().unwrap_or_else(|| {
                Ok(TranscribeWindow {
                    tokens: Vec::new(),
                    text: String::new(),
                })
            })
        }

        fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
            Ok(tokens
                .iter()
                .map(|id| self.vocab[*id as usize])
                .collect::<Vec<_>>()
                .join(" "))
        }
    }

    fn asr_with(responses: Vec<Vec<u32>>) -> StreamingAsr {
        let config = StreamingConfig {
            min_chunk_ms: 600,
            max_buffer_s: 10.0,
            agreement_n: 2,
        };
        StreamingAsr::new(Box::new(MockTranscriber::new(responses)), config)
    }

    #[test]
    fn local_agreement_commits_only_stable_prefix() {
        let mut asr = asr_with(vec![
            vec![1, 2, 3],
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 3, 4, 5, 6],
        ]);
        asr.push_audio(&vec![0.01; 32_000]);
        // first hypothesis: not enough agreement yet
        assert!(asr.process().unwrap().is_none());
        let u1 = asr.process().unwrap().unwrap();
        assert_eq!(u1.new_text, "hello world this");
        assert_eq!(u1.committed_text, "hello world this");
        // hypothesis 3 agrees with hypothesis 2 on prefix [1,2,3,4]
        let u2 = asr.process().unwrap().unwrap();
        assert_eq!(u2.new_text, "is");
        assert_eq!(u2.committed_text, "hello world this is");
    }

    #[test]
    fn finish_commits_unconfirmed_tail() {
        let mut asr = asr_with(vec![vec![1, 2], vec![1, 2], vec![1, 2, 3]]);
        asr.push_audio(&vec![0.01; 16_000]);
        assert!(asr.process().unwrap().is_none());
        let u = asr.process().unwrap().unwrap();
        assert_eq!(u.committed_text, "hello world");
        assert_eq!(u.new_text, "hello world");
        let final_u = asr.finish().unwrap();
        assert!(final_u.is_final);
        assert_eq!(final_u.new_text, "this");
        assert_eq!(final_u.committed_text, "hello world this");
    }

    #[test]
    fn reset_clears_turn_state() {
        let mut asr = asr_with(vec![vec![1, 2], vec![1, 2]]);
        asr.push_audio(&vec![0.01; 16_000]);
        assert!(asr.process().unwrap().is_none());
        let u = asr.process().unwrap().unwrap();
        assert!(u.committed_text.contains("hello"));
        asr.reset();
        assert_eq!(asr.committed_text(), "");
        assert_eq!(asr.buffered_secs(), 0.0);
    }

    #[test]
    fn oversized_buffer_keeps_committed_text_as_context() {
        let mut asr = asr_with(vec![vec![1, 2], vec![1, 2], vec![3, 4], vec![3, 4]]);
        asr.push_audio(&vec![0.01; 16_000]);
        assert!(asr.process().unwrap().is_none());
        let u = asr.process().unwrap().unwrap();
        assert_eq!(u.committed_text, "hello world");
        // push more than the 10 s cap: committed text must survive as context
        asr.push_audio(&vec![0.01; 200_000]);
        assert!(asr.buffered_secs() <= 10.01);
        assert!(asr.committed_text().contains("hello"));
        // next agreement commits new tokens appended to the context
        assert!(asr.process().unwrap().is_none()); // context prompt now active; first new hyp
        let u = asr.process().unwrap().unwrap();
        assert!(u.committed_text.starts_with("hello world"));
        assert_eq!(u.new_text, "this is");
    }
}
