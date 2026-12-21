//! StyleTTS2 text front-end: eSpeak NG phonemizer (via `phonemizer`-compatible
//! punctuation handling) + NLTK-compatible tokenizer + the upstream symbol table.
//!
//! Mirrors Python:
//! ```python
//! global_phonemizer = phonemizer.backend.EspeakBackend(
//!     language='en-us', preserve_punctuation=True, with_stress=True)
//! ps = global_phonemizer.phonemize([text])[0]
//! ps = ' '.join(word_tokenize(ps))
//! tokens = TextCleaner()(ps); tokens.insert(0, 0)
//! ```

pub mod symbols;
pub mod tokenizer;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhonemizeError {
    #[error("espeak-ng failed: {0}")]
    Espeak(String),
    #[error("text contains a NUL byte")]
    Nul,
}

/// Default eSpeak voice used by StyleTTS2.
pub const DEFAULT_VOICE: &str = "en-us";

/// Optional data directory setup for the statically linked eSpeak NG.
/// Must be called before the first phonemize call. `dir` must contain
/// `espeak-ng-data/`.
pub fn set_espeak_data_dir(dir: &std::path::Path) {
    if std::env::var_os("PIPER_ESPEAKNG_DATA_DIRECTORY").is_none() {
        std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", dir);
    }
}

/// eSpeak NG 1.52 data files bundled into this crate so the binary is
/// self-contained and users never need to install eSpeak NG separately.
static BUNDLED_ESPEAK_DATA: include_dir::Dir<'static> =
    include_dir::include_dir!("$CARGO_MANIFEST_DIR/assets/espeak-ng-data");
const BUNDLED_DATA_VERSION: &str = "espeak-ng-1.52-bundled-1";

fn extract_bundled_data(dir: &include_dir::Dir<'_>, out: &std::path::Path) -> std::io::Result<()> {
    for entry in dir.entries() {
        let path = out.join(entry.path());
        match entry {
            include_dir::DirEntry::Dir(sub) => {
                std::fs::create_dir_all(&path)?;
                extract_bundled_data(sub, out)?;
            }
            include_dir::DirEntry::File(file) => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&path, file.contents())?;
            }
        }
    }
    Ok(())
}

/// Extracts the bundled `espeak-ng-data` into a writable per-user cache folder
/// on first use and returns the folder that contains `espeak-ng-data/`.
fn ensure_bundled_data() -> Option<std::path::PathBuf> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        roots.push(std::path::PathBuf::from(local).join("Audio Mixer PRO"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }
    roots.push(std::env::temp_dir().join("amp_voicechanger"));
    for root in roots {
        let data_dir = root.join("espeak-ng-data");
        let marker = root.join(".espeak-ng-data-version");
        let up_to_date = std::fs::read_to_string(&marker)
            .map(|v| v.trim() == BUNDLED_DATA_VERSION)
            .unwrap_or(false)
            && data_dir.join("en_dict").exists();
        if up_to_date {
            return Some(root);
        }
        let _ = std::fs::remove_dir_all(&data_dir);
        if std::fs::create_dir_all(&data_dir).is_err() {
            continue;
        }
        if extract_bundled_data(&BUNDLED_ESPEAK_DATA, &data_dir).is_ok()
            && std::fs::write(&marker, BUNDLED_DATA_VERSION).is_ok()
        {
            return Some(root);
        }
    }
    None
}

/// Finds `espeak-ng-data` if the data directory env var is not already set.
/// Search order: next to the executable, current directory, the bundled
/// eSpeak NG 1.52 data (extracted on first use), then an installed eSpeak NG.
pub fn auto_detect_data_dir() {
    if std::env::var_os("PIPER_ESPEAKNG_DATA_DIRECTORY").is_some() {
        return;
    }
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    for cand in candidates {
        if cand.join("espeak-ng-data").join("en_dict").exists() {
            std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &cand);
            return;
        }
    }
    if let Some(root) = ensure_bundled_data() {
        std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &root);
        return;
    }
    for cand in [
        std::path::PathBuf::from(r"C:\Program Files\eSpeak NG"),
        std::path::PathBuf::from(r"C:\Program Files (x86)\eSpeak NG"),
    ] {
        if cand.join("espeak-ng-data").exists() {
            std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &cand);
            return;
        }
    }
}

/// Punctuation marks tracked by phonemizer's `Punctuation` class (default marks).
const MARKS: &[char] = &[
    ';', ':', ',', '.', '!', '?', '\u{a1}', '\u{bf}', '\u{2014}', '\u{2026}', '"', '\u{ab}',
    '\u{bb}', '\u{201c}', '\u{201d}', '(', ')', '{', '}', '[', ']',
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark {
    pub mark: String,
    pub position: MarkPosition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkPosition {
    Begin,
    End,
    Inside,
    Alone,
}

fn is_mark_at(chars: &[char], i: usize) -> bool {
    let c = chars[i];
    if !MARKS.contains(&c) {
        return false;
    }
    // Decimal separators between digits are not punctuation.
    if c == '.' || c == ',' {
        let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
        let next_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
        if prev_digit && next_digit {
            return false;
        }
    }
    true
}

/// Returns the byte-index ranges of punctuation runs, mirroring phonemizer's
/// `Punctuation._marks_re` = `(\s*(?:mark)+\s*)+`.
fn mark_matches(line: &str) -> Vec<(usize, usize)> {
    let chars: Vec<char> = line.chars().collect();
    let mut matches = Vec::new();
    let mut byte_pos = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        // Try to start a run: skip whitespace, then require a mark.
        let mut j = i;
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        if j >= chars.len() || !is_mark_at(&chars, j) {
            byte_pos += chars[i].len_utf8();
            i += 1;
            continue;
        }
        // We have whitespace* + mark at j. Consume the repeated group.
        let start_char = i;
        let mut end_char = j;
        loop {
            // consume mark+
            while end_char < chars.len() && is_mark_at(&chars, end_char) {
                end_char += 1;
            }
            // consume whitespace*
            let mut k = end_char;
            while k < chars.len() && chars[k].is_whitespace() {
                k += 1;
            }
            // another group only if another mark follows
            if k < chars.len() && is_mark_at(&chars, k) {
                end_char = k;
            } else {
                end_char = k;
                break;
            }
        }
        let start_byte = byte_pos;
        let end_byte = start_byte
            + chars[start_char..end_char]
                .iter()
                .map(|c| c.len_utf8())
                .sum::<usize>();
        matches.push((start_byte, end_byte));
        byte_pos = end_byte;
        i = end_char;
    }
    matches
}

/// Port of `phonemizer.punctuation.Punctuation.preserve`.
pub fn preserve_punctuation(line: &str) -> (Vec<String>, Vec<Mark>) {
    let ranges = mark_matches(line);
    if ranges.is_empty() {
        return (vec![line.to_string()], Vec::new());
    }
    if ranges.len() == 1 && ranges[0].0 == 0 && ranges[0].1 == line.len() {
        return (
            Vec::new(),
            vec![Mark {
                mark: line.to_string(),
                position: MarkPosition::Alone,
            }],
        );
    }
    let mut marks = Vec::new();
    for (idx, &(s, e)) in ranges.iter().enumerate() {
        let mark = &line[s..e];
        let position = if idx == 0 && line.starts_with(mark) {
            MarkPosition::Begin
        } else if idx == ranges.len() - 1 && line.ends_with(mark) {
            MarkPosition::End
        } else {
            MarkPosition::Inside
        };
        marks.push(Mark {
            mark: mark.to_string(),
            position,
        });
    }
    let mut chunks = Vec::new();
    let mut rest = line.to_string();
    for m in &marks {
        let parts: Vec<&str> = rest.split(&m.mark).collect();
        chunks.push(parts[0].to_string());
        rest = parts[1..].join(&m.mark);
    }
    chunks.push(rest);
    (chunks, marks)
}

/// Port of `phonemizer.punctuation.Punctuation.restore` with
/// `Separator(phone='', word=' ', strip=False)` (the StyleTTS2 configuration).
pub fn restore_punctuation(mut text: Vec<String>, mut marks: Vec<Mark>) -> String {
    // Restore works on a list of lines; we concatenate the result.
    let mut punctuated: Vec<String> = Vec::new();
    let mut pos = 0usize;
    while !text.is_empty() || !marks.is_empty() {
        if marks.is_empty() {
            for mut line in text.drain(..) {
                if !line.ends_with(' ') {
                    line.push(' ');
                }
                punctuated.push(line);
            }
        } else if text.is_empty() {
            let joined: String = marks
                .iter()
                .map(|m| m.mark.replace(' ', " "))
                .collect::<Vec<_>>()
                .join("");
            punctuated.push(joined);
            marks.clear();
        } else {
            let current = marks[0].clone();
            if current.index_eq(pos) {
                marks.remove(0);
                let mark = current.mark.replace(' ', " ");
                if text[0].ends_with(' ') {
                    let n = text[0].len() - 1;
                    text[0].truncate(n);
                }
                match current.position {
                    MarkPosition::Begin => {
                        text[0] = format!("{}{}", mark, text[0]);
                    }
                    MarkPosition::End => {
                        let t = text.remove(0);
                        let extra = if mark.ends_with(' ') { "" } else { " " };
                        punctuated.push(format!("{}{}{}", t, mark, extra));
                        pos += 1;
                    }
                    MarkPosition::Alone => {
                        let extra = if mark.ends_with(' ') { "" } else { " " };
                        punctuated.push(format!("{}{}", mark, extra));
                        pos += 1;
                    }
                    MarkPosition::Inside => {
                        if text.len() == 1 {
                            text[0].push_str(&mark);
                        } else {
                            let first = text.remove(0);
                            text[0] = format!("{}{}{}", first, mark, text[0]);
                        }
                    }
                }
            } else {
                let t = text.remove(0);
                punctuated.push(t);
                pos += 1;
            }
        }
    }
    // phonemizer joins the restored lines of one input with the word separator
    punctuated
        .iter()
        .filter(|l| !l.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
}

impl Mark {
    fn index_eq(&self, _pos: usize) -> bool {
        // All marks belong to the single input line (index 0) in this port.
        true
    }
}

/// Post-process a raw eSpeak phoneme line like phonemizer's
/// `EspeakBackend._postprocess_line` with stress kept and tie/phone separator off.
fn postprocess_espeak_line(raw: &str) -> String {
    let mut line = raw.trim().replace('\n', " ").replace("  ", " ");
    while line.contains("__") {
        line = line.replace("__", "_");
    }
    line = line.replace("_ ", " ");
    // Strip inline language-switch markers "(xx)".
    let mut cleaned = String::with_capacity(line.len());
    let mut depth = 0usize;
    for c in line.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => cleaned.push(c),
            _ => {}
        }
    }
    cleaned
        .split(' ')
        .map(|w| w.trim().replace('_', ""))
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

/// Raw eSpeak NG phonemization of one punctuation-free chunk.
fn espeak_chunk(chunk: &str) -> Result<String, PhonemizeError> {
    let sentences = espeak_rs::text_to_phonemes(chunk, DEFAULT_VOICE, None)
        .map_err(|e| PhonemizeError::Espeak(e.to_string()))?;
    let joined = sentences.join(" ");
    let mut line = postprocess_espeak_line(&joined);
    // Some eSpeak builds append a clause terminator period even when the input
    // has no punctuation; phonemizer's output (eSpeak 1.52) does not.
    while line.ends_with('.') {
        line.pop();
        line = line.trim_end().to_string();
    }
    Ok(line)
}

/// Equivalent of `phonemizer.backend.EspeakBackend(language='en-us',
/// preserve_punctuation=True, with_stress=True).phonemize([text])[0]`.
pub fn phonemize(text: &str) -> Result<String, PhonemizeError> {
    let line = text.replace(['\n', '\r'], " ");
    let (chunks, marks) = preserve_punctuation(&line);
    let mut phonemized = Vec::new();
    for chunk in chunks {
        if chunk.trim().is_empty() {
            continue;
        }
        phonemized.push(espeak_chunk(chunk.trim())?);
    }
    Ok(restore_punctuation(phonemized, marks).trim().to_string())
}

/// Full StyleTTS2 text front-end: returns the space-joined token string that is
/// fed to `TextCleaner`.
pub fn phonemize_for_styletts2(text: &str) -> Result<String, PhonemizeError> {
    let ipa = phonemize(text)?;
    Ok(tokenizer::word_tokenize(&ipa).join(" "))
}

/// Returns the StyleTTS2 token ids (with the leading pad token 0).
pub fn text_to_ids(text: &str) -> Result<Vec<u32>, PhonemizeError> {
    let tokenized = phonemize_for_styletts2(text)?;
    Ok(symbols::encode_for_styletts2(&tokenized))
}
