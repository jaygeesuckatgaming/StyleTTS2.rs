//! Debug helper: print phonemizer-compatible IPA, tokens and ids for text args or stdin lines.
use std::io::{BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("PIPER_ESPEAKNG_DATA_DIRECTORY").is_none() {
        styletts2_phonemize::set_espeak_data_dir(std::path::Path::new(
            r"C:\Program Files\eSpeak NG",
        ));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    if args.is_empty() {
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            let ipa = styletts2_phonemize::phonemize(&line)?;
            let joined = styletts2_phonemize::phonemize_for_styletts2(&line)?;
            let ids = styletts2_phonemize::symbols::encode_for_styletts2(&joined);
            writeln!(
                out,
                "{}",
                serde_json::json!({
                    "text": line, "ipa": ipa, "joined": joined, "ids": ids
                })
            )?;
        }
    } else {
        for line in args {
            let ipa = styletts2_phonemize::phonemize(&line)?;
            let joined = styletts2_phonemize::phonemize_for_styletts2(&line)?;
            let ids = styletts2_phonemize::symbols::encode_for_styletts2(&joined);
            writeln!(
                out,
                "{}",
                serde_json::json!({
                    "text": line, "ipa": ipa, "joined": joined, "ids": ids
                })
            )?;
        }
    }
    Ok(())
}
