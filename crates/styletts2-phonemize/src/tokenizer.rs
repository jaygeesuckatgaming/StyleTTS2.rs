//! Port of the parts of NLTK's `word_tokenize` (sent_tokenize + TreebankWordTokenizer)
//! that matter for eSpeak IPA strings, matching NLTK 3.10 behaviour.

use regex::Regex;
use std::sync::OnceLock;

struct Rules {
    starting_quotes: Vec<(Regex, &'static str)>,
    punctuation: Vec<(Regex, &'static str)>,
    parens: Regex,
    double_dashes: Regex,
    ending_quotes: Vec<(Regex, &'static str)>,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| Rules {
        starting_quotes: vec![
            (Regex::new(r#"^\""#).unwrap(), "``"),
            (Regex::new(r"(``)").unwrap(), " $1 "),
            (Regex::new(r#"([ \(\[{<])("|'{2})"#).unwrap(), "$1 `` "),
        ],
        punctuation: vec![
            (Regex::new(r"([:,])([^\d])").unwrap(), " $1 $2"),
            (Regex::new(r"([:,])$").unwrap(), " $1 "),
            (Regex::new(r"\.\.\.").unwrap(), " ... "),
            (Regex::new(r"[;@#$%&]").unwrap(), " $0 "),
            (
                Regex::new(r#"([^\.])(\.)([\]\)}>"']*)\s*$"#).unwrap(),
                "$1 $2$3 ",
            ),
            (Regex::new(r"[?!]").unwrap(), " $0 "),
            (Regex::new(r"([^'])' ").unwrap(), "$1 ' "),
        ],
        parens: Regex::new(r"[\]\[\(\){}<>]").unwrap(),
        double_dashes: Regex::new(r"--").unwrap(),
        ending_quotes: vec![
            (Regex::new(r"''").unwrap(), " '' "),
            (Regex::new(r#"""#).unwrap(), " '' "),
            (
                Regex::new(r"([^' ])('[sS]|'[mM]|'[dD]|') ").unwrap(),
                " $1 $2 ",
            ),
            (
                Regex::new(r"([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) ").unwrap(),
                " $1 $2 ",
            ),
        ],
    })
}

/// Approximates NLTK `sent_tokenize` for phoneme strings: splits after runs of
/// [.!?] when followed by whitespace (or end of text).
fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if matches!(chars[i], '.' | '!' | '?') {
            // consume the punctuation run
            let mut j = i;
            while j < chars.len() && matches!(chars[j], '.' | '!' | '?') {
                j += 1;
            }
            let at_boundary = j == chars.len() || chars[j].is_whitespace();
            if at_boundary {
                let s: String = chars[start..j].iter().collect();
                if !s.trim().is_empty() {
                    out.push(s);
                }
                start = j;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    if start < chars.len() {
        let s: String = chars[start..].iter().collect();
        if !s.trim().is_empty() {
            out.push(s);
        }
    }
    out
}

fn treebank_tokenize(text: &str) -> Vec<String> {
    let r = rules();
    let mut s = text.to_string();
    for (re, sub) in &r.starting_quotes {
        s = re.replace_all(&s, *sub).into_owned();
    }
    for (re, sub) in &r.punctuation {
        s = re.replace_all(&s, *sub).into_owned();
    }
    s = r.parens.replace_all(&s, " $0 ").into_owned();
    s = r.double_dashes.replace_all(&s, " -- ").into_owned();
    s = format!(" {} ", s);
    for (re, sub) in &r.ending_quotes {
        s = re.replace_all(&s, *sub).into_owned();
    }
    s.split_whitespace().map(|t| t.to_string()).collect()
}

/// Equivalent of NLTK's `word_tokenize` on IPA output.
pub fn word_tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for sentence in split_sentences(text) {
        tokens.extend(treebank_tokenize(&sentence));
    }
    tokens
}
