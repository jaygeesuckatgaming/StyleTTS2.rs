//! Symbol table copied from StyleTTS2 `text_utils.py` (178 entries, one duplicate `'`).
//! Generated from the upstream table; do not edit by hand.

pub const PAD_ID: u32 = 0;

pub const SYMBOLS: [char; 178] = [
    '\u{24}', '\u{3b}', '\u{3a}', '\u{2c}', '\u{2e}', '\u{21}', '\u{3f}', '\u{a1}', '\u{bf}',
    '\u{2014}', '\u{2026}', '\u{22}', '\u{ab}', '\u{bb}', '\u{201c}', '\u{201d}', '\u{20}',
    '\u{41}', '\u{42}', '\u{43}', '\u{44}', '\u{45}', '\u{46}', '\u{47}', '\u{48}', '\u{49}',
    '\u{4a}', '\u{4b}', '\u{4c}', '\u{4d}', '\u{4e}', '\u{4f}', '\u{50}', '\u{51}', '\u{52}',
    '\u{53}', '\u{54}', '\u{55}', '\u{56}', '\u{57}', '\u{58}', '\u{59}', '\u{5a}', '\u{61}',
    '\u{62}', '\u{63}', '\u{64}', '\u{65}', '\u{66}', '\u{67}', '\u{68}', '\u{69}', '\u{6a}',
    '\u{6b}', '\u{6c}', '\u{6d}', '\u{6e}', '\u{6f}', '\u{70}', '\u{71}', '\u{72}', '\u{73}',
    '\u{74}', '\u{75}', '\u{76}', '\u{77}', '\u{78}', '\u{79}', '\u{7a}', '\u{251}', '\u{250}',
    '\u{252}', '\u{e6}', '\u{253}', '\u{299}', '\u{3b2}', '\u{254}', '\u{255}', '\u{e7}',
    '\u{257}', '\u{256}', '\u{f0}', '\u{2a4}', '\u{259}', '\u{258}', '\u{25a}', '\u{25b}',
    '\u{25c}', '\u{25d}', '\u{25e}', '\u{25f}', '\u{284}', '\u{261}', '\u{260}', '\u{262}',
    '\u{29b}', '\u{266}', '\u{267}', '\u{127}', '\u{265}', '\u{29c}', '\u{268}', '\u{26a}',
    '\u{29d}', '\u{26d}', '\u{26c}', '\u{26b}', '\u{26e}', '\u{29f}', '\u{271}', '\u{26f}',
    '\u{270}', '\u{14b}', '\u{273}', '\u{272}', '\u{274}', '\u{f8}', '\u{275}', '\u{278}',
    '\u{3b8}', '\u{153}', '\u{276}', '\u{298}', '\u{279}', '\u{27a}', '\u{27e}', '\u{27b}',
    '\u{280}', '\u{281}', '\u{27d}', '\u{282}', '\u{283}', '\u{288}', '\u{2a7}', '\u{289}',
    '\u{28a}', '\u{28b}', '\u{2c71}', '\u{28c}', '\u{263}', '\u{264}', '\u{28d}', '\u{3c7}',
    '\u{28e}', '\u{28f}', '\u{291}', '\u{290}', '\u{292}', '\u{294}', '\u{2a1}', '\u{295}',
    '\u{2a2}', '\u{1c0}', '\u{1c1}', '\u{1c2}', '\u{1c3}', '\u{2c8}', '\u{2cc}', '\u{2d0}',
    '\u{2d1}', '\u{2bc}', '\u{2b4}', '\u{2b0}', '\u{2b1}', '\u{2b2}', '\u{2b7}', '\u{2e0}',
    '\u{2e4}', '\u{2de}', '\u{2193}', '\u{2191}', '\u{2192}', '\u{2197}', '\u{2198}', '\u{27}',
    '\u{329}', '\u{27}', '\u{1d7b}',
];

/// Maps a character to its token id (later duplicates win, like the Python dict).
pub fn char_to_id(c: char) -> Option<u32> {
    let mut found = None;
    let mut i = 0;
    while i < SYMBOLS.len() {
        if SYMBOLS[i] == c {
            found = Some(i as u32);
        }
        i += 1;
    }
    found
}

/// Encodes a string like StyleTTS2's `TextCleaner`: unknown chars are skipped.
pub fn encode_chars(text: &str) -> Vec<u32> {
    text.chars().filter_map(char_to_id).collect()
}

/// Full StyleTTS2 input encoding: phoneme ids with the leading pad token (id 0).
pub fn encode_for_styletts2(phonemes: &str) -> Vec<u32> {
    let mut ids = Vec::with_capacity(phonemes.chars().count() + 1);
    ids.push(PAD_ID);
    ids.extend(encode_chars(phonemes));
    ids
}
