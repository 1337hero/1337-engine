//! Qwen4 tiktoken BPE tokenizer (`tiktoken.model` + `tokenizer_config.json`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde_json::Value;
use unicode_general_category::{GeneralCategory as GC, get_general_category};

fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GC::UppercaseLetter
            | GC::LowercaseLetter
            | GC::TitlecaseLetter
            | GC::ModifierLetter
            | GC::OtherLetter
    )
}

fn is_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        GC::NonspacingMark | GC::SpacingMark | GC::EnclosingMark
    )
}

fn is_letter_or_mark(c: char) -> bool {
    is_letter(c) || is_mark(c)
}

fn is_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GC::DecimalNumber | GC::LetterNumber | GC::OtherNumber
    )
}

/// Split `text` according to Qwen4's tiktoken pre-tokeniser regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenise(text: &str) -> Vec<&str> {
    let cs: Vec<char> = text.chars().collect();
    let idx: Vec<usize> = text
        .char_indices()
        .map(|(b, _)| b)
        .chain(std::iter::once(text.len()))
        .collect();
    let n = cs.len();
    let mut out = Vec::new();
    let mut i = 0;

    while i < n {
        let c = cs[i];
        let mut end = None;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && i + 1 < n {
            let a = cs[i + 1].to_ascii_lowercase();
            if matches!(a, 's' | 't' | 'm' | 'd') {
                end = Some(i + 2);
            } else if i + 2 < n {
                let b = cs[i + 2].to_ascii_lowercase();
                if matches!((a, b), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    end = Some(i + 3);
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if end.is_none() {
            if is_letter_or_mark(c) {
                let mut j = i + 1;
                while j < n && is_letter_or_mark(cs[j]) {
                    j += 1;
                }
                end = Some(j);
            } else if !matches!(c, '\r' | '\n')
                && !is_letter(c)
                && !is_number(c)
                && i + 1 < n
                && is_letter_or_mark(cs[i + 1])
            {
                let mut j = i + 2;
                while j < n && is_letter_or_mark(cs[j]) {
                    j += 1;
                }
                end = Some(j);
            }
        }

        // 3. \p{N}
        if end.is_none() && is_number(c) {
            end = Some(i + 1);
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if end.is_none() {
            let mut j = i;
            if c == ' ' && i + 1 < n {
                let d = cs[i + 1];
                if !d.is_whitespace() && !is_letter_or_mark(d) && !is_number(d) {
                    j = i + 1;
                }
            }
            if j < n && !cs[j].is_whitespace() && !is_letter_or_mark(cs[j]) && !is_number(cs[j]) {
                j += 1;
                while j < n
                    && !cs[j].is_whitespace()
                    && !is_letter_or_mark(cs[j])
                    && !is_number(cs[j])
                {
                    j += 1;
                }
                while j < n && matches!(cs[j], '\r' | '\n') {
                    j += 1;
                }
                end = Some(j);
            }
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if end.is_none() && c.is_whitespace() {
            let mut j = i;
            while j < n && cs[j].is_whitespace() {
                j += 1;
            }
            end = match (i..j).rev().find(|&k| matches!(cs[k], '\r' | '\n')) {
                Some(k) => Some(k + 1),
                None if j < n && j - i > 1 => Some(j - 1),
                None => Some(j),
            };
        }

        let j = end.unwrap_or(i + 1);
        out.push(&text[idx[i]..idx[j]]);
        i = j;
    }

    out
}

const UNK: u32 = u32::MAX;

pub struct Tokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    ranks: HashMap<Vec<u8>, u32>,
    pub bos: u32,
    pub eos: u32,
    pub token_types: Vec<i32>,
    specials: Vec<(u32, String)>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("invalid base64 length {}", bytes.len()));
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte {b:#x}")),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn tiktoken_bpe(ranks: &HashMap<Vec<u8>, u32>, piece: &[u8], out: &mut Vec<u32>) {
    if piece.is_empty() {
        return;
    }
    if let Some(&rank) = ranks.get(piece) {
        out.push(rank);
        return;
    }
    if piece.len() == 1 {
        out.push(UNK);
        return;
    }
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank = (u32::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let rank = ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));

    let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
        if i + 3 < parts.len() {
            ranks
                .get(&piece[parts[i].0..parts[i + 3].0])
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    while min_rank.0 != u32::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(&parts, i - 1);
        }
        parts[i].1 = get_rank(&parts, i);
        parts.remove(i + 1);

        min_rank = (u32::MAX, usize::MAX);
        for (idx, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, idx);
            }
        }
    }

    for w in parts.windows(2) {
        out.push(ranks.get(&piece[w[0].0..w[1].0]).copied().unwrap_or(UNK));
    }
}

impl Tokenizer {
    /// Minimal 256-token single-byte tokenizer for CPU unit/regression tests.
    #[allow(dead_code)]
    pub fn from_byte_vocab() -> Self {
        let mut id_to_bytes = Vec::with_capacity(256);
        let mut ranks = HashMap::with_capacity(256);
        for b in 0..=255u8 {
            id_to_bytes.push(vec![b]);
            ranks.insert(vec![b], b as u32);
        }
        Self {
            id_to_bytes,
            ranks,
            bos: 0,
            eos: 0,
            token_types: vec![1; 256],
            specials: Vec::new(),
        }
    }

    /// Load a Qwen4 tiktoken tokenizer from a checkpoint directory containing
    /// `tiktoken.model` and `tokenizer_config.json`.
    pub fn from_qwen4_dir(dir: &Path) -> Result<Self, String> {
        let tiktoken_path = dir.join("tiktoken.model");
        let tiktoken_text = fs::read_to_string(&tiktoken_path)
            .map_err(|e| format!("read {}: {e}", tiktoken_path.display()))?;

        let mut base_entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(250_000);
        for (line_no, line) in tiktoken_text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts
                .next()
                .ok_or_else(|| format!("tiktoken.model:{}: missing token", line_no + 1))?;
            let rank_s = parts
                .next()
                .ok_or_else(|| format!("tiktoken.model:{}: missing rank", line_no + 1))?;
            let rank: u32 = rank_s
                .parse()
                .map_err(|e| format!("tiktoken.model:{}: bad rank {rank_s:?}: {e}", line_no + 1))?;
            let raw =
                decode_base64(b64).map_err(|e| format!("tiktoken.model:{}: {e}", line_no + 1))?;
            base_entries.push((rank, raw));
        }

        let num_base = base_entries.len();
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); num_base];
        let mut seen = vec![false; num_base];
        let mut ranks = HashMap::with_capacity(num_base);
        for (rank, raw) in base_entries {
            let idx = rank as usize;
            if idx >= num_base || seen[idx] {
                return Err(format!(
                    "tiktoken.model: non-contiguous or duplicate rank {rank}"
                ));
            }
            seen[idx] = true;
            ranks.insert(raw.clone(), rank);
            id_to_bytes[idx] = raw;
        }

        let cfg_path = dir.join("tokenizer_config.json");
        let cfg_text = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let cfg: Value = serde_json::from_str(&cfg_text)
            .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;

        let mut added: HashMap<usize, (String, bool)> = HashMap::new();
        let mut max_id = num_base + 276;
        if let Some(obj) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
            for (k, v) in obj {
                let id: usize = k
                    .parse()
                    .map_err(|e| format!("tokenizer_config.json: bad token id {k:?}: {e}"))?;
                let content = v
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("tokenizer_config.json: token {id} missing content"))?
                    .to_string();
                let is_special = v.get("special").and_then(Value::as_bool).unwrap_or(true);
                added.insert(id, (content, is_special));
                max_id = max_id.max(id + 1);
            }
        }

        id_to_bytes.resize(max_id, Vec::new());
        let mut token_types = vec![1i32; max_id];
        let mut specials = Vec::with_capacity(max_id - num_base);
        let mut special_name_to_id = HashMap::with_capacity(max_id - num_base);

        for id in num_base..max_id {
            let (content, is_special) = added
                .remove(&id)
                .unwrap_or_else(|| (format!("<|reserved_token_{id}|>"), true));
            let is_control = is_special && content.starts_with("<|") && content.ends_with("|>");
            id_to_bytes[id] = content.as_bytes().to_vec();
            token_types[id] = if is_control { 3 } else { 4 };
            special_name_to_id.insert(content.clone(), id as u32);
            specials.push((id as u32, content));
        }
        specials.sort_by_key(|token| std::cmp::Reverse(token.1.len()));

        let eos_name = cfg
            .get("eos_token")
            .and_then(Value::as_str)
            .unwrap_or("<|im_end|>");
        let pad_name = cfg
            .get("pad_token")
            .and_then(Value::as_str)
            .unwrap_or("<|endoftext|>");
        let eos = special_name_to_id
            .get(eos_name)
            .copied()
            .ok_or_else(|| format!("eos_token {eos_name:?} not found in vocab"))?;
        let bos = special_name_to_id.get(pad_name).copied().unwrap_or(eos);

        Ok(Self {
            id_to_bytes,
            ranks,
            bos,
            eos,
            token_types,
            specials,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn validate_id(&self, id: u64) -> Result<u32, String> {
        let vocab = self.vocab_size();
        if id < vocab as u64 {
            Ok(id as u32)
        } else {
            Err(format!("token id {id} out of range (vocab size {vocab})"))
        }
    }

    pub fn validate_ids(&self, ids: &[u32]) -> Result<(), String> {
        for &id in ids {
            self.validate_id(u64::from(id))?;
        }
        Ok(())
    }

    pub fn decode_id(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.decode_id(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        self.encode_segment(text, allow_special)
    }

    /// Encode a single chat segment with explicit control-token recognition (`allow_special`).
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if allow_special {
            self.encode_with_specials(text, &mut out);
        } else {
            self.encode_plain(text, &mut out);
        }
        out
    }

    fn encode_with_specials(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let mut hit: Option<(usize, u32, usize)> = None;
            for (id, s) in &self.specials {
                if let Some(pos) = rest.find(s.as_str())
                    && hit.is_none_or(|(p, _, _)| pos < p)
                {
                    hit = Some((pos, *id, s.len()));
                }
            }
            match hit {
                Some((pos, id, len)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, out);
                    rest = "";
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenise(text) {
            tiktoken_bpe(&self.ranks, piece.as_bytes(), out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_words_and_space() {
        assert_eq!(pretokenise("Hello, world!"), ["Hello", ",", " world", "!"]);
    }

    #[test]
    fn split_contraction() {
        assert_eq!(pretokenise("don't I'VE"), ["don", "'t", " I", "'VE"]);
    }

    #[test]
    fn split_digits_individually() {
        assert_eq!(pretokenise("a123b"), ["a", "1", "2", "3", "b"]);
    }

    #[test]
    fn split_punctuation_run() {
        assert_eq!(
            pretokenise("foo -> bar\n\n"),
            ["foo", " ->", " bar", "\n\n"]
        );
    }

    #[test]
    fn split_newline_keeps_leading_space() {
        assert_eq!(pretokenise("a  \n b"), ["a", "  \n", " b"]);
    }
}
