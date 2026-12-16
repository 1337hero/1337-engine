//! Qwen4 tiktoken BPE tokenizer (`tiktoken.model` + `tokenizer_config.json`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde_json::Value;
use unicode_general_category::{GeneralCategory as GC, get_general_category};
use unicode_normalization::UnicodeNormalization;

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
const MAX_VOCAB_SIZE: usize = 4_000_000;

enum BpeModel {
    Tiktoken {
        ranks: HashMap<Vec<u8>, u32>,
    },
    HfMerges {
        byte_ids: Box<[u32; 256]>,
        merges: HashMap<(u32, u32), (u32, u32)>,
    },
}

pub struct Tokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    bpe: BpeModel,
    nfc: bool,
    pub bos: u32,
    pub eos: u32,
    pub token_types: Vec<i32>,
    specials: Vec<(u32, String)>,
}

fn checked_vocab_len(id: u32, context: &str) -> Result<usize, String> {
    let idx = usize::try_from(id)
        .map_err(|_| format!("{context}: token id {id} exceeds platform usize"))?;
    let len = idx
        .checked_add(1)
        .ok_or_else(|| format!("{context}: token id {id} overflows table size"))?;
    if len > MAX_VOCAB_SIZE {
        return Err(format!(
            "{context}: token id {id} exceeds maximum supported vocab size {MAX_VOCAB_SIZE}"
        ));
    }
    Ok(len)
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
    for chunk in bytes.as_chunks::<4>().0 {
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

fn hf_bpe(
    piece: &[u8],
    byte_ids: &[u32; 256],
    merges: &HashMap<(u32, u32), (u32, u32)>,
    out: &mut Vec<u32>,
) {
    if piece.is_empty() {
        return;
    }
    if piece.len() == 1 {
        out.push(byte_ids[piece[0] as usize]);
        return;
    }
    let mut word: Vec<u32> = piece.iter().map(|&b| byte_ids[b as usize]).collect();
    while word.len() >= 2 {
        let mut best: Option<(u32, u32, u32, u32)> = None;
        for w in word.windows(2) {
            if let Some(&(rank, merged)) = merges.get(&(w[0], w[1]))
                && best.is_none_or(|(best_rank, _, _, _)| rank < best_rank)
            {
                best = Some((rank, w[0], w[1], merged));
            }
        }
        let Some((_, left, right, merged)) = best else {
            break;
        };
        let mut i = 0;
        let mut write = 0;
        while i < word.len() {
            if i + 1 < word.len() && word[i] == left && word[i + 1] == right {
                word[write] = merged;
                write += 1;
                i += 2;
            } else {
                word[write] = word[i];
                write += 1;
                i += 1;
            }
        }
        word.truncate(write);
    }
    out.extend_from_slice(&word);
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
            bpe: BpeModel::Tiktoken { ranks },
            nfc: false,
            bos: 0,
            eos: 0,
            token_types: vec![1; 256],
            specials: Vec::new(),
        }
    }

    /// Load whichever tokenizer the model directory carries: Qwen4's `tiktoken.model`,
    /// or a HuggingFace `tokenizer.json` (GPT-2 byte-level BPE + added tokens).
    pub fn from_model_dir(dir: &Path) -> Result<Self, String> {
        if dir.join("tiktoken.model").exists() {
            return Self::from_qwen4_dir(dir);
        }
        if dir.join("tokenizer.json").exists() {
            return Self::from_tokenizer_json_dir(dir);
        }
        Err(format!(
            "{} has neither tiktoken.model nor tokenizer.json",
            dir.display()
        ))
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
            bpe: BpeModel::Tiktoken { ranks },
            nfc: false,
            bos,
            eos,
            token_types,
            specials,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// End-of-sequence token id from the loaded tokenizer metadata.
    #[allow(dead_code)]
    pub fn eos_id(&self) -> u32 {
        self.eos
    }

    /// The `<|im_end|>` id from the loaded special tokens, when the model defines one.
    #[allow(dead_code)]
    pub fn im_end_id(&self) -> Option<u32> {
        self.specials
            .iter()
            .find(|(_, s)| s == "<|im_end|>")
            .map(|(id, _)| *id)
    }

    /// HuggingFace `tokenizer.json` (GPT-2 byte-level BPE) plus added-token metadata.
    /// Encodes using `model.merges` pair priorities and optional NFC normalization to
    /// preserve exact parity with HuggingFace `tokenizers`.
    fn from_tokenizer_json_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("tokenizer.json");
        let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root: Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let nfc = match root.get("normalizer") {
            None | Some(Value::Null) => false,
            Some(Value::Object(obj)) if obj.get("type").and_then(Value::as_str) == Some("NFC") => {
                true
            }
            Some(other) => {
                return Err(format!("tokenizer.json: unsupported normalizer: {other}"));
            }
        };
        let model = root
            .get("model")
            .ok_or("tokenizer.json: missing `model` object")?;
        let vocab = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or("tokenizer.json: missing `model.vocab` object")?;

        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab.len());
        let mut vocab_by_str: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
        let mut byte_ids = [u32::MAX; 256];
        for (token, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    format!("tokenizer.json: vocab id for {token:?} is not a valid u32")
                })?;
            let needed = checked_vocab_len(id, "tokenizer.json")?;
            let bytes = byte_level_to_bytes(token)?;
            if bytes.len() == 1 {
                byte_ids[bytes[0] as usize] = id;
            }
            if needed > id_to_bytes.len() {
                id_to_bytes.resize(needed, Vec::new());
            }
            id_to_bytes[id as usize] = bytes;
            vocab_by_str.insert(token.as_str(), id);
        }
        if let Some(missing) = byte_ids.iter().position(|&id| id == u32::MAX) {
            return Err(format!(
                "tokenizer.json: model.vocab missing single-byte token for 0x{missing:02X}"
            ));
        }

        let merges_val = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or("tokenizer.json: missing `model.merges` array")?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_val.len());
        let mut merged_key = String::new();
        for (i, merge) in merges_val.iter().enumerate() {
            let rank = u32::try_from(i)
                .map_err(|_| format!("tokenizer.json: model.merges exceeds u32::MAX at {i}"))?;
            let (left, right) = match merge {
                Value::String(s) => s.split_once(' ').ok_or_else(|| {
                    format!("tokenizer.json: merge {i}: expected 'left right', got {s:?}")
                })?,
                Value::Array(pair) if pair.len() == 2 => (
                    pair[0].as_str().ok_or_else(|| {
                        format!("tokenizer.json: merge {i}: left is not a string")
                    })?,
                    pair[1].as_str().ok_or_else(|| {
                        format!("tokenizer.json: merge {i}: right is not a string")
                    })?,
                ),
                other => {
                    return Err(format!(
                        "tokenizer.json: merge {i}: unsupported form {other:?}"
                    ));
                }
            };
            let left_id = *vocab_by_str.get(left).ok_or_else(|| {
                format!("tokenizer.json: merge {i}: left {left:?} is not in `model.vocab`")
            })?;
            let right_id = *vocab_by_str.get(right).ok_or_else(|| {
                format!("tokenizer.json: merge {i}: right {right:?} is not in `model.vocab`")
            })?;
            merged_key.clear();
            merged_key.push_str(left);
            merged_key.push_str(right);
            let merged_id = *vocab_by_str.get(merged_key.as_str()).ok_or_else(|| {
                format!("tokenizer.json: merge {i}: result is not in `model.vocab`")
            })?;
            merges
                .entry((left_id, right_id))
                .or_insert((rank, merged_id));
        }

        let cfg_path = dir.join("tokenizer_config.json");
        let config: Value = if cfg_path.exists() {
            let text = fs::read_to_string(&cfg_path)
                .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", cfg_path.display()))?
        } else {
            Value::Null
        };

        let added = added_tokens_from_json(&root, &config)?;
        let mut max_id = id_to_bytes.len();
        for (id, _) in &added {
            max_id = max_id.max(checked_vocab_len(*id, "tokenizer.json")?);
        }
        id_to_bytes.resize(max_id, Vec::new());
        let mut token_types = vec![1i32; max_id];
        let mut specials: Vec<(u32, String)> = Vec::with_capacity(added.len());
        let mut by_content: HashMap<&str, u32> = HashMap::with_capacity(added.len());
        for (id, tok) in &added {
            let Some(content) = tok.get("content").and_then(Value::as_str) else {
                return Err(format!("tokenizer.json: added token {id} missing content"));
            };
            if content.is_empty() {
                return Err(format!(
                    "tokenizer.json: added token {id} has empty content"
                ));
            }
            let is_special = tok.get("special").and_then(Value::as_bool).unwrap_or(true);
            let is_control = is_special && content.starts_with("<|") && content.ends_with("|>");
            id_to_bytes[*id as usize] = content.as_bytes().to_vec();
            token_types[*id as usize] = if is_control { 3 } else { 4 };
            by_content.insert(content, *id);
            specials.push((*id, content.to_string()));
        }
        specials.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));

        let special_id = |key: &str| -> Option<u32> {
            config
                .get(key)
                .and_then(Value::as_str)
                .and_then(|name| by_content.get(name).copied())
        };
        let eos = special_id("eos_token")
            .ok_or("tokenizer_config.json: eos_token not found among added tokens")?;
        let bos = special_id("pad_token").unwrap_or(eos);

        Ok(Self {
            id_to_bytes,
            bpe: BpeModel::HfMerges {
                byte_ids: Box::new(byte_ids),
                merges,
            },
            nfc,
            bos,
            eos,
            token_types,
            specials,
        })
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

    fn maybe_nfc<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if !self.nfc || text.is_ascii() {
            return Cow::Borrowed(text);
        }
        Cow::Owned(text.nfc().collect())
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = self.maybe_nfc(text);
        for piece in pretokenise(&normalized) {
            match &self.bpe {
                BpeModel::Tiktoken { ranks } => tiktoken_bpe(ranks, piece.as_bytes(), out),
                BpeModel::HfMerges { byte_ids, merges } => {
                    hf_bpe(piece.as_bytes(), byte_ids, merges, out);
                }
            }
        }
    }
}

/// Inverse of the GPT-2 byte-to-unicode table. Printable ASCII and the
/// 0xA1-0xFF ranges (minus 0xAD) map to themselves; the remaining bytes map to
/// U+0100 upward in byte order: 0x00-0x20 -> U+0100-U+0120, 0x7F-0xA0 ->
/// U+0121-U+0142, 0xAD -> U+0143.
fn byte_level_to_bytes(token: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(token.len());
    for c in token.chars() {
        let u = u32::from(c);
        let b = if (0x21..=0x7E).contains(&u)
            || (0xA1..=0xAC).contains(&u)
            || (0xAE..=0xFF).contains(&u)
        {
            u as u8
        } else if (0x100..=0x120).contains(&u) {
            (u - 0x100) as u8
        } else if (0x121..=0x142).contains(&u) {
            (u - 0x121 + 127) as u8
        } else if u == 0x143 {
            0xAD
        } else {
            return Err(format!(
                "tokenizer.json: byte-level token {token:?} has char U+{u:04X}"
            ));
        };
        out.push(b);
    }
    Ok(out)
}

/// Added tokens come from `tokenizer.json`'s `added_tokens` array; some
/// checkpoints only carry them in `tokenizer_config.json`'s `added_tokens_decoder`.
fn added_tokens_from_json(root: &Value, cfg: &Value) -> Result<Vec<(u32, Value)>, String> {
    if let Some(list) = root.get("added_tokens").and_then(Value::as_array)
        && (!list.is_empty() || cfg.get("added_tokens_decoder").is_none())
    {
        let mut out = Vec::with_capacity(list.len());
        for tok in list {
            let id = tok
                .get("id")
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .ok_or("tokenizer.json: added token missing numeric id")?;
            out.push((id, tok.clone()));
        }
        out.sort_by_key(|(id, _)| *id);
        return Ok(out);
    }
    let Some(obj) = cfg.get("added_tokens_decoder").and_then(Value::as_object) else {
        return Err("tokenizer.json has no added_tokens and tokenizer_config.json has none".into());
    };
    let mut out = Vec::with_capacity(obj.len());
    for (key, tok) in obj {
        let id: u32 = key
            .parse()
            .map_err(|e| format!("tokenizer_config.json: bad token id {key:?}: {e}"))?;
        out.push((id, tok.clone()));
    }
    out.sort_by_key(|(id, _)| *id);
    Ok(out)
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

    #[test]
    fn byte_level_round_trip() {
        assert_eq!(byte_level_to_bytes("hello").unwrap(), b"hello".to_vec());
        assert_eq!(
            byte_level_to_bytes("\u{120}world").unwrap(),
            b" world".to_vec()
        );
        assert_eq!(
            byte_level_to_bytes("\u{c3}\u{a9}").unwrap(),
            vec![0xC3, 0xA9]
        );
        assert_eq!(byte_level_to_bytes("\u{100}").unwrap(), vec![0x00]);
        assert_eq!(byte_level_to_bytes("\u{121}").unwrap(), vec![0x7F]);
        assert_eq!(byte_level_to_bytes("\u{142}").unwrap(), vec![0xA0]);
        assert_eq!(byte_level_to_bytes("\u{143}").unwrap(), vec![0xAD]);
        assert!(byte_level_to_bytes("\u{20}").is_err());
        assert!(byte_level_to_bytes("\u{144}").is_err());
    }

    fn byte_to_gpt2_char(b: u8) -> char {
        let u = u32::from(b);
        if (0x21..=0x7E).contains(&u) || (0xA1..=0xAC).contains(&u) || (0xAE..=0xFF).contains(&u) {
            char::from_u32(u).unwrap()
        } else if b <= 0x20 {
            char::from_u32(0x100 + u).unwrap()
        } else if b == 0xAD {
            '\u{143}'
        } else {
            char::from_u32(0x121 + (u - 0x7F)).unwrap()
        }
    }

    fn bytes_to_gpt2(bytes: &[u8]) -> String {
        bytes.iter().map(|&b| byte_to_gpt2_char(b)).collect()
    }

    fn write_synthetic_hf_dir(
        tag: &str,
        extra_vocab: &[(&[u8], u32)],
        merges: &[(&[u8], &[u8])],
        normalizer: Value,
        added_tokens: Option<Value>,
        cfg_extra: serde_json::Map<String, Value>,
    ) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("leet-tok-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(byte_to_gpt2_char(b).to_string(), Value::from(u64::from(b)));
        }
        for &(bytes, id) in extra_vocab {
            vocab.insert(bytes_to_gpt2(bytes), Value::from(u64::from(id)));
        }
        let merges_json: Vec<Value> = merges
            .iter()
            .map(|&(l, r)| {
                Value::Array(vec![
                    Value::String(bytes_to_gpt2(l)),
                    Value::String(bytes_to_gpt2(r)),
                ])
            })
            .collect();

        let mut root = serde_json::Map::new();
        root.insert("normalizer".into(), normalizer);
        if let Some(added) = added_tokens {
            root.insert("added_tokens".into(), added);
        }
        let mut model = serde_json::Map::new();
        model.insert("type".into(), Value::String("BPE".into()));
        model.insert("vocab".into(), Value::Object(vocab));
        model.insert("merges".into(), Value::Array(merges_json));
        root.insert("model".into(), Value::Object(model));
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&Value::Object(root)).unwrap(),
        )
        .unwrap();

        let mut cfg = serde_json::Map::new();
        cfg.insert("eos_token".into(), Value::String("<|im_end|>".into()));
        cfg.insert("pad_token".into(), Value::String("<|endoftext|>".into()));
        for (k, v) in cfg_extra {
            cfg.insert(k, v);
        }
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&Value::Object(cfg)).unwrap(),
        )
        .unwrap();
        dir
    }

    #[test]
    fn hf_bpe_follows_merges_not_vocab_ids() {
        let dir = write_synthetic_hf_dir(
            "merges",
            &[
                (b"__", 256),
                (b"in", 257),
                (b"it", 258),
                (b"init", 259),
                (b"___", 260),
                // Multi-byte vocab entries that are NOT reachable via merges:
                (b"_init", 261),
                ("俱乐部".as_bytes(), 262),
            ],
            &[
                (b"_", b"_"),
                (b"i", b"n"),
                (b"i", b"t"),
                (b"in", b"it"),
                (b"__", b"_"),
            ],
            serde_json::json!({"type": "NFC"}),
            Some(serde_json::json!([
                {"id": 270, "content": "<|endoftext|>", "special": true},
                {"id": 271, "content": "<|im_start|>", "special": true},
                {"id": 272, "content": "<|im_end|>", "special": true},
                {"id": 273, "content": "<tool_call>", "special": false},
            ])),
            serde_json::Map::new(),
        );
        let tok = Tokenizer::from_model_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(tok.encode("___init___", false), vec![260, 259, 260]);
        let club = tok.encode("俱乐部", false);
        assert_ne!(club, vec![262]);
        assert_eq!(tok.decode(&club), "俱乐部");
        assert_eq!(
            tok.encode("cafe\u{0301}", false),
            tok.encode("caf\u{00e9}", false)
        );
        assert_eq!(tok.encode("<|im_end|>", true), vec![272]);
        assert!(!tok.encode("hi <|im_end|> bye", false).contains(&272));
        assert_eq!(tok.token_types[272], 3);
        assert_eq!(tok.token_types[273], 4);
    }

    #[test]
    fn hf_loader_preserves_base_vocab_and_validates_inputs() {
        let dir = write_synthetic_hf_dir(
            "small-added",
            &[(b"ab", 300)],
            &[(b"a", b"b")],
            Value::Null,
            Some(serde_json::json!([
                {"id": 260, "content": "<|im_end|>", "special": true},
            ])),
            serde_json::Map::new(),
        );
        let tok = Tokenizer::from_model_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tok.vocab_size(), 301);
        assert_eq!(tok.decode(&[300]), "ab");

        let mut cfg_extra = serde_json::Map::new();
        cfg_extra.insert(
            "added_tokens_decoder".into(),
            serde_json::json!({
                "260": {"content": "<|im_end|>", "special": true},
                "261": {"content": "<|endoftext|>", "special": true}
            }),
        );
        let dir =
            write_synthetic_hf_dir("decoder-fallback", &[], &[], Value::Null, None, cfg_extra);
        let tok = Tokenizer::from_model_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tok.eos, 260);
        assert_eq!(tok.bos, 261);

        let dir = write_synthetic_hf_dir(
            "bad-norm",
            &[],
            &[],
            serde_json::json!({"type": "NFKC"}),
            Some(serde_json::json!([{"id": 260, "content": "<|im_end|>", "special": true}])),
            serde_json::Map::new(),
        );
        assert!(Tokenizer::from_model_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = write_synthetic_hf_dir(
            "empty-added",
            &[],
            &[],
            Value::Null,
            Some(serde_json::json!([
                {"id": 260, "content": "", "special": true},
                {"id": 261, "content": "<|im_end|>", "special": true}
            ])),
            serde_json::Map::new(),
        );
        assert!(Tokenizer::from_model_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = write_synthetic_hf_dir(
            "huge-id",
            &[],
            &[],
            Value::Null,
            Some(serde_json::json!([
                {"id": 4_294_967_295u64, "content": "<|im_end|>", "special": true}
            ])),
            serde_json::Map::new(),
        );
        assert!(Tokenizer::from_model_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local Signal-3.8-27B weights and /tmp/qwen38_tok_golden.json"]
    fn qwen38_tokenizer_matches_hf_oracle() {
        let dir = std::path::Path::new("/home/mikekey/models/hf/Signal-3.8-27B");
        assert!(
            dir.join("tokenizer.json").exists(),
            "missing local Signal-3.8-27B tokenizer.json"
        );
        let tok = Tokenizer::from_model_dir(dir).expect("load qwen3.8 tokenizer");
        assert_eq!(tok.vocab_size(), 248_077);
        assert_eq!(tok.eos, 248_046);
        assert_eq!(tok.bos, 248_044);
        assert_eq!(tok.eos_id(), 248_046);
        assert_eq!(tok.im_end_id(), Some(248_046));
        assert_eq!(tok.token_types[248_045], 3, "<|im_start|> must be control");
        assert_eq!(tok.token_types[248_046], 3, "<|im_end|> must be control");
        assert_eq!(
            tok.token_types[248_058], 4,
            "<tool_call> must pass through to parser"
        );
        assert_eq!(
            tok.token_types[248_068], 4,
            "<think> must pass through to parser"
        );

        assert_eq!(tok.encode("___init___", false), vec![5785, 2251, 5785]);
        assert_eq!(tok.encode("俱乐部", false), vec![98112, 96404, 95938]);
        assert_eq!(
            tok.encode("cafe\u{0301}", false),
            tok.encode("caf\u{00e9}", false)
        );

        let golden_text = std::fs::read_to_string("/tmp/qwen38_tok_golden.json")
            .expect("missing /tmp/qwen38_tok_golden.json");
        let golden: Value = serde_json::from_str(&golden_text).expect("parse golden");
        let cases = golden
            .get("encode")
            .and_then(Value::as_object)
            .expect("encode cases");
        for (text, expect) in cases {
            let expect_ids = expect.get("ids").and_then(Value::as_array).expect("ids");
            let ids = tok.encode(text, true);
            let expect_ids: Vec<u32> = expect_ids
                .iter()
                .map(Value::as_u64)
                .map(|id| id.expect("id as u64") as u32)
                .collect();
            assert_eq!(ids, expect_ids, "encode mismatch for {text:?}");
            let decoded = tok.decode(&ids);
            assert_eq!(decoded, *text, "decode round trip failed for {text:?}");
        }
    }

    #[test]
    #[ignore = "requires local Signal-3.8-27B weights"]
    fn qwen38_specials_and_injection() {
        let dir = std::path::Path::new("/home/mikekey/models/hf/Signal-3.8-27B");
        assert!(
            dir.join("tokenizer.json").exists(),
            "missing local Signal-3.8-27B tokenizer.json"
        );
        let tok = Tokenizer::from_model_dir(dir).expect("load qwen3.8 tokenizer");
        assert_eq!(tok.encode("<|im_start|>", true), vec![248_045]);
        assert_eq!(tok.encode("<|im_end|>", true), vec![248_046]);
        assert_eq!(tok.encode("<think>", true), vec![248_068]);
        let plain = tok.encode("hi <|im_end|> bye", false);
        assert!(!plain.contains(&248_046), "embedded im_end must stay text");
        assert_eq!(tok.decode(&plain), "hi <|im_end|> bye");
    }

    #[test]
    #[ignore = "requires local Signal-3.8-27B and Qwen4 weights"]
    fn qwen38_and_qwen4_pretokenizer_regex_agree() {
        let dir = std::path::Path::new("/home/mikekey/models/hf/Signal-3.8-27B");
        assert!(
            dir.join("tokenizer.json").exists(),
            "missing local Signal-3.8-27B tokenizer.json"
        );
        let raw: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap())
                .unwrap();
        let regex = raw["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
            .as_str()
            .expect("split regex");
        let qwen4_cfg = std::fs::read_to_string(
            "/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ/tokenizer_config.json",
        )
        .expect("missing local Qwen4 tokenizer_config.json");
        let q4 = serde_json::from_str::<Value>(&qwen4_cfg).unwrap()["pretokenize_regex"]
            .as_str()
            .expect("qwen4 pretokenize_regex")
            .to_string();
        assert_eq!(
            regex, q4,
            "pretokenize regex drifted between Qwen4 and Qwen3.8"
        );
    }
}
