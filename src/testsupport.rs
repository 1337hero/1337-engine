//! Fixture resolution for tests that open real model checkpoints or oracle dumps.
//!
//! No test hardcodes an absolute machine path. Every fixture resolves from an environment
//! variable: [`fixture_dir`] returns `None` when the variable is unset, so CPU tests can skip
//! cleanly on a bare checkout, and [`require_fixture`] is the counterpart for `#[ignore]`d
//! tests, whose failure message names the variable and the directory it wants.
//!
//! | Variable | Fixture |
//! |---|---|
//! | `QWEN4_MODEL_DIR` | Qwen4-35B-A3B-FITQ directory |
//! | `DFLASH_DIR` | Qwen4 DFlash2 drafter directory |
//! | `QWEN38_MODEL_DIR` | Qwen3.8-27B-FITQ directory |
//! | `QWEN38_HF_DIR` | HF Signal-3.8-27B directory (tokenizer and chat tests) |
//! | `FITQ_VECTORS_DIR` | FITQ conformance vectors directory |
//! | `FITQ_VECTORS2_DIR` | upstream FITQ 2.0 `vectors_v2` directory |
//! | `QSA_ORACLE_DIR` | oracle dump directory (default `<temp>/qsa_oracle`) |
//! | `QWEN38_TOK_GOLDEN` | Qwen3.8 tokenizer/chat golden file (default `<temp>/qwen38_tok_golden.json`) |
//! | `QWEN4_TOK_GOLDEN` | Qwen4 tokenizer/chat golden file (default `<temp>/qwen4_tok_golden.json`) |

use std::path::PathBuf;

/// Resolves the fixture directory named by an environment variable. `None` means the fixture is
/// not configured; the caller decides whether to skip (CPU tests) or fail (`#[ignore]`d tests).
pub fn fixture_dir(var: &str) -> Option<PathBuf> {
	std::env::var(var).ok().filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// [`fixture_dir`] for `#[ignore]`d tests: panics with a message naming the variable and the
/// directory it wants, instead of a stale machine path.
pub fn require_fixture(var: &str, what: &str) -> PathBuf {
	fixture_dir(var).unwrap_or_else(|| {
		panic!("{what} is not configured. Set ${var} to {what} and rerun with --ignored")
	})
}

/// [`require_fixture`] for tests whose call sites take a borrowed `&Path`: caches one
/// resolution per variable for the process, so the reference outlives the helper's return.
pub fn fixture_ref(var: &'static str, what: &str) -> &'static std::path::Path {
	static CACHE: std::sync::OnceLock<
		std::sync::Mutex<std::collections::HashMap<&'static str, &'static std::path::Path>>,
	> = std::sync::OnceLock::new();
	let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
	let mut guard = cache.lock().expect("fixture cache poisoned");
	if let Some(&path) = guard.get(var) {
		return path;
	}
	let path: &'static std::path::Path = Box::leak(require_fixture(var, what).into_boxed_path());
	guard.insert(var, path);
	path
}

/// Oracle dump directory produced by `1337-engine qsa-oracle <model-dir> full <n>`:
/// `$QSA_ORACLE_DIR`, or `<temp>/qsa_oracle` when unset.
pub fn qsa_oracle_dir() -> PathBuf {
	fixture_dir("QSA_ORACLE_DIR").unwrap_or_else(|| std::env::temp_dir().join("qsa_oracle"))
}

/// Golden tokenizer/chat file for the Qwen3.8 tests: `$QWEN38_TOK_GOLDEN`, or
/// `<temp>/qwen38_tok_golden.json` when unset.
pub fn qwen38_tok_golden_path() -> PathBuf {
	fixture_dir("QWEN38_TOK_GOLDEN")
		.unwrap_or_else(|| std::env::temp_dir().join("qwen38_tok_golden.json"))
}

/// Golden tokenizer/chat file for the Qwen4 tests: `$QWEN4_TOK_GOLDEN`, or
/// `<temp>/qwen4_tok_golden.json` when unset.
pub fn qwen4_tok_golden_path() -> PathBuf {
	fixture_dir("QWEN4_TOK_GOLDEN")
		.unwrap_or_else(|| std::env::temp_dir().join("qwen4_tok_golden.json"))
}

/// Assert the shared Qwen control/special token layout across Qwen4 and Qwen3.8 tokenizers.
pub fn assert_qwen_special_tokens(tok: &crate::tokenizer::Tokenizer) {
	use crate::tokenizer::TokenKind;
	assert_eq!(tok.eos, 248_046);
	assert_eq!(tok.bos, 248_044);
	assert_eq!(
		tok.token_kind(248_044),
		TokenKind::SilentControl,
		"<|endoftext|> must be silent control"
	);
	assert_eq!(
		tok.token_kind(248_045),
		TokenKind::SilentControl,
		"<|im_start|> must be silent control"
	);
	assert_eq!(tok.token_kind(248_046), TokenKind::SilentControl, "<|im_end|> must be silent control");
	assert_eq!(tok.token_kind(248_058), TokenKind::Special, "<tool_call> must pass through to parser");
	assert_eq!(
		tok.token_kind(248_059),
		TokenKind::Special,
		"</tool_call> must pass through to parser"
	);
	assert_eq!(tok.token_kind(248_068), TokenKind::Special, "<think> must pass through to parser");
	assert_eq!(tok.token_kind(248_069), TokenKind::Special, "</think> must pass through to parser");
	assert_eq!(tok.special_id("<tool_call>"), Some(248_058));
	assert_eq!(tok.special_id("</tool_call>"), Some(248_059));
	assert_eq!(tok.special_id("<think>"), Some(248_068));
	assert_eq!(tok.special_id("</think>"), Some(248_069));
}

/// Create a minimal synthetic Qwen3.8 checkpoint directory (byte-level HF BPE + config + template).
pub fn write_synthetic_qwen38_dir(tag: &str) -> PathBuf {
	let dir = std::env::temp_dir().join(format!("leet-qwen38-test-{}-{tag}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();

	let mut vocab = serde_json::Map::new();
	for b in 0..=255u8 {
		let u = u32::from(b);
		let ch = if (0x21..=0x7E).contains(&u) || (0xA1..=0xAC).contains(&u) || (0xAE..=0xFF).contains(&u)
		{
			char::from_u32(u).unwrap()
		} else if b <= 0x20 {
			char::from_u32(0x100 + u).unwrap()
		} else if b == 0xAD {
			'\u{143}'
		} else {
			char::from_u32(0x121 + (u - 0x7F)).unwrap()
		};
		vocab.insert(ch.to_string(), serde_json::Value::from(u64::from(b)));
	}
	let tok_json = serde_json::json!({
		"normalizer": {"type": "NFC"},
		"added_tokens": [
			{"id": 300, "content": "<|endoftext|>", "special": true},
			{"id": 301, "content": "<|im_start|>", "special": true},
			{"id": 302, "content": "<|im_end|>", "special": true},
			{"id": 303, "content": "<tool_call>", "special": false},
			{"id": 304, "content": "</tool_call>", "special": false},
			{"id": 305, "content": "<tool_response>", "special": false},
			{"id": 306, "content": "</tool_response>", "special": false},
			{"id": 307, "content": "<think>", "special": false},
			{"id": 308, "content": "</think>", "special": false},
		],
		"model": {
			"type": "BPE",
			"vocab": serde_json::Value::Object(vocab),
			"merges": []
		}
	});
	std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok_json).unwrap()).unwrap();
	std::fs::write(
		dir.join("config.json"),
		serde_json::to_string(&serde_json::json!({"model_type": "qwen3_5"})).unwrap(),
	)
	.unwrap();
	std::fs::write(
		dir.join("tokenizer_config.json"),
		serde_json::to_string(&serde_json::json!({
			"eos_token": "<|im_end|>",
			"pad_token": "<|endoftext|>",
			"chat_template": "Reasoning effort is set to xhigh."
		}))
		.unwrap(),
	)
	.unwrap();
	dir
}
