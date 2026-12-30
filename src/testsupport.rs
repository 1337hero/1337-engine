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
