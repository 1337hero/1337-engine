//! Internal request type that all API adapters translate to.

use crate::sampler::{SampleParams, TokenLogprob};
use crate::sched::Error;
use crate::tokenizer::Tokenizer;
use serde_json::{Map, Value};

use super::toolcall::ToolSchemas;

pub fn parse_token_id(value: &Value, tok: &Tokenizer) -> Result<u32, String> {
	let value = value.as_u64().ok_or("token IDs must be nonnegative integers")?;
	tok.validate_id(value)
}

/// Thinking/reasoning mode configuration.
#[derive(Clone, Copy, Debug)]
pub enum Thinking {
	/// Thinking enabled, extract <think> blocks.
	Enabled,
	/// Thinking disabled.
	Disabled,
}

impl Thinking {
	pub fn is_enabled(&self) -> bool {
		matches!(self, Thinking::Enabled)
	}
}

/// What a request asks the model to continue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prompt {
	/// Raw text whose control tokens are the caller's own.
	Text(String),
	/// Token IDs. Chat adapters always produce these: only the template knows which control
	/// tokens it wrote and which are just text inside a message.
	Ids(Vec<u32>),
}

impl Prompt {
	pub fn to_ids(&self, tok: &Tokenizer) -> Vec<u32> {
		match self {
			Prompt::Text(text) => tok.encode(text, true),
			Prompt::Ids(ids) => ids.clone(),
		}
	}

	pub fn to_text(&self, tok: &Tokenizer) -> String {
		match self {
			Prompt::Text(text) => text.clone(),
			Prompt::Ids(ids) => tok.decode(ids),
		}
	}
}

/// A generation request, normalized from any API format.
#[derive(Debug)]
pub struct GenRequest {
	pub prompt: Prompt,
	pub max_tokens: usize,
	pub sampling: SampleParams,
	pub stop: Vec<String>,
	pub thinking: Thinking,
	pub stream: bool,
	/// Include usage in streaming response (OpenAI stream_options).
	pub stream_include_usage: bool,
	pub echo: bool,
	/// Return raw token IDs (llama-native return_tokens).
	pub return_tokens: bool,
	/// Tools offered to the model, for typing the arguments it passes them.
	pub tools: ToolSchemas,
	/// Report each generated token's log-probability with this many alternatives.
	pub logprobs: Option<usize>,
}

impl Default for GenRequest {
	fn default() -> Self {
		Self {
			prompt: Prompt::Text(String::new()),
			max_tokens: usize::MAX,
			sampling: SampleParams { temperature: 1.0, top_k: 40, top_p: 0.95, min_p: 0.0, seed: 0 },
			stop: Vec::new(),
			thinking: Thinking::Enabled,
			stream: false,
			stream_include_usage: false,
			echo: false,
			return_tokens: false,
			tools: ToolSchemas::default(),
			logprobs: None,
		}
	}
}

fn invalid(param: &'static str, message: String) -> Error {
	Error::Invalid { param: Some(param), message }
}

fn number_within(req: &Value, param: &'static str, max: f32, default: f32) -> Result<f32, Error> {
	match req.get(param) {
		None | Some(Value::Null) => Ok(default),
		Some(v) => v
			.as_f64()
			.filter(|n| (0.0..=f64::from(max)).contains(n))
			.map(|n| n as f32)
			.ok_or_else(|| invalid(param, format!("{param} must be a number from 0 to {max}, got {v}"))),
	}
}

/// Sampling parameters of a request, falling back to the server's defaults.
///
/// # Errors
///
/// `Invalid` when a parameter has the wrong type or is out of range.
pub fn parse_sampling(req: &Value, defaults: &SampleParams) -> Result<SampleParams, Error> {
	let top_k = match req.get("top_k") {
		None | Some(Value::Null) => defaults.top_k,
		// Clients of other servers spell "no limit" as -1.
		Some(v) if v.as_i64() == Some(-1) => 0,
		Some(v) => v
			.as_u64()
			.and_then(|n| usize::try_from(n).ok())
			.ok_or_else(|| invalid("top_k", format!("top_k must be a whole number from -1 up, got {v}")))?,
	};
	Ok(SampleParams {
		temperature: number_within(req, "temperature", 100.0, defaults.temperature)?,
		top_k,
		top_p: number_within(req, "top_p", 1.0, defaults.top_p)?,
		min_p: number_within(req, "min_p", 1.0, defaults.min_p)?,
		seed: req.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.map_or(0, |d| d.as_nanos() as u64)
		}),
	})
}

/// Stop sequences under `param`: a string or an array of strings.
///
/// # Errors
///
/// `Invalid` for any other shape, and for an empty string, which would match before any output.
pub fn parse_stop(req: &Value, param: &'static str) -> Result<Vec<String>, Error> {
	let entries = match req.get(param) {
		None | Some(Value::Null) => return Ok(Vec::new()),
		Some(Value::Array(entries)) => entries.as_slice(),
		Some(single) => std::slice::from_ref(single),
	};
	entries
		.iter()
		.map(|v| {
			v.as_str()
				.filter(|s| !s.is_empty())
				.map(str::to_string)
				.ok_or_else(|| invalid(param, format!("{param} must hold non-empty strings, got {v}")))
		})
		.collect()
}

fn unsupported(param: &'static str, message: String) -> Error {
	Error::Unsupported { param, message }
}

/// Refuse options that ask for output this engine cannot produce. Their neutral values pass,
/// since many clients always send them.
///
/// # Errors
///
/// `Unsupported` naming the first such option.
pub fn reject_unsupported(req: &Value) -> Result<(), Error> {
	const PENALTIES: [(&str, f64); 4] = [
		("presence_penalty", 0.0),
		("frequency_penalty", 0.0),
		("repetition_penalty", 1.0),
		("repeat_penalty", 1.0),
	];
	for (param, neutral) in PENALTIES {
		if let Some(v) = req.get(param).filter(|v| !v.is_null())
			&& v.as_f64() != Some(neutral)
		{
			return Err(unsupported(param, format!("{param} is not supported, got {v}")));
		}
	}
	for param in ["logit_bias", "grammar", "json_schema"] {
		let unset = match req.get(param) {
			None | Some(Value::Null) => true,
			Some(Value::String(s)) => s.is_empty(),
			Some(Value::Array(a)) => a.is_empty(),
			Some(Value::Object(o)) => o.is_empty(),
			Some(_) => false,
		};
		if !unset {
			return Err(unsupported(param, format!("{param} is not supported")));
		}
	}
	// Chat Completions and the Responses API nest the same object differently.
	for (param, pointer) in [("response_format", "/response_format"), ("text", "/text/format")] {
		if let Some(format) = req.pointer(pointer).filter(|v| !v.is_null())
			&& format.get("type").and_then(Value::as_str) != Some("text")
		{
			return Err(unsupported(param, format!("only text output is supported, got {format}")));
		}
	}
	Ok(())
}

/// Whether `tool_choice` lets the model see the request's tools.
///
/// # Errors
///
/// `Unsupported` for a choice that forces a call: nothing here can make the model comply.
pub fn tools_allowed(req: &Value) -> Result<bool, Error> {
	let Some(choice) = req.get("tool_choice").filter(|v| !v.is_null()) else {
		return Ok(true);
	};
	// OpenAI sends a bare string, Anthropic an object with a type.
	match choice.as_str().or_else(|| choice.get("type").and_then(Value::as_str)) {
		Some("auto") => Ok(true),
		Some("none") => Ok(false),
		_ => Err(unsupported(
			"tool_choice",
			format!("only the auto and none tool choices are supported, got {choice}"),
		)),
	}
}

pub fn merge_kwargs(base: &Map<String, Value>, extra: Option<&Value>) -> Map<String, Value> {
	let mut m = base.clone();
	if let Some(Value::Object(e)) = extra {
		m.extend(e.clone());
	}
	m
}

pub fn openai_error_body(err: &Error) -> Value {
	let (kind, param) = match err {
		Error::Invalid { param, .. } => ("invalid_request_error", *param),
		Error::Unsupported { param, .. } => ("invalid_request_error", Some(*param)),
		Error::PromptTooLong { .. } | Error::BodyTooLarge { .. } => ("invalid_request_error", None),
		Error::QueueFull => ("rate_limit_error", None),
		Error::Device(_) | Error::AtCapacity | Error::Stopped => ("server_error", None),
	};
	let mut body = serde_json::json!({
					"error": {
									"message": err.to_string(),
									"type": kind
					}
	});
	if let Some(param) = param {
		body["error"]["param"] = Value::String(param.to_string());
	}
	body
}

pub fn anthropic_error_body(err: &Error) -> Value {
	let kind = match err {
		Error::Invalid { .. } | Error::Unsupported { .. } | Error::PromptTooLong { .. } => {
			"invalid_request_error"
		}
		Error::BodyTooLarge { .. } => "request_too_large",
		Error::QueueFull => "rate_limit_error",
		Error::Device(_) => "api_error",
		Error::AtCapacity | Error::Stopped => "overloaded_error",
	};
	serde_json::json!({
					"type": "error",
					"error": {
									"type": kind,
									"message": err.to_string()
					}
	})
}

/// Most alternatives a request may ask for per token (OpenAI's limit).
pub const MAX_TOP_LOGPROBS: u64 = 20;

/// Read an optional count of per-token alternatives, rejecting anything but 0 to 20.
pub fn parse_top_logprobs(req: &Value, key: &str) -> Result<Option<usize>, String> {
	match req.get(key) {
		None | Some(Value::Null) => Ok(None),
		Some(v) => v
			.as_u64()
			.filter(|&n| n <= MAX_TOP_LOGPROBS)
			.map(|n| Some(n as usize))
			.ok_or_else(|| format!("{key} must be an integer from 0 to {MAX_TOP_LOGPROBS}")),
	}
}

/// OpenAI reports -9999.0 for a probability too small to represent; JSON has no infinity.
pub fn finite_logprob(logprob: f32) -> f32 {
	logprob.max(-9999.0)
}

fn token_json(tok: &Tokenizer, id: u32, logprob: f32) -> Value {
	let bytes = tok.decode_id(id);
	serde_json::json!({
					"id": id,
					"token": String::from_utf8_lossy(bytes),
					"bytes": bytes,
					"logprob": finite_logprob(logprob),
	})
}

/// One generated token as OpenAI chat (`logprobs.content[]`) and llama-server
/// (`completion_probabilities[]`) both spell it.
pub fn logprob_json(lp: &TokenLogprob, tok: &Tokenizer) -> Value {
	let mut v = token_json(tok, lp.token, lp.logprob);
	v["top_logprobs"] = lp.top.iter().map(|&(id, logprob)| token_json(tok, id, logprob)).collect();
	v
}
