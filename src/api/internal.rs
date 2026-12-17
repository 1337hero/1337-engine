//! Internal request type that all API adapters translate to.

use crate::sampler::{SampleParams, TokenLogprob};
use crate::sched::Error;
use crate::tokenizer::Tokenizer;
use serde_json::{Map, Value};

pub fn parse_token_id(value: &Value, tok: &Tokenizer) -> Result<u32, String> {
    let value = value
        .as_u64()
        .ok_or("token IDs must be nonnegative integers")?;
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

/// A generation request, normalized from any API format.
#[derive(Debug)]
pub struct GenRequest {
    /// Rendered prompt text (after chat template or raw for completions).
    pub prompt_text: String,
    /// OR: raw token IDs (for /v1/completions or /completion with token array).
    pub prompt_ids: Option<Vec<u32>>,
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
    /// Tools provided in the request (for detecting tool_calls finish reason).
    pub has_tools: bool,
    /// Report each generated token's log-probability with this many alternatives.
    pub logprobs: Option<usize>,
}

impl Default for GenRequest {
    fn default() -> Self {
        Self {
            prompt_text: String::new(),
            prompt_ids: None,
            max_tokens: usize::MAX,
            sampling: SampleParams {
                temperature: 1.0,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.0,
                seed: 0,
            },
            stop: Vec::new(),
            thinking: Thinking::Enabled,
            stream: false,
            stream_include_usage: false,
            echo: false,
            return_tokens: false,
            has_tools: false,
            logprobs: None,
        }
    }
}

pub fn extract_sampling(req: &Value, defaults: &SampleParams) -> SampleParams {
    let f = |k: &str| req.get(k).and_then(Value::as_f64);
    let u = |k: &str| req.get(k).and_then(Value::as_u64);
    SampleParams {
        temperature: f("temperature").map_or(defaults.temperature, |v| v as f32),
        top_k: u("top_k").map_or(defaults.top_k, |v| v as usize),
        top_p: f("top_p").map_or(defaults.top_p, |v| v as f32),
        min_p: f("min_p").map_or(defaults.min_p, |v| v as f32),
        seed: u("seed").unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64)
        }),
    }
}

/// Extract stop sequences from request (handles string or array).
pub fn extract_stop(req: &Value) -> Vec<String> {
    match req.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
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
        Error::PromptTooLong { .. } => ("invalid_request_error", None),
        Error::AtCapacity | Error::Stopped => ("server_error", None),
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
    v["top_logprobs"] = lp
        .top
        .iter()
        .map(|&(id, logprob)| token_json(tok, id, logprob))
        .collect();
    v
}
