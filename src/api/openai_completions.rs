//! OpenAI legacy Completions API: /v1/completions
//!
//! Accepts prompt as string or token array, returns text_completion objects.

use std::io::Write;
use std::net::TcpStream;

use serde_json::{Value, json};

use crate::sampler::SampleParams;
use crate::sched::{Error, Event};
use crate::tokenizer::Tokenizer;

use super::internal::{
	GenRequest, Thinking, finite_logprob, gen_id, openai_error_body, openai_usage, parse_max_tokens,
	parse_prompt, parse_sampling, parse_stop, parse_top_logprobs, reject_multiple_n,
	reject_unsupported, write_sse_headers,
};
use super::toolcall::ToolSchemas;
use crate::sampler::TokenLogprob;

/// Parse a completions request into a GenRequest.
pub fn parse_request(
	req: &Value, tok: &Tokenizer, defaults: &SampleParams,
) -> Result<GenRequest, Error> {
	reject_multiple_n(req)?;
	reject_unsupported(req)?;

	let prompt = parse_prompt(req, tok)?;
	let sampling = parse_sampling(req, defaults)?;
	let stop = parse_stop(req, "stop")?;
	let max_tokens = parse_max_tokens(req, &["max_tokens"], false, false)?;
	let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
	let echo = req.get("echo").and_then(Value::as_bool).unwrap_or(false);
	let logprobs = parse_top_logprobs(req, "logprobs")?;

	Ok(GenRequest {
		prompt,
		max_tokens,
		sampling,
		stop,
		thinking: Thinking::Disabled, // No thinking for raw completions
		stream,
		stream_include_usage: false,
		echo,
		return_tokens: false,
		tools: ToolSchemas::default(),
		logprobs,
	})
}

/// Legacy `logprobs` object, built up token by token. `text_offset` counts characters from the
/// start of the returned text, echoed prompt included.
struct LegacyLogprobs<'a> {
	tok: &'a Tokenizer,
	offset: usize,
}

impl LegacyLogprobs<'_> {
	fn take(&mut self, scored: &[TokenLogprob]) -> Value {
		let piece = |id: u32| String::from_utf8_lossy(self.tok.decode_id(id)).into_owned();
		let (mut tokens, mut token_logprobs, mut top_logprobs, mut text_offset) =
			(Vec::new(), Vec::new(), Vec::new(), Vec::new());
		for lp in scored {
			let token = piece(lp.token);
			text_offset.push(self.offset);
			self.offset += token.chars().count();
			tokens.push(token);
			token_logprobs.push(finite_logprob(lp.logprob));
			top_logprobs.push(Value::Object(
				lp.top.iter().map(|&(id, l)| (piece(id), json!(finite_logprob(l)))).collect(),
			));
		}
		json!({
						"tokens": tokens,
						"token_logprobs": token_logprobs,
						"top_logprobs": top_logprobs,
						"text_offset": text_offset,
		})
	}
}

/// Handle non-streaming completion. `logprobs` holds the tokenizer when the request asked for
/// log-probabilities.
pub fn handle_sync(
	events: impl IntoIterator<Item = Event>,
	model: &str,
	echo_prefix: &str, // The prompt text to echo if echo=true
	logprobs: Option<&Tokenizer>,
) -> Result<Value, Error> {
	let (id, created) = gen_id("cmpl-");
	let mut text = String::new();

	if !echo_prefix.is_empty() {
		text.push_str(echo_prefix);
	}

	let mut scored = Vec::new();
	let mut done_info = None;

	for ev in events {
		match ev {
			Event::Text(t) | Event::Special { text: t, .. } => text.push_str(&t),
			Event::Logprobs(l) => scored.extend(l),
			Event::Done(d) => done_info = Some(d),
			Event::Error(e) => return Err(e),
		}
	}

	let Some(d) = done_info else {
		return Err(Error::Stopped);
	};

	Ok(json!({
					"id": id,
					"object": "text_completion",
					"created": created,
					"model": model,
					"choices": [{
									"index": 0,
									"text": text,
									"finish_reason": d.finish_reason,
									"logprobs": logprobs.map_or(Value::Null, |tok| {
													let offset = echo_prefix.chars().count();
													LegacyLogprobs { tok, offset }.take(&scored)
									})
					}],
					"usage": openai_usage(&d)
	}))
}

/// Handle streaming completion. With `logprobs` (see `handle_sync`), each chunk carries the
/// tokens scored since the previous chunk.
pub fn handle_stream(
	mut conn: TcpStream, events: impl IntoIterator<Item = Event>, model: &str, echo_prefix: &str,
	logprobs: Option<&Tokenizer>,
) -> std::io::Result<()> {
	let (id, created) = gen_id("cmpl-");

	write_sse_headers(&mut conn)?;

	let mut legacy = logprobs.map(|tok| LegacyLogprobs { tok, offset: echo_prefix.chars().count() });
	let mut scored: Vec<TokenLogprob> = Vec::new();
	let mut chunk = |text: &str, finish: Value, scored: &mut Vec<TokenLogprob>| -> Value {
		let logprobs = match &mut legacy {
			Some(legacy) if !scored.is_empty() => legacy.take(&std::mem::take(scored)),
			_ => Value::Null,
		};
		json!({
						"id": id,
						"object": "text_completion",
						"created": created,
						"model": model,
						"choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": logprobs}]
		})
	};

	let send = |conn: &mut TcpStream, v: &Value| -> std::io::Result<()> {
		write!(conn, "data: {v}\n\n")?;
		conn.flush()
	};

	if !echo_prefix.is_empty() {
		send(&mut conn, &chunk(echo_prefix, Value::Null, &mut Vec::new()))?;
	}

	for ev in events {
		match ev {
			Event::Text(t) | Event::Special { text: t, .. } => {
				send(&mut conn, &chunk(&t, Value::Null, &mut scored))?;
			}
			Event::Logprobs(l) => scored.extend(l),
			Event::Error(e) => {
				send(&mut conn, &openai_error_body(&e))?;
				break;
			}
			Event::Done(d) => {
				send(&mut conn, &chunk("", json!(d.finish_reason), &mut scored))?;
			}
		}
	}

	write!(conn, "data: [DONE]\n\n")?;
	conn.flush()
}
