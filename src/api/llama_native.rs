//! llama-server native API: /completion, /tokenize, /detokenize, /apply-template, /props, /slots
//!
//! These match the llama.cpp server's non-OpenAI endpoints.

use std::io::Write;
use std::net::TcpStream;

use serde_json::{Map, Value, json};

use crate::chat::ChatTemplate;
use crate::sampler::SampleParams;
use crate::sched::{Error, Event, SlotStates};
use crate::tokenizer::Tokenizer;

use super::internal::{
	GenRequest, Thinking, logprob_json, openai_error_body, parse_max_tokens, parse_prompt,
	parse_sampling, parse_stop, parse_top_logprobs, reject_unsupported, timings, write_sse_headers,
};
use super::toolcall::ToolSchemas;

pub fn parse_completion_request(
	req: &Value, tok: &Tokenizer, defaults: &SampleParams,
) -> Result<GenRequest, Error> {
	reject_unsupported(req)?;

	let prompt = parse_prompt(req, tok)?;
	let sampling = parse_sampling(req, defaults)?;
	let stop = parse_stop(req, "stop")?;
	let max_tokens = parse_max_tokens(req, &["n_predict"], false, true)?;

	let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
	let return_tokens = req.get("return_tokens").and_then(Value::as_bool).unwrap_or(false);
	// cache_prompt is accepted but we always cache
	// n_probs 0 is llama-server's "off".
	let logprobs = parse_top_logprobs(req, "n_probs")?.filter(|&n| n > 0);

	Ok(GenRequest {
		prompt,
		max_tokens,
		sampling,
		stop,
		thinking: Thinking::Disabled, // Raw completion, no thinking extraction
		stream,
		stream_include_usage: false,
		echo: false,
		return_tokens,
		tools: ToolSchemas::default(),
		logprobs,
	})
}

/// `n_probs` is whether the request asked for `completion_probabilities`.
pub fn handle_completion_sync(
	events: impl IntoIterator<Item = Event>, model: &str, return_tokens: bool, n_probs: bool,
	tok: &Tokenizer,
) -> Result<Value, Error> {
	let mut content = String::new();
	let mut tokens: Vec<u32> = Vec::new();
	let mut scored: Vec<Value> = Vec::new();
	let mut done_info = None;

	for ev in events {
		match ev {
			Event::Text(t) | Event::Special { text: t, .. } => {
				content.push_str(&t);
			}
			Event::Logprobs(l) => scored.extend(l.iter().map(|lp| logprob_json(lp, tok))),
			Event::Done(d) => done_info = Some(d),
			Event::Error(e) => return Err(e),
		}
	}

	let Some(d) = done_info else {
		return Err(Error::Stopped);
	};

	// TODO: exact return_tokens needs per-token ids from the driver; re-encoding
	// the generated text is not perfectly accurate.
	if return_tokens {
		tokens = tok.encode(&content, false);
	}

	let stop_type = match d.finish_reason {
		"stop" => "eos",
		"length" => "limit",
		_ => "none",
	};

	let mut resp = json!({
					"content": content,
					"tokens": if return_tokens { Value::Array(tokens.iter().map(|&t| json!(t)).collect()) } else { Value::Array(vec![]) },
					"model": model,
					"stop": true,
					"stop_type": stop_type,
					"tokens_predicted": d.completion_tokens,
					"tokens_evaluated": d.prompt_tokens,
					"tokens_cached": d.cached_tokens,
					"timings": timings(&d),
	});
	if n_probs {
		resp["completion_probabilities"] = Value::Array(scored);
	}
	Ok(resp)
}

pub fn handle_completion_stream(
	mut conn: TcpStream, events: impl IntoIterator<Item = Event>, model: &str, return_tokens: bool,
	n_probs: bool, tok: &Tokenizer,
) -> std::io::Result<()> {
	write_sse_headers(&mut conn)?;

	let send = |conn: &mut TcpStream, v: &Value| -> std::io::Result<()> {
		write!(conn, "data: {v}\n\n")?;
		conn.flush()
	};

	// Tokens scored but not yet attached to a chunk.
	let mut scored: Vec<Value> = Vec::new();

	for ev in events {
		match ev {
			Event::Logprobs(l) => scored.extend(l.iter().map(|lp| logprob_json(lp, tok))),
			Event::Text(t) | Event::Special { text: t, .. } => {
				let mut chunk = json!({
								"content": t,
								"stop": false
				});
				if n_probs {
					chunk["completion_probabilities"] = Value::Array(std::mem::take(&mut scored));
				}
				// TODO: return_tokens needs per-token from driver
				if return_tokens {
					chunk["tokens"] = Value::Array(vec![]);
				}
				send(&mut conn, &chunk)?;
			}
			Event::Error(e) => {
				send(&mut conn, &openai_error_body(&e))?;
				return Ok(());
			}
			Event::Done(d) => {
				let stop_type = match d.finish_reason {
					"stop" => "eos",
					"length" => "limit",
					_ => "none",
				};
				let mut last = json!({
								"content": "",
								"stop": true,
								"stop_type": stop_type,
								"model": model,
								"tokens_predicted": d.completion_tokens,
								"tokens_evaluated": d.prompt_tokens,
								"tokens_cached": d.cached_tokens,
								"timings": timings(&d),
				});
				if n_probs {
					last["completion_probabilities"] = Value::Array(std::mem::take(&mut scored));
				}
				send(&mut conn, &last)?;
			}
		}
	}

	Ok(())
}

pub fn tokenize(req: &Value, tok: &Tokenizer) -> Value {
	let content = req.get("content").and_then(Value::as_str).unwrap_or("");
	let add_special = req.get("add_special").and_then(Value::as_bool).unwrap_or(false);
	let with_pieces = req.get("with_pieces").and_then(Value::as_bool).unwrap_or(false);
	// parse_special is accepted but we always parse specials

	let tokens = tok.encode(content, add_special);

	if with_pieces {
		let pieces: Vec<Value> = tokens
			.iter()
			.map(|&id| {
				let bytes = tok.decode_id(id);
				let piece = match std::str::from_utf8(bytes) {
					Ok(s) => Value::String(s.to_string()),
					Err(_) => Value::Array(bytes.iter().map(|&b| json!(b)).collect()),
				};
				json!({"id": id, "piece": piece})
			})
			.collect();
		json!({"tokens": pieces})
	} else {
		json!({"tokens": tokens})
	}
}

pub fn detokenize(req: &Value, tok: &Tokenizer) -> Value {
	let tokens: Vec<u32> = req
		.get("tokens")
		.and_then(Value::as_array)
		.map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect())
		.unwrap_or_default();

	let content = tok.decode(&tokens);
	json!({"content": content})
}

pub fn apply_template(
	req: &Value, template: &ChatTemplate, default_kwargs: &Map<String, Value>,
) -> Result<Value, String> {
	let messages = req.get("messages").ok_or("missing messages")?;
	let tools = req.get("tools");
	let kwargs = super::internal::merge_kwargs(default_kwargs, req.get("chat_template_kwargs"));

	let prompt = template.render(messages, tools, &kwargs)?;
	Ok(json!({"prompt": prompt}))
}

pub fn props(model: &str, defaults: &SampleParams, n_slots: usize, ctx_size: usize) -> Value {
	json!({
					"default_generation_settings": {
									"n_ctx": ctx_size,
									"temperature": defaults.temperature,
									"top_k": defaults.top_k,
									"top_p": defaults.top_p,
									"min_p": defaults.min_p,
					},
					"total_slots": n_slots,
					"model_path": model,
					"chat_template": "(embedded in model)",
	})
}

/// `/slots`: live per-slot processing state published by the scheduler driver.
pub fn slots(states: &SlotStates) -> Value {
	let n_ctx = states.ctx();
	let slots: Vec<Value> = (0..states.len())
		.map(|i| {
			json!({
				"id": i,
				"is_processing": states.is_processing(i),
				"n_ctx": n_ctx,
			})
		})
		.collect();
	Value::Array(slots)
}

pub fn health() -> Value {
	json!({"status": "ok"})
}
