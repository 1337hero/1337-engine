//! OpenAI Chat Completions API: /v1/chat/completions
//!
//! Supports tool calling: parses model's <tool_call> XML into structured tool_calls.

use std::io::Write;
use std::net::TcpStream;

use serde_json::{Map, Value, json};

use crate::chat::ChatTemplate;
use crate::sampler::SampleParams;
use crate::sched::{Error, Event};
use crate::tokenizer::Tokenizer;

use super::internal::{
	GenRequest, Prompt, Thinking, drain_parsed_events, gen_id, logprob_json, merge_kwargs_with_effort,
	openai_error_body, openai_usage, parse_max_tokens, parse_sampling, parse_stop, parse_top_logprobs,
	reject_multiple_n, reject_unsupported, timings, tools_allowed, unsupported_image,
	write_sse_headers,
};
use super::parser::{ResponseDelta, ResponseParser};
use super::toolcall::{ToolSchemas, tool_calls_to_openai};

/// Parse a chat completions request into a GenRequest.
pub fn parse_request(
	req: &Value, template: &ChatTemplate, tok: &Tokenizer, default_kwargs: &Map<String, Value>,
	defaults: &SampleParams,
) -> Result<GenRequest, Error> {
	reject_multiple_n(req)?;
	reject_unsupported(req)?;

	let messages = req
		.get("messages")
		.ok_or_else(|| Error::Invalid { param: Some("messages"), message: "missing messages".into() })?;
	if let Some(arr) = messages.as_array()
		&& arr.iter().any(|msg| {
			msg.get("content").and_then(Value::as_array).is_some_and(|parts| {
				parts.iter().any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
			})
		})
	{
		return Err(unsupported_image("messages"));
	}

	let tools = if tools_allowed(req)? { req.get("tools") } else { None };

	let kwargs = merge_kwargs_with_effort(
		default_kwargs,
		req.get("chat_template_kwargs"),
		req.get("reasoning_effort"),
	);

	let prompt = Prompt::Ids(template.encode(tok, messages, tools, &kwargs)?);
	let thinking = template.thinking_enabled(&kwargs);

	let sampling = parse_sampling(req, defaults)?;
	let stop = parse_stop(req, "stop")?;
	let max_tokens = parse_max_tokens(req, &["max_completion_tokens", "max_tokens"], false, false)?;
	let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
	let include_usage =
		req.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);

	let logprobs = match (req.get("logprobs"), parse_top_logprobs(req, "top_logprobs")?) {
		(Some(Value::Bool(true)), top) => Some(top.unwrap_or(0)),
		(None | Some(Value::Null | Value::Bool(false)), None) => None,
		(None | Some(Value::Null | Value::Bool(false)), Some(_)) => {
			return Err(Error::Invalid {
				param: Some("top_logprobs"),
				message: "top_logprobs requires logprobs to be true".into(),
			});
		}
		(Some(_), _) => {
			return Err(Error::Invalid {
				param: Some("logprobs"),
				message: "logprobs must be a boolean".into(),
			});
		}
	};

	Ok(GenRequest {
		prompt,
		max_tokens,
		sampling,
		stop,
		thinking: if thinking { Thinking::Enabled } else { Thinking::Disabled },
		stream,
		stream_include_usage: include_usage,
		echo: false,
		return_tokens: false,
		tools: ToolSchemas::new(tools),
		logprobs,
	})
}

/// Handle non-streaming chat completion. `logprobs` holds the tokenizer when the request asked
/// for log-probabilities; they cover every generated token, reasoning and tool calls included.
pub fn handle_sync(
	events: impl IntoIterator<Item = Event>, model: &str, parser: ResponseParser,
	logprobs: Option<&Tokenizer>,
) -> Result<Value, Error> {
	let (id, created) = gen_id("chatcmpl-");
	let (ResponseDelta { reasoning, content, calls }, scored, d) =
		drain_parsed_events(events, parser, logprobs)?;

	let mut msg = json!({"role": "assistant"});

	if !calls.is_empty() {
		msg["tool_calls"] = tool_calls_to_openai(&calls);
		if !content.is_empty() {
			msg["content"] = Value::String(content);
		} else {
			msg["content"] = Value::Null;
		}
	} else {
		msg["content"] = Value::String(content);
	}

	if !reasoning.is_empty() {
		msg["reasoning_content"] = Value::String(reasoning);
	}

	let finish_reason = if !calls.is_empty() { "tool_calls" } else { d.finish_reason };

	Ok(json!({
					"id": id,
					"object": "chat.completion",
					"created": created,
					"model": model,
					"choices": [{
									"index": 0,
									"message": msg,
									"logprobs": if logprobs.is_some() {
													json!({"content": scored, "refusal": null})
									} else {
													Value::Null
									},
									"finish_reason": finish_reason
					}],
					"usage": openai_usage(&d),
					"timings": timings(&d),
	}))
}

/// Handle streaming chat completion. With `logprobs` (see `handle_sync`), each chunk carries the
/// tokens scored since the previous chunk; the finishing chunk carries any that remain.
pub fn handle_stream(
	mut conn: TcpStream, events: impl IntoIterator<Item = Event>, model: &str,
	mut parser: ResponseParser, include_usage: bool, logprobs: Option<&Tokenizer>,
) -> std::io::Result<()> {
	let (id, created) = gen_id("chatcmpl-");

	write_sse_headers(&mut conn)?;

	let chunk = |delta: Value, finish: Value, scored: &mut Vec<Value>| -> Value {
		let mut choice = json!({"index": 0, "delta": delta, "finish_reason": finish});
		if logprobs.is_some() {
			choice["logprobs"] = if scored.is_empty() {
				Value::Null
			} else {
				json!({"content": std::mem::take(scored), "refusal": null})
			};
		}
		json!({
						"id": id,
						"object": "chat.completion.chunk",
						"created": created,
						"model": model,
						"choices": [choice]
		})
	};

	let send = |conn: &mut TcpStream, v: &Value| -> std::io::Result<()> {
		write!(conn, "data: {v}\n\n")?;
		conn.flush()
	};

	// Tokens scored but not yet attached to a chunk.
	let mut scored: Vec<Value> = Vec::new();

	send(&mut conn, &chunk(json!({"role": "assistant", "content": ""}), Value::Null, &mut scored))?;

	let mut all_calls = Vec::new();

	for ev in events {
		match ev {
			Event::Text(_) | Event::Special { .. } => {
				if let Some(delta) = parser.push_event(&ev) {
					if !delta.reasoning.is_empty() {
						send(
							&mut conn,
							&chunk(json!({"reasoning_content": delta.reasoning}), Value::Null, &mut scored),
						)?;
					}
					if !delta.content.is_empty() {
						send(&mut conn, &chunk(json!({"content": delta.content}), Value::Null, &mut scored))?;
					}
					all_calls.extend(delta.calls);
				}
			}
			Event::Logprobs(l) => {
				if let Some(tok) = logprobs {
					scored.extend(l.iter().map(|lp| logprob_json(lp, tok)));
				}
			}
			Event::Error(e) => {
				let tail = parser.finish();
				if !tail.reasoning.is_empty() {
					send(
						&mut conn,
						&chunk(json!({"reasoning_content": tail.reasoning}), Value::Null, &mut scored),
					)?;
				}
				if !tail.content.is_empty() {
					send(&mut conn, &chunk(json!({"content": tail.content}), Value::Null, &mut scored))?;
				}
				send(&mut conn, &openai_error_body(&e))?;
				break;
			}
			Event::Done(d) => {
				let tail = parser.finish();
				if !tail.reasoning.is_empty() {
					send(
						&mut conn,
						&chunk(json!({"reasoning_content": tail.reasoning}), Value::Null, &mut scored),
					)?;
				}
				if !tail.content.is_empty() {
					send(&mut conn, &chunk(json!({"content": tail.content}), Value::Null, &mut scored))?;
				}
				all_calls.extend(tail.calls);

				if !all_calls.is_empty() {
					let mut tc = tool_calls_to_openai(&all_calls);
					if let Some(calls) = tc.as_array_mut() {
						for (index, call) in calls.iter_mut().enumerate() {
							call["index"] = json!(index);
						}
					}
					send(&mut conn, &chunk(json!({"tool_calls": tc}), Value::Null, &mut scored))?;
				}

				let finish_reason = if !all_calls.is_empty() { "tool_calls" } else { d.finish_reason };

				let mut fin = chunk(json!({}), json!(finish_reason), &mut scored);
				fin["timings"] = timings(&d);
				send(&mut conn, &fin)?;

				if include_usage {
					send(
						&mut conn,
						&json!({
										"id": id,
										"object": "chat.completion.chunk",
										"created": created,
										"model": model,
										"choices": [],
										"usage": openai_usage(&d)
						}),
					)?;
				}
			}
		}
	}

	write!(conn, "data: [DONE]\n\n")?;
	conn.flush()
}
