//! Anthropic Messages API: /v1/messages (and /v1/messages/count_tokens)
//!
//! Supports content blocks, tools, thinking, and streaming SSE events.

use std::io::Write;
use std::net::TcpStream;

use serde_json::{Map, Value, json};

use crate::chat::ChatTemplate;
use crate::sampler::SampleParams;
use crate::sched::{Done, Error, Event};
use crate::tokenizer::Tokenizer;

use super::internal::{
	GenRequest, Prompt, Thinking, anthropic_error_body, parse_sampling, parse_stop,
	reject_unsupported, tools_allowed,
};
use super::parser::{ResponseDelta, ResponseParser};
use super::toolcall::{ToolCall, ToolSchemas, tool_calls_to_anthropic};

/// Parse an Anthropic messages request into a GenRequest.
pub fn parse_request(
	req: &Value, template: &ChatTemplate, tok: &Tokenizer, default_kwargs: &Map<String, Value>,
	defaults: &SampleParams,
) -> Result<GenRequest, Error> {
	reject_unsupported(req)?;

	let messages = convert_messages_to_openai(req)?;
	let tools = if tools_allowed(req)? { convert_tools(req.get("tools")) } else { None };

	// The Messages API thinks only when asked: {"type": "enabled", ...} turns it on, and a
	// request without a `thinking` field gets none, whatever the server's own default is.
	let mut kwargs = default_kwargs.clone();
	kwargs.remove("reasoning_effort");
	let wants_thinking = req.pointer("/thinking/type").and_then(Value::as_str) == Some("enabled");
	kwargs.insert("enable_thinking".into(), Value::Bool(wants_thinking));

	let prompt = Prompt::Ids(template.encode(tok, &messages, tools.as_ref(), &kwargs)?);
	let thinking_enabled = template.thinking_enabled(&kwargs);

	let sampling = parse_sampling(req, defaults)?;
	let stop = parse_stop(req, "stop_sequences")?;

	let max_tokens = req.get("max_tokens").and_then(Value::as_u64).map_or(4096, |v| v as usize);
	let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);

	Ok(GenRequest {
		prompt,
		max_tokens,
		sampling,
		stop,
		thinking: if thinking_enabled { Thinking::Enabled } else { Thinking::Disabled },
		stream,
		stream_include_usage: false,
		echo: false,
		return_tokens: false,
		tools: ToolSchemas::new(tools.as_ref()),
		logprobs: None,
	})
}

/// Convert Anthropic messages format to OpenAI format.
fn convert_messages_to_openai(req: &Value) -> Result<Value, Error> {
	let mut messages = Vec::new();

	match req.get("system") {
		Some(Value::String(s)) => {
			messages.push(json!({"role": "system", "content": s}));
		}
		Some(Value::Array(blocks)) => {
			let text: String = blocks
				.iter()
				.filter_map(|b| {
					if b.get("type").and_then(Value::as_str) == Some("text") {
						b.get("text").and_then(Value::as_str).map(str::to_string)
					} else {
						None
					}
				})
				.collect::<Vec<_>>()
				.join("\n");
			if !text.is_empty() {
				messages.push(json!({"role": "system", "content": text}));
			}
		}
		_ => {}
	}

	let msgs = req
		.get("messages")
		.and_then(Value::as_array)
		.ok_or_else(|| Error::Invalid { param: Some("messages"), message: "missing messages".into() })?;
	for msg in msgs {
		let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");

		match msg.get("content") {
			Some(Value::String(s)) => {
				messages.push(json!({"role": role, "content": s}));
			}
			Some(Value::Array(blocks)) => {
				let ContentBlocks { text, tool_calls, tool_results } = parse_content_blocks(blocks)?;

				if role == "assistant" {
					if !tool_calls.is_empty() {
						let tc: Vec<Value> = tool_calls
							.iter()
							.map(|(id, name, input)| {
								json!({
												"id": id,
												"type": "function",
												"function": {
																"name": name,
																"arguments": input.to_string()
												}
								})
							})
							.collect();
						let mut m = json!({"role": "assistant", "tool_calls": tc});
						if !text.is_empty() {
							m["content"] = Value::String(text);
						}
						messages.push(m);
					} else {
						messages.push(json!({"role": "assistant", "content": text}));
					}
				} else if role == "user" {
					for (id, content) in &tool_results {
						messages.push(json!({
										"role": "tool",
										"tool_call_id": id,
										"content": content
						}));
					}
					if !text.is_empty() {
						messages.push(json!({"role": "user", "content": text}));
					}
				} else {
					if !text.is_empty() {
						messages.push(json!({"role": role, "content": text}));
					}
				}
			}
			_ => {}
		}
	}

	Ok(Value::Array(messages))
}

struct ContentBlocks {
	text: String,
	tool_calls: Vec<(String, String, Value)>,
	tool_results: Vec<(String, String)>,
}

fn parse_content_blocks(blocks: &[Value]) -> Result<ContentBlocks, Error> {
	let mut text_parts = Vec::new();
	let mut tool_calls = Vec::new();
	let mut tool_results = Vec::new();

	for block in blocks {
		match block.get("type").and_then(Value::as_str) {
			Some("text") => {
				if let Some(t) = block.get("text").and_then(Value::as_str) {
					text_parts.push(t.to_string());
				}
			}
			Some("thinking") => {
				// The template renders thinking, so request thinking blocks carry nothing.
			}
			Some("tool_use") => {
				let id = block.get("id").and_then(Value::as_str).unwrap_or("").to_string();
				let name = block.get("name").and_then(Value::as_str).unwrap_or("").to_string();
				let input = block.get("input").cloned().unwrap_or(json!({}));
				tool_calls.push((id, name, input));
			}
			Some("tool_result") => {
				let id = block.get("tool_use_id").and_then(Value::as_str).unwrap_or("").to_string();
				let content = match block.get("content") {
					Some(Value::String(s)) => s.clone(),
					Some(Value::Array(arr)) => arr
						.iter()
						.filter_map(|b| {
							if b.get("type").and_then(Value::as_str) == Some("text") {
								b.get("text").and_then(Value::as_str).map(str::to_string)
							} else {
								None
							}
						})
						.collect::<Vec<_>>()
						.join("\n"),
					_ => String::new(),
				};
				tool_results.push((id, content));
			}
			Some("image") => {
				return Err(Error::Unsupported {
					param: "messages",
					message: "image input is not supported; this model is text-only".into(),
				});
			}
			_ => {}
		}
	}

	Ok(ContentBlocks { text: text_parts.join("\n"), tool_calls, tool_results })
}

/// Anthropic tool definitions in the shape the chat template expects.
fn convert_tools(tools: Option<&Value>) -> Option<Value> {
	let arr = tools?.as_array()?;
	let converted: Vec<Value> = arr
		.iter()
		.filter_map(|t| {
			let name = t.get("name")?.as_str()?;
			let description = t.get("description").and_then(Value::as_str).unwrap_or("");
			let schema = t.get("input_schema").cloned().unwrap_or(json!({"type": "object"}));
			Some(json!({
							"type": "function",
							"function": {
											"name": name,
											"description": description,
											"parameters": schema
							}
			}))
		})
		.collect();
	if converted.is_empty() { None } else { Some(Value::Array(converted)) }
}

fn gen_id() -> String {
	let now =
		std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
	format!("msg_{:x}", now)
}

fn usage(d: &Done) -> Value {
	json!({
					"input_tokens": d.prompt_tokens,
					"output_tokens": d.completion_tokens,
					"cache_creation_input_tokens": 0,
					"cache_read_input_tokens": d.cached_tokens
	})
}

fn stop_reason(d: &Done, has_tool_calls: bool) -> &'static str {
	if has_tool_calls {
		return "tool_use";
	}
	match d.finish_reason {
		"stop" => "end_turn",
		"length" => "max_tokens",
		_ => "end_turn",
	}
}

/// Handle non-streaming message.
pub fn handle_sync(
	events: impl IntoIterator<Item = Event>, model: &str, mut parser: ResponseParser,
) -> Result<Value, Error> {
	let id = gen_id();

	let mut total = ResponseDelta::default();
	let mut done_info = None;

	for ev in events {
		match ev {
			Event::Text(_) | Event::Special { .. } => {
				if let Some(delta) = parser.push_event(&ev) {
					total.extend(delta);
				}
			}
			Event::Logprobs(_) => {}
			Event::Done(d) => done_info = Some(d),
			Event::Error(e) => return Err(e),
		}
	}

	total.extend(parser.finish());
	let ResponseDelta { reasoning, content, calls } = total;

	let Some(d) = done_info else {
		return Err(Error::Stopped);
	};

	let mut blocks = Vec::new();

	if !reasoning.is_empty() {
		blocks.push(json!({
						"type": "thinking",
						"thinking": reasoning,
						"signature": ""
		}));
	}

	if !content.is_empty() {
		blocks.push(json!({
						"type": "text",
						"text": content
		}));
	}

	for block in tool_calls_to_anthropic(&calls) {
		blocks.push(block);
	}

	Ok(json!({
					"id": id,
					"type": "message",
					"role": "assistant",
					"model": model,
					"content": blocks,
					"stop_reason": stop_reason(&d, !calls.is_empty()),
					"stop_sequence": Value::Null,
					"usage": usage(&d)
	}))
}

fn send_sse(conn: &mut TcpStream, event: &str, data: &Value) -> std::io::Result<()> {
	write!(conn, "event: {event}\ndata: {data}\n\n")?;
	conn.flush()
}

#[derive(Default)]
struct StreamBlocks {
	idx: usize,
	thinking_started: bool,
	text_started: bool,
	calls: Vec<ToolCall>,
}

impl StreamBlocks {
	fn emit(&mut self, conn: &mut TcpStream, delta: ResponseDelta) -> std::io::Result<()> {
		if !delta.reasoning.is_empty() {
			if !self.thinking_started {
				send_sse(
					conn,
					"content_block_start",
					&json!({
						"type": "content_block_start",
						"index": self.idx,
						"content_block": {"type": "thinking", "thinking": "", "signature": ""}
					}),
				)?;
				self.thinking_started = true;
			}
			send_sse(
				conn,
				"content_block_delta",
				&json!({
					"type": "content_block_delta",
					"index": self.idx,
					"delta": {"type": "thinking_delta", "thinking": delta.reasoning}
				}),
			)?;
		}

		if !delta.content.is_empty() {
			if !self.text_started {
				if self.thinking_started {
					send_sse(
						conn,
						"content_block_stop",
						&json!({"type": "content_block_stop", "index": self.idx}),
					)?;
					self.idx += 1;
				}
				send_sse(
					conn,
					"content_block_start",
					&json!({
						"type": "content_block_start",
						"index": self.idx,
						"content_block": {"type": "text", "text": ""}
					}),
				)?;
				self.text_started = true;
			}
			send_sse(
				conn,
				"content_block_delta",
				&json!({
					"type": "content_block_delta",
					"index": self.idx,
					"delta": {"type": "text_delta", "text": delta.content}
				}),
			)?;
		}

		self.calls.extend(delta.calls);
		Ok(())
	}

	fn finish(&mut self, conn: &mut TcpStream, d: &Done) -> std::io::Result<()> {
		if self.text_started || self.thinking_started {
			send_sse(conn, "content_block_stop", &json!({"type": "content_block_stop", "index": self.idx}))?;
			self.idx += 1;
		}

		for call in &self.calls {
			send_sse(
				conn,
				"content_block_start",
				&json!({
					"type": "content_block_start",
					"index": self.idx,
					"content_block": {
						"type": "tool_use",
						"id": call.id,
						"name": call.name,
						"input": {}
					}
				}),
			)?;
			send_sse(
				conn,
				"content_block_delta",
				&json!({
					"type": "content_block_delta",
					"index": self.idx,
					"delta": {
						"type": "input_json_delta",
						"partial_json": call.arguments.to_string()
					}
				}),
			)?;
			send_sse(conn, "content_block_stop", &json!({"type": "content_block_stop", "index": self.idx}))?;
			self.idx += 1;
		}

		send_sse(
			conn,
			"message_delta",
			&json!({
				"type": "message_delta",
				"delta": {
					"stop_reason": stop_reason(d, !self.calls.is_empty()),
					"stop_sequence": Value::Null
				},
				"usage": {"output_tokens": d.completion_tokens}
			}),
		)?;
		send_sse(conn, "message_stop", &json!({"type": "message_stop"}))
	}
}

/// Handle streaming message with SSE events.
pub fn handle_stream(
	mut conn: TcpStream, events: impl IntoIterator<Item = Event>, model: &str,
	mut parser: ResponseParser,
) -> std::io::Result<()> {
	let id = gen_id();

	write!(
		conn,
		"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
	)?;

	send_sse(
		&mut conn,
		"message_start",
		&json!({
			"type": "message_start",
			"message": {
				"id": id,
				"type": "message",
				"role": "assistant",
				"model": model,
				"content": [],
				"stop_reason": Value::Null,
				"stop_sequence": Value::Null,
				"usage": {"input_tokens": 0, "output_tokens": 0}
			}
		}),
	)?;

	let mut blocks = StreamBlocks::default();
	for ev in events {
		match ev {
			Event::Text(_) | Event::Special { .. } => {
				if let Some(delta) = parser.push_event(&ev) {
					blocks.emit(&mut conn, delta)?;
				}
			}
			Event::Logprobs(_) => {}
			Event::Error(e) => {
				send_sse(&mut conn, "error", &anthropic_error_body(&e))?;
				return Ok(());
			}
			Event::Done(d) => {
				let tail = parser.finish();
				blocks.emit(&mut conn, tail)?;
				blocks.finish(&mut conn, &d)?;
			}
		}
	}

	Ok(())
}

/// Count tokens for /v1/messages/count_tokens endpoint.
pub fn count_tokens(
	req: &Value, template: &ChatTemplate, tok: &Tokenizer, default_kwargs: &Map<String, Value>,
) -> Result<Value, Error> {
	let messages = convert_messages_to_openai(req)?;
	let tools = convert_tools(req.get("tools"));

	let mut kwargs = default_kwargs.clone();
	if let Some(thinking) = req.get("thinking")
		&& let Some(enabled) = thinking.get("enabled").and_then(Value::as_bool)
	{
		kwargs.remove("reasoning_effort");
		kwargs.insert("enable_thinking".into(), Value::Bool(enabled));
	}

	let tokens = template.encode(tok, &messages, tools.as_ref(), &kwargs)?;

	Ok(json!({
					"input_tokens": tokens.len()
	}))
}
