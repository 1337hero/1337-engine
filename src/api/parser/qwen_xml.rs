//! Parser for Qwen's reasoning (`</think>`) and line-delimited `<tool_call>` XML output format.
//!
//! Follows the grammar shipped with the Qwen4 checkpoint (`encoding_qwen4.py` / `qwen4_detector.py`)
//! and matching Qwen3.8's chat template, where structural tags count only on their own line:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=ARG>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! When the tokenizer exposes dedicated special token IDs for `</think>`, `<tool_call>`, and
//! `</tool_call>`, genuine protocol boundaries are matched strictly by token ID so literal tag
//! strings inside ordinary text cannot prematurely end reasoning or close a tool call. When those
//! IDs are unavailable (synthetic byte tokenizers or text-only callers), the parser falls back to
//! incremental text scanning.

use std::collections::HashSet;
use std::ops::Range;

use serde_json::{Map, Value};

use crate::api::internal::Thinking;
use crate::api::toolcall::{ToolCall, ToolSchema, ToolSchemas, argument_value};
use crate::tokenizer::{TokenKind, Tokenizer};

use super::ResponseDelta;

const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";
const PARAMETER_CLOSE_PREFIX: &str = "</parameter";

const FUNCTION_HEADERS: [&str; 2] = ["\n<function=", "\r\n<function="];
// Longest closing sequence in text fallback: `</function>\r\n</tool_call>`.
const CALL_END_MAX_LEN: usize = FUNCTION_CLOSE.len() + 2 + TOOL_CALL_CLOSE.len();

#[derive(Debug, Clone, Copy, Default)]
struct QwenTokens {
	think_close: Option<u32>,
	tool_open: Option<u32>,
	tool_close: Option<u32>,
}

impl QwenTokens {
	fn from_tokenizer(tok: &Tokenizer) -> Self {
		let special =
			|lit: &str| tok.special_id(lit).filter(|&id| tok.token_kind(id) == TokenKind::Special);
		Self {
			think_close: special(THINK_CLOSE),
			tool_open: special(TOOL_CALL_OPEN),
			tool_close: special(TOOL_CALL_CLOSE),
		}
	}

	fn has_tool_tokens(self) -> bool {
		matches!((self.tool_open, self.tool_close), (Some(open), Some(close)) if open != close)
	}
}

enum HeaderMatch {
	Matched(usize),
	NeedMore,
	NotHeader,
}

fn match_function_header(after_open: &str) -> HeaderMatch {
	for header in FUNCTION_HEADERS {
		if after_open.starts_with(header) {
			return HeaderMatch::Matched(header.len());
		}
	}
	if FUNCTION_HEADERS.iter().any(|header| header.starts_with(after_open)) {
		HeaderMatch::NeedMore
	} else {
		HeaderMatch::NotHeader
	}
}

/// Length of the trailing suffix of `text` that could be the start of `<tool_call>`.
fn partial_open_len(text: &str) -> usize {
	text
		.rfind('<')
		.map(|at| &text[at..])
		.filter(|tail| TOOL_CALL_OPEN.starts_with(tail))
		.map_or(0, str::len)
}

/// Extract `NAME` from the remainder of a `<function=NAME>` line (before `\n`).
fn parse_function_name(line: &str) -> Option<&str> {
	let line = line.strip_suffix('\r').unwrap_or(line);
	let name = line.strip_suffix('>')?.trim();
	(!name.is_empty() && !name.contains(['<', '>'])).then_some(name)
}

/// Extract `NAME` from a standalone `<function=NAME>` line.
fn parse_function_line(line: &str) -> Option<&str> {
	parse_function_name(line.strip_prefix(FUNCTION_OPEN)?)
}

/// Extract `KEY` from a standalone `<parameter=KEY>` line.
fn parse_parameter_line(line: &str) -> Option<&str> {
	let key = line.strip_prefix(PARAMETER_OPEN)?.strip_suffix('>')?.trim();
	(!key.is_empty() && !key.contains(['<', '>'])).then_some(key)
}

/// Find the first `</function>\r?\n</tool_call>` closing sequence in `body` at or after
/// `search_from`, requiring `</function>` to begin on its own line.
/// Returns `(close_start, close_end)` byte offsets relative to `body`.
fn find_call_end(body: &str, search_from: usize) -> Option<(usize, usize)> {
	let mut pos = search_from;
	while let Some(rel) = body[pos..].find(FUNCTION_CLOSE) {
		let at = pos + rel;
		let at_line_start = at == 0 || body.as_bytes()[at - 1] == b'\n';
		let after_fn = at + FUNCTION_CLOSE.len();
		if at_line_start {
			let rest = &body[after_fn..];
			if let Some(after_nl) = rest.strip_prefix("\r\n").or_else(|| rest.strip_prefix('\n'))
				&& after_nl.starts_with(TOOL_CALL_CLOSE)
			{
				let nl_len = rest.len() - after_nl.len();
				return Some((at, after_fn + nl_len + TOOL_CALL_CLOSE.len()));
			}
		}
		pos = after_fn;
	}
	None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseMode {
	/// Exact checkpoint grammar: each parameter ends at a `</parameter>` line followed by EOF or
	/// the next `<parameter=KEY>` line.
	Strict,
	/// Also repairs a missing `</parameter>` at EOF or a misspelled `</parameter...` closing line.
	Repair,
	/// Also splits an unclosed parameter when an embedded `<parameter=KEY>` line matches a
	/// target key not yet opened.
	RepairSplit,
}

struct ParsedParams<'a> {
	values: Vec<(&'a str, String)>,
	embedded: HashSet<&'a str>,
}

fn ends_parameter(lines: &[&str], mut index: usize) -> bool {
	while index < lines.len() && lines[index].trim().is_empty() {
		index += 1;
	}
	index == lines.len() || parse_parameter_line(lines[index]).is_some()
}

fn close_unterminated<'a>(
	key: &'a str, value_lines: &[&str], mode: ParseMode, values: &mut Vec<(&'a str, String)>,
) -> Option<()> {
	if mode == ParseMode::Strict {
		return None;
	}
	let last = value_lines.last()?;
	if last.starts_with("</") || value_lines.contains(&TOOL_CALL_OPEN) {
		return None;
	}
	values.push((key, value_lines.join("\n")));
	Some(())
}

/// Parse parameter lines from a single function body.
fn parse_parameter_lines<'a, F>(
	lines: &[&'a str], mode: ParseMode, is_split_candidate: F,
) -> Option<ParsedParams<'a>>
where
	F: Fn(&str) -> bool,
{
	let mut values: Vec<(&'a str, String)> = Vec::new();
	let mut seen: HashSet<&'a str> = HashSet::new();
	let mut embedded: HashSet<&'a str> = HashSet::new();
	let mut active_key: Option<&'a str> = None;
	let mut value_lines: Vec<&'a str> = Vec::new();

	for (index, &line) in lines.iter().enumerate() {
		let Some(key) = active_key else {
			if let Some(next_key) = parse_parameter_line(line) {
				active_key = Some(next_key);
				value_lines.clear();
			} else if !line.trim().is_empty() {
				return None;
			}
			continue;
		};

		if line == PARAMETER_CLOSE && (mode != ParseMode::Strict || ends_parameter(lines, index + 1)) {
			values.push((key, value_lines.join("\n")));
			seen.insert(key);
			active_key = None;
			continue;
		}

		if mode != ParseMode::Strict
			&& line.starts_with(PARAMETER_CLOSE_PREFIX)
			&& ends_parameter(lines, index + 1)
		{
			if value_lines.is_empty() {
				return None;
			}
			values.push((key, value_lines.join("\n")));
			seen.insert(key);
			active_key = None;
			continue;
		}

		if let Some(next_key) = parse_parameter_line(line)
			&& next_key != key
			&& is_split_candidate(next_key)
			&& !seen.contains(next_key)
		{
			if mode == ParseMode::RepairSplit {
				close_unterminated(key, &value_lines, mode, &mut values)?;
				seen.insert(key);
				active_key = Some(next_key);
				value_lines.clear();
				continue;
			}
			embedded.insert(next_key);
		}

		value_lines.push(line);
	}

	if let Some(key) = active_key {
		close_unterminated(key, &value_lines, mode, &mut values)?;
		seen.insert(key);
	}

	embedded.retain(|k| !seen.contains(k));
	Some(ParsedParams { values, embedded })
}

fn decode_arguments(params: &[(&str, String)], schema: Option<&ToolSchema>) -> Map<String, Value> {
	let mut arguments = Map::with_capacity(params.len());
	for (key, raw) in params {
		let param_schema = schema.and_then(|s| s.parameter_schema(key));
		arguments.insert((*key).to_string(), argument_value(raw, param_schema));
	}
	arguments
}

fn split_body_lines(normalized: &str) -> Vec<&str> {
	let mut lines: Vec<&str> = normalized.split('\n').collect();
	if lines.last() == Some(&"") {
		lines.pop();
	}
	lines
}

fn finalize_parsed(lines: &[&str], parsed: ParsedParams<'_>, schema: Option<&ToolSchema>) -> Value {
	if let Some(tool_schema) = schema {
		let unopened: HashSet<&str> =
			parsed.embedded.iter().copied().filter(|k| tool_schema.is_required(k)).collect();
		if !unopened.is_empty()
			&& let Some(split) =
				parse_parameter_lines(lines, ParseMode::RepairSplit, |k| unopened.contains(k))
		{
			let candidate = decode_arguments(&split.values, Some(tool_schema));
			if tool_schema.accepts_arguments(&candidate) {
				return Value::Object(candidate);
			}
		}
	}
	Value::Object(decode_arguments(&parsed.values, schema))
}

fn parse_function_arguments_strict(body: &str, schema: Option<&ToolSchema>) -> Option<Value> {
	if body.trim().is_empty() {
		return Some(Value::Object(Map::new()));
	}
	let normalized = body.replace("\r\n", "\n");
	let lines = split_body_lines(&normalized);
	let is_declared = |key: &str| schema.is_some_and(|s| s.is_declared(key));
	let parsed = parse_parameter_lines(&lines, ParseMode::Strict, is_declared)?;
	Some(finalize_parsed(&lines, parsed, schema))
}

fn parse_function_arguments_repair(body: &str, schema: Option<&ToolSchema>) -> Option<Value> {
	if body.trim().is_empty() {
		return Some(Value::Object(Map::new()));
	}
	let normalized = body.replace("\r\n", "\n");
	let lines = split_body_lines(&normalized);
	let is_declared = |key: &str| schema.is_some_and(|s| s.is_declared(key));
	if let Some(parsed) = parse_parameter_lines(&lines, ParseMode::Repair, is_declared) {
		return Some(finalize_parsed(&lines, parsed, schema));
	}
	let split = parse_parameter_lines(&lines, ParseMode::RepairSplit, is_declared)?;
	Some(Value::Object(decode_arguments(&split.values, schema)))
}

fn parse_function_arguments(body: &str, schema: Option<&ToolSchema>) -> Option<Value> {
	parse_function_arguments_strict(body, schema)
		.or_else(|| parse_function_arguments_repair(body, schema))
}

/// Fallback for a `<tool_call>` block holding multiple `<function=...>` sections separated by
/// standalone `</function>` + `<function=NAME>` lines outside parameters.
fn parse_multi_function_block(
	first_name: &str, body: &str, schemas: &ToolSchemas,
) -> Option<Vec<(String, Value)>> {
	let normalized = body.replace("\r\n", "\n");
	let lines = split_body_lines(&normalized);

	let mut sections: Vec<(&str, Vec<&str>)> = Vec::new();
	let mut current_name = first_name;
	let mut current_lines: Vec<&str> = Vec::new();
	let mut in_param = false;
	let mut i = 0;

	while i < lines.len() {
		let line = lines[i];
		if in_param {
			if line == PARAMETER_CLOSE {
				in_param = false;
			}
			current_lines.push(line);
			i += 1;
			continue;
		}
		if line == FUNCTION_CLOSE {
			let mut next = i + 1;
			while next < lines.len() && lines[next].trim().is_empty() {
				next += 1;
			}
			let next_name = parse_function_line(lines.get(next)?)?;
			sections.push((current_name, std::mem::take(&mut current_lines)));
			current_name = next_name;
			i = next + 1;
			continue;
		}
		if parse_parameter_line(line).is_some() {
			in_param = true;
		}
		current_lines.push(line);
		i += 1;
	}
	sections.push((current_name, current_lines));
	if sections.len() < 2 {
		return None;
	}

	let mut calls = Vec::with_capacity(sections.len());
	for (name, fn_lines) in sections {
		let fn_body = fn_lines.join("\n");
		let args = parse_function_arguments(&fn_body, schemas.tool(name))?;
		calls.push((name.to_string(), args));
	}
	Some(calls)
}

/// Read the calls of a `<tool_call>` block in checkpoint-first order:
/// 1. Strict single-function grammar (preserves literal `</parameter>\n</function>\n</tool_call>`
///    inside closed parameter values).
/// 2. Multi-function block fallback.
/// 3. SGLang missing/misspelled `</parameter>` repair.
fn parse_block_calls(
	first_name: &str, body: &str, schemas: &ToolSchemas,
) -> Option<Vec<(String, Value)>> {
	if let Some(args) = parse_function_arguments_strict(body, schemas.tool(first_name)) {
		return Some(vec![(first_name.to_string(), args)]);
	}
	if let Some(multi) = parse_multi_function_block(first_name, body, schemas) {
		return Some(multi);
	}
	let args = parse_function_arguments_repair(body, schemas.tool(first_name))?;
	Some(vec![(first_name.to_string(), args)])
}

/// Parse the inner text collected between real `tool_open` and `tool_close` special tokens.
fn parse_token_block(inner: &str, schemas: &ToolSchemas) -> Option<Vec<(String, Value)>> {
	let after_open = inner.strip_prefix("\r\n").or_else(|| inner.strip_prefix('\n'))?;
	let after_fn = after_open.strip_prefix(FUNCTION_OPEN)?;
	let nl = after_fn.find('\n')?;
	let name = parse_function_name(&after_fn[..nl])?;
	let rest = &after_fn[nl + 1..];
	let without_nl = rest.strip_suffix("\r\n").or_else(|| rest.strip_suffix('\n'))?;
	let before_close = without_nl.strip_suffix(FUNCTION_CLOSE)?;
	if !before_close.is_empty() && !before_close.ends_with('\n') {
		return None;
	}
	parse_block_calls(name, before_close, schemas)
}

#[derive(Debug)]
enum ThinkPhase {
	/// Active reasoning matched by a dedicated `</think>` token ID; trailing whitespace is held
	/// until non-whitespace text arrives or `</think>` drops it.
	TokenId { close_id: u32, pending_ws: String },
	/// Active reasoning matched by text scan for `</think>`.
	TextScan { buf: String },
	/// Reasoning finished (or disabled). `skip_blank` drops leading blank lines after `</think>`.
	Done { skip_blank: bool },
}

#[derive(Debug, Default)]
enum ToolScanState {
	/// Outside any `<tool_call>` block.
	#[default]
	Outside,
	/// Token-ID mode: collecting everything between real `tool_open` and `tool_close` tokens.
	InTokenBlock { raw: String, open_len: usize },
	/// Text-fallback mode: collecting the `<function=NAME>` header line until `\n`.
	ReadingName { raw: String, name_start: usize },
	/// Text-fallback mode: collecting body until a line-initial `</function>\r?\n</tool_call>`.
	InBody { raw: String, name_range: Range<usize>, body_start: usize, scanned_to: usize },
}

/// Unified reasoning + tool-call parser for Qwen3.5/3.6/3.8/4.
#[derive(Debug)]
pub(super) struct QwenXmlParser {
	tokens: QwenTokens,
	think: ThinkPhase,
	schemas: ToolSchemas,
	tool_state: ToolScanState,
	/// Unprocessed text waiting for more input in text-fallback mode.
	buf: String,
	/// Whitespace-only text buffered immediately after a valid tool call; dropped if another
	/// valid call or end-of-stream follows, flushed if ordinary text follows.
	after_call: bool,
	held_space: String,
	next_id: u32,
}

impl QwenXmlParser {
	pub(super) fn new(tok: &Tokenizer, thinking: Thinking, schemas: ToolSchemas) -> Self {
		Self::with_tokens(QwenTokens::from_tokenizer(tok), thinking, schemas)
	}

	pub(super) fn text_only(thinking: Thinking, schemas: ToolSchemas) -> Self {
		Self::with_tokens(QwenTokens::default(), thinking, schemas)
	}

	fn with_tokens(tokens: QwenTokens, thinking: Thinking, schemas: ToolSchemas) -> Self {
		let think = match thinking {
			Thinking::Disabled => ThinkPhase::Done { skip_blank: false },
			Thinking::Enabled => match tokens.think_close {
				Some(close_id) => ThinkPhase::TokenId { close_id, pending_ws: String::new() },
				None => ThinkPhase::TextScan { buf: String::new() },
			},
		};
		Self {
			tokens,
			think,
			schemas,
			tool_state: ToolScanState::Outside,
			buf: String::new(),
			after_call: false,
			held_space: String::new(),
			next_id: 0,
		}
	}

	pub(super) fn push_text(&mut self, chunk: &str) -> ResponseDelta {
		if chunk.is_empty() {
			return ResponseDelta::default();
		}
		let mut out = ResponseDelta::default();
		let answer: Option<String> = match &mut self.think {
			ThinkPhase::TokenId { pending_ws, .. } => {
				push_reasoning_with_ws_hold(pending_ws, chunk, &mut out.reasoning);
				None
			}
			ThinkPhase::TextScan { buf } => {
				buf.push_str(chunk);
				if let Some(pos) = buf.find(THINK_CLOSE) {
					out.reasoning.push_str(buf[..pos].trim_end());
					let tail = buf[pos + THINK_CLOSE.len()..].trim_start().to_string();
					let skip_blank = tail.is_empty();
					self.think = ThinkPhase::Done { skip_blank };
					(!tail.is_empty()).then_some(tail)
				} else {
					let safe_end = buf.floor_char_boundary(buf.len().saturating_sub(THINK_CLOSE.len() - 1));
					let emit_end = buf[..safe_end].trim_end().len();
					if emit_end > 0 {
						out.reasoning.push_str(&buf[..emit_end]);
						buf.drain(..emit_end);
					}
					None
				}
			}
			ThinkPhase::Done { skip_blank } => {
				let trimmed = if *skip_blank { chunk.trim_start() } else { chunk };
				*skip_blank &= trimmed.is_empty();
				if !trimmed.is_empty() {
					self.feed_tool_text(trimmed, &mut out);
				}
				None
			}
		};
		if let Some(answer) = answer {
			self.feed_tool_text(&answer, &mut out);
		}
		out
	}

	pub(super) fn push_special(&mut self, id: u32, text: &str) -> ResponseDelta {
		let mut out = ResponseDelta::default();
		match &mut self.think {
			ThinkPhase::TokenId { close_id, pending_ws } => {
				if id == *close_id {
					pending_ws.clear();
					self.think = ThinkPhase::Done { skip_blank: true };
				} else if !text.is_empty() {
					push_reasoning_with_ws_hold(pending_ws, text, &mut out.reasoning);
				}
				return out;
			}
			ThinkPhase::TextScan { .. } => {
				return self.push_text(text);
			}
			ThinkPhase::Done { skip_blank } => {
				if !text.is_empty() {
					*skip_blank = false;
				}
			}
		}

		if self.schemas.is_empty() {
			out.content.push_str(text);
			return out;
		}
		if !self.tokens.has_tool_tokens() {
			self.feed_tool_text(text, &mut out);
			return out;
		}
		self.feed_tool_special(id, text, &mut out);
		out
	}

	pub(super) fn finish(&mut self) -> ResponseDelta {
		let mut out = ResponseDelta::default();
		match std::mem::replace(&mut self.think, ThinkPhase::Done { skip_blank: false }) {
			ThinkPhase::TokenId { pending_ws, .. } => {
				out.reasoning.push_str(&pending_ws);
			}
			ThinkPhase::TextScan { buf } => {
				out.reasoning.push_str(&buf);
			}
			ThinkPhase::Done { .. } => {}
		}

		if self.schemas.is_empty() {
			return out;
		}
		if !self.tokens.has_tool_tokens() {
			self.drain_text_tools(&mut out);
		}
		match std::mem::take(&mut self.tool_state) {
			ToolScanState::Outside => {
				let rem = std::mem::take(&mut self.buf);
				if !rem.is_empty() {
					self.emit_content(&rem, &mut out.content);
				}
			}
			ToolScanState::InTokenBlock { raw, .. } => {
				self.emit_content(&raw, &mut out.content);
			}
			ToolScanState::ReadingName { mut raw, .. } | ToolScanState::InBody { mut raw, .. } => {
				raw.push_str(&std::mem::take(&mut self.buf));
				self.emit_content(&raw, &mut out.content);
			}
		}
		self.held_space.clear();
		self.after_call = false;
		out
	}

	fn emit_content(&mut self, text: &str, out: &mut String) {
		if text.is_empty() {
			return;
		}
		if self.after_call {
			if text.chars().all(char::is_whitespace) {
				self.held_space.push_str(text);
				return;
			}
			out.push_str(&self.held_space);
			self.held_space.clear();
			self.after_call = false;
		}
		out.push_str(text);
	}

	fn feed_tool_text(&mut self, text: &str, out: &mut ResponseDelta) {
		if self.schemas.is_empty() {
			out.content.push_str(text);
			return;
		}
		if self.tokens.has_tool_tokens() {
			match &mut self.tool_state {
				ToolScanState::Outside => self.emit_content(text, &mut out.content),
				ToolScanState::InTokenBlock { raw, .. } => raw.push_str(text),
				ToolScanState::ReadingName { .. } | ToolScanState::InBody { .. } => {
					unreachable!("text-scan state cannot be entered in token-ID mode")
				}
			}
			return;
		}
		self.buf.push_str(text);
		self.drain_text_tools(out);
	}

	fn feed_tool_special(&mut self, id: u32, text: &str, out: &mut ResponseDelta) {
		let is_open = Some(id) == self.tokens.tool_open;
		let is_close = Some(id) == self.tokens.tool_close;

		match &mut self.tool_state {
			ToolScanState::Outside => {
				if is_open {
					self.tool_state = ToolScanState::InTokenBlock { raw: text.to_string(), open_len: text.len() };
				} else {
					self.emit_content(text, &mut out.content);
				}
			}
			ToolScanState::InTokenBlock { raw, open_len } => {
				if is_close {
					let open_len = *open_len;
					let body_end = raw.len();
					raw.push_str(text);
					let raw = std::mem::take(raw);
					self.tool_state = ToolScanState::Outside;
					match parse_token_block(&raw[open_len..body_end], &self.schemas) {
						Some(parsed) => {
							self.after_call = true;
							self.held_space.clear();
							for (fn_name, arguments) in parsed {
								out.calls.push(self.next_call(fn_name, arguments));
							}
						}
						None => self.emit_content(&raw, &mut out.content),
					}
				} else if is_open {
					let prev = std::mem::take(raw);
					self.tool_state = ToolScanState::InTokenBlock { raw: text.to_string(), open_len: text.len() };
					self.emit_content(&prev, &mut out.content);
				} else {
					raw.push_str(text);
				}
			}
			ToolScanState::ReadingName { .. } | ToolScanState::InBody { .. } => {
				unreachable!("text-scan state cannot be entered in token-ID mode")
			}
		}
	}

	fn drain_text_tools(&mut self, out: &mut ResponseDelta) {
		loop {
			match &mut self.tool_state {
				ToolScanState::Outside => {
					let Some(open_pos) = self.buf.find(TOOL_CALL_OPEN) else {
						let held = partial_open_len(&self.buf);
						let emit_len = self.buf.len() - held;
						if emit_len > 0 {
							let safe: String = self.buf.drain(..emit_len).collect();
							self.emit_content(&safe, &mut out.content);
						}
						return;
					};
					if open_pos > 0 {
						let prefix: String = self.buf.drain(..open_pos).collect();
						self.emit_content(&prefix, &mut out.content);
					}
					let after = &self.buf[TOOL_CALL_OPEN.len()..];
					match match_function_header(after) {
						HeaderMatch::Matched(header_len) => {
							let name_start = TOOL_CALL_OPEN.len() + header_len;
							let raw: String = self.buf.drain(..name_start).collect();
							self.tool_state = ToolScanState::ReadingName { raw, name_start };
						}
						HeaderMatch::NeedMore => return,
						HeaderMatch::NotHeader => {
							self.buf.drain(..TOOL_CALL_OPEN.len());
							self.emit_content(TOOL_CALL_OPEN, &mut out.content);
						}
					}
				}
				ToolScanState::ReadingName { raw, name_start } => {
					let Some(nl) = self.buf.find('\n') else {
						raw.push_str(&self.buf);
						self.buf.clear();
						return;
					};
					raw.push_str(&self.buf[..=nl]);
					self.buf.drain(..=nl);
					let name_range = *name_start..raw.len() - 1;
					if parse_function_name(&raw[name_range.clone()]).is_some() {
						let body_start = raw.len();
						let raw = std::mem::take(raw);
						self.tool_state =
							ToolScanState::InBody { raw, name_range, body_start, scanned_to: body_start };
					} else {
						let mut raw = std::mem::take(raw);
						let rest = raw.split_off(TOOL_CALL_OPEN.len());
						self.buf.insert_str(0, &rest);
						self.tool_state = ToolScanState::Outside;
						self.emit_content(TOOL_CALL_OPEN, &mut out.content);
					}
				}
				ToolScanState::InBody { raw, name_range, body_start, scanned_to } => {
					let prev_scanned = *scanned_to;
					let body_start = *body_start;
					raw.push_str(&self.buf);
					self.buf.clear();

					let body = &raw[body_start..];
					let prev_body_len = prev_scanned - body_start;
					let search_from = body.floor_char_boundary(prev_body_len.saturating_sub(CALL_END_MAX_LEN - 1));
					let Some((close_start, close_end)) = find_call_end(body, search_from) else {
						*scanned_to = raw.len();
						return;
					};

					let block_end = body_start + close_end;
					let name_range = name_range.clone();
					let mut raw = std::mem::take(raw);
					self.buf = raw.split_off(block_end);
					self.tool_state = ToolScanState::Outside;

					let name =
						parse_function_name(&raw[name_range]).expect("function name validated in ReadingName");
					let block_body = &raw[body_start..body_start + close_start];
					match parse_block_calls(name, block_body, &self.schemas) {
						Some(parsed) => {
							self.after_call = true;
							self.held_space.clear();
							for (fn_name, arguments) in parsed {
								out.calls.push(self.next_call(fn_name, arguments));
							}
						}
						None => {
							if let Some(rel) = raw[TOOL_CALL_OPEN.len()..].find(TOOL_CALL_OPEN) {
								let split = TOOL_CALL_OPEN.len() + rel;
								let tail = raw.split_off(split);
								self.buf.insert_str(0, &tail);
								self.emit_content(&raw, &mut out.content);
							} else {
								self.emit_content(&raw, &mut out.content);
							}
						}
					}
				}
				ToolScanState::InTokenBlock { .. } => {
					unreachable!("token-block state cannot be entered in text-fallback mode")
				}
			}
		}
	}

	fn next_call(&mut self, name: String, arguments: Value) -> ToolCall {
		let id = format!("call_{}", self.next_id);
		self.next_id += 1;
		ToolCall { id, name, arguments }
	}
}

/// Stream reasoning `chunk` into `out`, holding back any trailing whitespace in `pending_ws` so a
/// subsequent `</think>` token drops it cleanly regardless of chunk boundaries.
fn push_reasoning_with_ws_hold(pending_ws: &mut String, chunk: &str, out: &mut String) {
	let trimmed = chunk.trim_end();
	if trimmed.is_empty() {
		pending_ws.push_str(chunk);
		return;
	}
	if !pending_ws.is_empty() {
		out.push_str(pending_ws);
		pending_ws.clear();
	}
	out.push_str(trimmed);
	pending_ws.push_str(&chunk[trimmed.len()..]);
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::api::parser::ResponseParser;
	use crate::chat::ChatProtocol;

	const CHUNK_SIZES: [usize; 5] = [1, 2, 3, 7, 13];

	fn default_schemas() -> ToolSchemas {
		ToolSchemas::new(Some(&json!([{"name": "f"}])))
	}

	fn qwen_tok() -> Tokenizer {
		Tokenizer::from_byte_vocab_with_added(&[
			("<|endoftext|>", TokenKind::SilentControl),
			("<|im_start|>", TokenKind::SilentControl),
			("<|im_end|>", TokenKind::SilentControl),
			("<think>", TokenKind::Special),
			("</think>", TokenKind::Special),
			("<tool_call>", TokenKind::Special),
			("</tool_call>", TokenKind::Special),
		])
	}

	#[derive(Clone, Debug)]
	enum Piece {
		Text(String),
		Special(u32, String),
	}

	/// Split `input` at `<tool_call>` / `</tool_call>` / `</think>` boundaries into genuine
	/// `Special` pieces for token-ID mode testing.
	fn split_as_specials(tok: &Tokenizer, input: &str, tags: &[&str]) -> Vec<Piece> {
		let mut pieces = Vec::new();
		let mut rest = input;
		while !rest.is_empty() {
			let mut best: Option<(usize, &str, u32)> = None;
			for &tag in tags {
				if let Some(pos) = rest.find(tag)
					&& best.is_none_or(|(p, _, _)| pos < p)
				{
					let id = tok.special_id(tag).expect("tag in synthetic qwen_tok");
					best = Some((pos, tag, id));
				}
			}
			match best {
				Some((pos, tag, id)) => {
					if pos > 0 {
						pieces.push(Piece::Text(rest[..pos].to_string()));
					}
					pieces.push(Piece::Special(id, tag.to_string()));
					rest = &rest[pos + tag.len()..];
				}
				None => {
					pieces.push(Piece::Text(rest.to_string()));
					break;
				}
			}
		}
		pieces
	}

	fn run_pieces(
		mut parser: ResponseParser, pieces: &[Piece], chunk_chars: usize,
	) -> (String, String, Vec<(String, Value)>) {
		let mut total = ResponseDelta::default();
		for piece in pieces {
			match piece {
				Piece::Text(s) => {
					let chars: Vec<char> = s.chars().collect();
					for chunk in chars.chunks(chunk_chars) {
						total.extend(parser.push_text(&chunk.iter().collect::<String>()));
					}
				}
				Piece::Special(id, text) => {
					total.extend(parser.push_special(*id, text));
				}
			}
		}
		total.extend(parser.finish());
		(total.reasoning, total.content, total.calls.into_iter().map(|c| (c.name, c.arguments)).collect())
	}

	/// Parse `input` in text-fallback mode across whole + small chunk sizes, asserting invariance.
	fn parse_text_mode(
		thinking: Thinking, schemas: &ToolSchemas, input: &str,
	) -> (String, String, Vec<(String, Value)>) {
		let pieces = vec![Piece::Text(input.to_string())];
		let whole =
			run_pieces(ResponseParser::for_text_only(thinking, schemas.clone()), &pieces, usize::MAX);
		for chunk_chars in CHUNK_SIZES {
			let chunked =
				run_pieces(ResponseParser::for_text_only(thinking, schemas.clone()), &pieces, chunk_chars);
			assert_eq!(chunked, whole, "text-mode chunks of {chunk_chars}: {input:?}");
		}
		whole
	}

	/// Parse `pieces` in token-ID mode across whole + small chunk sizes, asserting invariance.
	fn parse_token_mode(
		tok: &Tokenizer, thinking: Thinking, schemas: &ToolSchemas, pieces: &[Piece],
	) -> (String, String, Vec<(String, Value)>) {
		let whole = run_pieces(
			ResponseParser::new(ChatProtocol::Qwen4, tok, thinking, schemas.clone()),
			pieces,
			usize::MAX,
		);
		for chunk_chars in CHUNK_SIZES {
			let chunked = run_pieces(
				ResponseParser::new(ChatProtocol::Qwen4, tok, thinking, schemas.clone()),
				pieces,
				chunk_chars,
			);
			assert_eq!(chunked, whole, "token-mode chunks of {chunk_chars}: {pieces:?}");
		}
		whole
	}

	/// Parse `input` in BOTH text-fallback mode and token-ID mode (promoting `<tool_call>` /
	/// `</tool_call>` to real specials), asserting both modes agree across all chunk sizes.
	fn parse_both(schemas: &ToolSchemas, input: &str) -> (String, Vec<(String, Value)>) {
		let (r_text, c_text, calls_text) = parse_text_mode(Thinking::Disabled, schemas, input);
		assert!(r_text.is_empty());

		let tok = qwen_tok();
		let pieces = split_as_specials(&tok, input, &[TOOL_CALL_OPEN, TOOL_CALL_CLOSE]);
		let (r_tok, c_tok, calls_tok) = parse_token_mode(&tok, Thinking::Disabled, schemas, &pieces);
		assert!(r_tok.is_empty());
		assert_eq!(
			(c_tok, calls_tok),
			(c_text.clone(), calls_text.clone()),
			"token-ID mode diverged from text mode on {input:?}"
		);
		(c_text, calls_text)
	}

	fn parse(input: &str) -> (String, Vec<(String, Value)>) {
		parse_both(&default_schemas(), input)
	}

	// --- Thinking tests (migrated from ThinkSplit + anti-spoofing) ---

	#[test]
	fn think_drops_blank_lines_after_close_in_both_modes() {
		let tok = qwen_tok();
		let close_id = tok.special_id(THINK_CLOSE).unwrap();

		let (r, c, calls) =
			parse_text_mode(Thinking::Enabled, &ToolSchemas::default(), "why</think>\n\n51\n\nmore");
		assert_eq!((r.as_str(), c.as_str(), calls.len()), ("why", "51\n\nmore", 0));

		let pieces = vec![
			Piece::Text("why".into()),
			Piece::Special(close_id, THINK_CLOSE.into()),
			Piece::Text("\n\n".into()),
			Piece::Text("51\n\nmore".into()),
		];
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Enabled, &ToolSchemas::default(), &pieces);
		assert_eq!((r.as_str(), c.as_str(), calls.len()), ("why", "51\n\nmore", 0));
	}

	#[test]
	fn think_trims_trailing_whitespace_before_close_in_both_modes() {
		let tok = qwen_tok();
		let input = "reasoning line        \n</think>\n\nanswer";
		let (r_text, c_text, _) = parse_text_mode(Thinking::Enabled, &ToolSchemas::default(), input);
		assert_eq!((r_text.as_str(), c_text.as_str()), ("reasoning line", "answer"));

		let pieces = split_as_specials(&tok, input, &[THINK_CLOSE]);
		let (r_tok, c_tok, _) =
			parse_token_mode(&tok, Thinking::Enabled, &ToolSchemas::default(), &pieces);
		assert_eq!((r_tok.as_str(), c_tok.as_str()), ("reasoning line", "answer"));
	}

	#[test]
	fn think_disabled_leaves_tags_in_content() {
		let (r, c, calls) =
			parse_text_mode(Thinking::Disabled, &ToolSchemas::default(), "<think>foo</think>bar");
		assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "<think>foo</think>bar", 0));

		let tok = qwen_tok();
		let pieces = split_as_specials(&tok, "<think>foo</think>bar", &["<think>", THINK_CLOSE]);
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Disabled, &ToolSchemas::default(), &pieces);
		assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "<think>foo</think>bar", 0));
	}

	#[test]
	fn think_unclosed_flushes_reasoning_verbatim() {
		let tok = qwen_tok();
		let input = "still thinking   ";
		let (r_text, c_text, _) = parse_text_mode(Thinking::Enabled, &ToolSchemas::default(), input);
		assert_eq!((r_text.as_str(), c_text.as_str()), (input, ""));

		let pieces = vec![Piece::Text(input.into())];
		let (r_tok, c_tok, _) =
			parse_token_mode(&tok, Thinking::Enabled, &ToolSchemas::default(), &pieces);
		assert_eq!((r_tok.as_str(), c_tok.as_str()), (input, ""));
	}

	#[test]
	fn literal_think_close_in_text_does_not_exit_reasoning_in_token_id_mode() {
		let tok = qwen_tok();
		let close_id = tok.special_id(THINK_CLOSE).unwrap();
		let pieces = vec![
			Piece::Text("The tag </think> should not end my thought.\n".into()),
			Piece::Special(close_id, THINK_CLOSE.into()),
			Piece::Text("\n\nFinal answer.".into()),
		];
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Enabled, &ToolSchemas::default(), &pieces);
		assert_eq!(r, "The tag </think> should not end my thought.");
		assert_eq!(c, "Final answer.");
		assert!(calls.is_empty());

		// Negative control: text-only mode exits early at the literal </think>.
		let raw = "The tag </think> should not end my thought.\n</think>\n\nFinal answer.";
		let (r_text, c_text, _) = parse_text_mode(Thinking::Enabled, &ToolSchemas::default(), raw);
		assert_eq!(r_text, "The tag");
		assert!(c_text.contains("should not end my thought."));
	}

	#[test]
	fn reasoning_followed_by_tool_call_in_both_modes() {
		let tok = qwen_tok();
		let input = "Let me check.\n</think>\n\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";
		let (r_text, c_text, calls_text) = parse_text_mode(Thinking::Enabled, &default_schemas(), input);
		assert_eq!(r_text, "Let me check.");
		assert_eq!(c_text, "");
		assert_eq!(calls_text, [("f".to_string(), json!({"a": 1}))]);

		let pieces = split_as_specials(&tok, input, &[THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE]);
		let (r_tok, c_tok, calls_tok) =
			parse_token_mode(&tok, Thinking::Enabled, &default_schemas(), &pieces);
		assert_eq!(r_tok, "Let me check.");
		assert_eq!(c_tok, "");
		assert_eq!(calls_tok, [("f".to_string(), json!({"a": 1}))]);
	}

	// --- Anti-spoofing negative control & proof of Phase 1+2 fix ---

	#[test]
	fn pasted_full_closing_tags_inside_parameter_survive_in_token_id_mode() {
		let tok = qwen_tok();
		let open_id = tok.special_id(TOOL_CALL_OPEN).unwrap();
		let close_id = tok.special_id(TOOL_CALL_CLOSE).unwrap();

		let tools = json!([{
			"type": "function",
			"function": {
				"name": "write_file",
				"parameters": {
					"type": "object",
					"required": ["path", "content"],
					"properties": {
						"path": {"type": "string"},
						"content": {"type": "string"}
					}
				}
			}
		}]);
		let schemas = ToolSchemas::new(Some(&tools));
		let pasted = concat!(
			"Example tool call:\n",
			"<tool_call>\n",
			"<function=demo>\n",
			"<parameter=x>\n",
			"1\n",
			"</parameter>\n",
			"</function>\n",
			"</tool_call>\n",
			"after example"
		);
		let body = format!(
			"\n<function=write_file>\n<parameter=path>\ndocs.md\n</parameter>\n<parameter=content>\n{pasted}\n</parameter>\n</function>\n"
		);

		// Token-ID mode: only real Special(open_id) / Special(close_id) frame the call.
		let pieces = vec![
			Piece::Special(open_id, TOOL_CALL_OPEN.into()),
			Piece::Text(body.clone()),
			Piece::Special(close_id, TOOL_CALL_CLOSE.into()),
		];
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Disabled, &schemas, &pieces);
		assert_eq!(r, "");
		assert_eq!(c, "");
		assert_eq!(calls, [("write_file".to_string(), json!({"path": "docs.md", "content": pasted}))]);

		// Negative control: text-only parsing cannot distinguish the pasted </function>\n</tool_call>
		// from the real closing delimiter, so it truncates/breaks the parameter value.
		let raw = format!("{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}");
		let (_, text_content, text_calls) = parse_text_mode(Thinking::Disabled, &schemas, &raw);
		assert_ne!(
			(text_content, text_calls),
			(String::new(), vec![("write_file".to_string(), json!({"path": "docs.md", "content": pasted}))]),
			"text-only mode should fail to preserve standalone </parameter>\\n</function>\\n</tool_call>"
		);
	}

	#[test]
	fn literal_tool_call_in_text_is_ignored_in_token_id_mode() {
		let tok = qwen_tok();
		let literal = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
		let pieces = vec![Piece::Text(literal.into())];
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Disabled, &default_schemas(), &pieces);
		assert_eq!(r, "");
		assert_eq!(c, literal);
		assert!(calls.is_empty());
	}

	// --- Tool-call grammar, repair, and fallback tests ---

	#[test]
	fn malformed_blocks_pass_through_verbatim() {
		for block in [
			"<tool_call>\nnot a call\n</tool_call>",
			"<tool_call></tool_call>",
			"<tool_call><function=></function></tool_call>",
			"<tool_call><function=f></tool_call>",
			"<tool_call><function=f><parameter=a>1</parameter><parameter=b>2</function></tool_call>",
			"<tool_call><function=f>stray<parameter=a>1</parameter></function></tool_call>",
			"<tool_call><function=f></function><function=g></tool_call>",
			"<function=f>stray</function>",
			"<tool_call>\n<function=>\n</function>\n</tool_call>",
			"<tool_call>\n<function=f>\nstray\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
			"<tool_call>\n<function=f>\n<parameter=a>\n</function>\n</tool_call>",
			"<tool_call>\n<function=f>\n<parameter=a>\n1\n</wrong>\n</function>\n</tool_call>",
			"<tool_call>\n<function=f>\n</function>\n<function=g>\n</tool_call>",
			"<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\nstray\n</function>\n</tool_call>",
		] {
			let input = format!("é before {block} after");
			assert_eq!(parse(&input), (input.clone(), vec![]), "block: {block:?}");
		}
	}

	#[test]
	fn unclosed_blocks_pass_through_verbatim() {
		for input in [
			"text <tool_call>",
			"text <tool_call>\n",
			"text <tool_call>\n<function=f",
			"text <tool_call>\n<function=f>\n<parameter=a>\nhalf a val",
			"text <function=f><parameter=a>1</parameter>",
			"text <tool_",
			"a < b",
		] {
			assert_eq!(parse(input), (input.to_string(), vec![]), "input: {input:?}");
		}
	}

	#[test]
	fn one_line_calls_and_bare_functions_stay_raw_text() {
		for input in [
			"<tool_call><function=f></function></tool_call>",
			"<tool_call><function=f><parameter=a>1</parameter></function></tool_call>",
			"Sure. <function=f>\n<parameter=a>\n1\n</parameter>\n</function> ok",
			"Sure. <function=f><parameter=a>1</parameter></function> ok",
		] {
			assert_eq!(parse(input), (input.to_string(), vec![]), "input: {input:?}");
		}
	}

	#[test]
	fn a_malformed_block_leaves_its_neighbours_intact() {
		let good = |name: &str| format!("<tool_call>\n<function={name}>\n</function>\n</tool_call>");
		let bad = "<tool_call>oops</tool_call>";
		let (text, calls) = parse(&format!("{}{bad}{}", good("f"), good("g")));
		assert_eq!(text, bad);
		assert_eq!(calls, [("f".to_string(), json!({})), ("g".to_string(), json!({}))]);

		let bad_header = "<tool_call>\n<function=bad\nprose ";
		let (text, calls) = parse(&format!("{bad_header}{}", good("g")));
		assert_eq!(text, bad_header);
		assert_eq!(calls, [("g".to_string(), json!({}))]);

		let bad_stray = "<tool_call>\n<function=f>\nstray\n";
		let (text, calls) = parse(&format!("{bad_stray}{}", good("g")));
		assert_eq!(text, bad_stray);
		assert_eq!(calls, [("g".to_string(), json!({}))]);

		let bad_unclosed = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</wrong>\n";
		let (text, calls) = parse(&format!("{bad_unclosed}{}", good("g")));
		assert_eq!(text, bad_unclosed);
		assert_eq!(calls, [("g".to_string(), json!({}))]);
	}

	#[test]
	fn one_block_may_hold_several_functions() {
		let (text, calls) = parse(
			"<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n<function=g>\n</function>\n</tool_call>",
		);
		assert_eq!(text, "");
		assert_eq!(calls, [("f".to_string(), json!({"a": 1})), ("g".to_string(), json!({}))]);
	}

	#[test]
	fn inline_and_non_closing_tags_stay_part_of_value() {
		let tools = json!([{
			"type": "function",
			"function": {
				"name": "write_file",
				"parameters": {"type": "object", "properties": {"content": {"type": "string"}}}
			}
		}]);
		let schemas = ToolSchemas::new(Some(&tools));
		let code = concat!(
			"let a = \"</tool_call>\";\n",
			"let b = \"</parameter>\";\n",
			"let c = \"</function>\n</tool_call>\";\n",
			"</function>\n",
			"not a tool_call close\n",
			"</tool_call>\n",
			"é 🚀 end"
		);
		let input = format!(
			"<tool_call>\n<function=write_file>\n<parameter=content>\n{code}\n</parameter>\n</function>\n</tool_call>"
		);
		let (_, text, calls) = parse_text_mode(Thinking::Disabled, &schemas, &input);
		assert_eq!(text, "");
		assert_eq!(calls, [("write_file".to_string(), json!({"content": code}))]);

		// In token-ID mode, only the outer tags are real specials; inner literal tags stay Text.
		let tok = qwen_tok();
		let pieces = vec![
			Piece::Special(tok.special_id(TOOL_CALL_OPEN).unwrap(), TOOL_CALL_OPEN.into()),
			Piece::Text(format!(
				"\n<function=write_file>\n<parameter=content>\n{code}\n</parameter>\n</function>\n"
			)),
			Piece::Special(tok.special_id(TOOL_CALL_CLOSE).unwrap(), TOOL_CALL_CLOSE.into()),
		];
		let (_, text, calls) = parse_token_mode(&tok, Thinking::Disabled, &schemas, &pieces);
		assert_eq!(text, "");
		assert_eq!(calls, [("write_file".to_string(), json!({"content": code}))]);
	}

	#[test]
	fn repairs_missing_parameter_close_at_end_of_body() {
		let input = "<tool_call>\n<function=f>\n<parameter=a>\nhello\n</function>\n</tool_call>";
		let (text, calls) = parse(input);
		assert_eq!(text, "");
		assert_eq!(calls, [("f".to_string(), json!({"a": "hello"}))]);
	}

	#[test]
	fn repairs_misspelled_parameter_close() {
		let input = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter1>\n<parameter=b>\n2\n</parameters>\n</function>\n</tool_call>";
		let (text, calls) = parse(input);
		assert_eq!(text, "");
		assert_eq!(calls, [("f".to_string(), json!({"a": 1, "b": 2}))]);
	}

	#[test]
	fn repairs_unclosed_parameter_before_required_parameter() {
		let tools = json!([{
			"type": "function",
			"function": {
				"name": "edit",
				"parameters": {
					"type": "object",
					"required": ["path", "content"],
					"properties": {
						"path": {"type": "string"},
						"content": {"type": "string"},
						"note": {"type": "string"}
					}
				}
			}
		}]);
		let schemas = ToolSchemas::new(Some(&tools));

		let one_missing = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_both(&schemas, one_missing);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		let both_missing = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n<parameter=content>\nfn main() {}\n</function>\n</tool_call>";
		let (text, calls) = parse_both(&schemas, both_missing);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		let misspelled_before_required = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter1>\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_both(&schemas, misspelled_before_required);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		let embedded_optional = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=content>\nline1\n<parameter=note>\nliteral\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_both(&schemas, embedded_optional);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[(
				"edit".to_string(),
				json!({"path": "src/main.rs", "content": "line1\n<parameter=note>\nliteral"})
			)]
		);
	}

	#[test]
	fn does_not_split_when_split_violates_required_schema() {
		let tools = json!([{
			"type": "function",
			"function": {
				"name": "run",
				"parameters": {
					"type": "object",
					"required": ["text", "count"],
					"properties": {
						"text": {"type": "string"},
						"count": {"type": "integer"}
					}
				}
			}
		}]);
		let schemas = ToolSchemas::new(Some(&tools));
		let input = "<tool_call>\n<function=run>\n<parameter=text>\nhello\n<parameter=count>\nnot_an_int\n</parameter>\n</function>\n</tool_call>";
		let (_, calls) = parse_both(&schemas, input);
		assert_eq!(calls, [("run".to_string(), json!({"text": "hello\n<parameter=count>\nnot_an_int"}))]);
	}

	#[test]
	fn handles_crlf_line_endings() {
		let input = "Hi\r\n<tool_call>\r\n<function=f>\r\n<parameter=a>\r\n1\r\n</parameter>\r\n</function>\r\n</tool_call>\r\n";
		let (text, calls) = parse(input);
		assert_eq!(text, "Hi\r\n");
		assert_eq!(calls, [("f".to_string(), json!({"a": 1}))]);
	}

	#[test]
	fn whitespace_between_calls_is_dropped_but_kept_before_text() {
		let call = |name: &str| format!("<tool_call>\n<function={name}>\n</function>\n</tool_call>");

		let (text, calls) = parse(&format!("{}\n{}\n", call("a"), call("b")));
		assert_eq!(text, "");
		assert_eq!(calls, [("a".to_string(), json!({})), ("b".to_string(), json!({}))]);

		let (text, calls) = parse(&format!("{}{}", call("a"), call("b")));
		assert_eq!(text, "");
		assert_eq!(calls, [("a".to_string(), json!({})), ("b".to_string(), json!({}))]);

		let (text, calls) = parse(&format!("{}\nDone", call("a")));
		assert_eq!(text, "\nDone");
		assert_eq!(calls, [("a".to_string(), json!({}))]);

		let (text, calls) = parse(&format!("{} <tool_call>\n<function=b>\n", call("a")));
		assert_eq!(text, " <tool_call>\n<function=b>\n");
		assert_eq!(calls, [("a".to_string(), json!({}))]);
	}

	#[test]
	fn non_call_tool_call_tag_streams_immediately() {
		let mut p = ResponseParser::for_text_only(Thinking::Disabled, default_schemas());
		let out = p.push_text("Use <tool_call> in prose and keep streaming");
		assert_eq!(out.content, "Use <tool_call> in prose and keep streaming");
		assert!(out.calls.is_empty());
		assert_eq!(p.finish(), ResponseDelta::default());
	}

	#[test]
	fn requests_without_tools_get_their_text_untouched() {
		let input = "Format: <tool_call>\n<function=f>\n</function>\n</tool_call> or <tool_";
		let mut p = ResponseParser::for_text_only(Thinking::Disabled, ToolSchemas::default());
		let out = p.push_text(input);
		assert_eq!(out.content, input);
		assert!(out.calls.is_empty());
		assert_eq!(p.finish(), ResponseDelta::default());

		let tok = qwen_tok();
		let pieces = split_as_specials(&tok, input, &[TOOL_CALL_OPEN, TOOL_CALL_CLOSE]);
		let (r, c, calls) = parse_token_mode(&tok, Thinking::Disabled, &ToolSchemas::default(), &pieces);
		assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", input, 0));
	}

	#[test]
	fn parse_single_call() {
		let input = r#"Sure! <tool_call>
<function=get_weather>
<parameter=location>
"San Francisco"
</parameter>
<parameter=unit>
"celsius"
</parameter>
</function>
</tool_call>"#;

		let (text, calls) = parse(input);
		assert_eq!(text, "Sure! ");
		assert_eq!(calls.len(), 1);
		assert_eq!(calls[0].0, "get_weather");
		assert_eq!(calls[0].1["location"], "San Francisco");
		assert_eq!(calls[0].1["unit"], "celsius");
	}

	fn edit_arguments(properties: Value, body: &str) -> Value {
		let tools = json!([{"type": "function", "function": {
			"name": "edit", "parameters": {"type": "object", "properties": properties}
		}}]);
		let schemas = ToolSchemas::new(Some(&tools));
		let input = format!("<tool_call>\n<function=edit>\n{body}\n</function>\n</tool_call>");
		let (_, calls) = parse_both(&schemas, &input);
		calls[0].1.clone()
	}

	#[test]
	fn string_parameters_are_verbatim() {
		let properties = json!({"text": {"type": "string"}});
		for text in [
			"    return x",
			"\nblank lines kept\n",
			"{\"name\": \"app\"}",
			"12345",
			"null",
			"True",
			"None",
			"\"q\"",
			"",
		] {
			let body = format!("<parameter=text>\n{text}\n</parameter>");
			assert_eq!(edit_arguments(properties.clone(), &body), json!({"text": text}));
		}
	}

	#[test]
	fn other_parameters_follow_their_schema() {
		let properties = json!({
			"count": {"type": "integer"},
			"ratio": {"type": ["number", "string"]},
			"path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
			"mode": {"enum": ["1", "2"]},
			"items": {"type": "array"},
			"flag": {"type": "boolean"},
			"nothing": {"type": "null"},
		});
		let body = "<parameter=count>\n3\n</parameter>\n<parameter=ratio>\n2\n</parameter>\n\
			<parameter=path>\nnull\n</parameter>\n<parameter=mode>\n1\n</parameter>\n\
			<parameter=items>\n[1, 2]\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n\
			<parameter=nothing>\nNone\n</parameter>\n<parameter=undeclared>\ntrue\n</parameter>";
		assert_eq!(
			edit_arguments(properties, body),
			json!({
				"count": 3,
				"ratio": 2,
				"path": null,
				"mode": "1",
				"items": [1, 2],
				"flag": true,
				"nothing": null,
				"undeclared": true
			})
		);
	}

	#[test]
	fn parse_multiple_calls() {
		let input = r#"<tool_call>
<function=foo>
<parameter=a>
1
</parameter>
</function>
</tool_call>middle<tool_call>
<function=bar>
<parameter=b>
"x"
</parameter>
</function>
</tool_call>end"#;

		let (text, calls) = parse(input);
		assert_eq!(text, "middleend");
		assert_eq!(calls.len(), 2);
		assert_eq!(calls[0].0, "foo");
		assert_eq!(calls[0].1["a"], 1);
		assert_eq!(calls[1].0, "bar");
		assert_eq!(calls[1].1["b"], "x");
	}

	#[test]
	fn incremental_across_chunks() {
		let mut p = ResponseParser::for_text_only(Thinking::Disabled, default_schemas());

		let out1 = p.push_text("hello <tool_");
		assert_eq!(out1.content, "hello ");
		assert!(out1.calls.is_empty());

		let mut out2 = p.push_text("call>\n<function=test>\n</function>\n</tool_call>done");
		out2.extend(p.finish());
		assert_eq!(out2.content, "done");
		assert_eq!(out2.calls.len(), 1);
		assert_eq!(out2.calls[0].name, "test");
	}

	#[test]
	fn no_tool_calls() {
		let (text, calls) = parse("Just regular text with no calls");
		assert_eq!(text, "Just regular text with no calls");
		assert!(calls.is_empty());
	}

	#[test]
	fn json_number_parameter() {
		let input = r#"<tool_call>
<function=calculate>
<parameter=x>
42
</parameter>
<parameter=y>
1.25
</parameter>
</function>
</tool_call>"#;

		let (_, calls) = parse(input);
		assert_eq!(calls[0].1["x"], 42);
		assert!((calls[0].1["y"].as_f64().unwrap() - 1.25).abs() < 0.001);
	}
}
