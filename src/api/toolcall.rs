//! Parser for Qwen's line-delimited `<tool_call>` XML output format.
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
//! Because closing tags must appear on their own line (`</parameter>` alone on a line, and
//! `</function>` on its own line followed by a newline and `</tool_call>`), inline occurrences
//! such as `x = "</tool_call>"` stay part of the parameter value. Common model slips (a missing
//! or misspelled `</parameter>` line) are repaired when unambiguous; unrepairable or unclosed
//! blocks pass through verbatim as text.
//!
//! Incremental-safe: handles tags and UTF-8 characters split arbitrarily across `Event::Text`
//! chunks.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::{Map, Value, json};

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";
const PARAMETER_CLOSE_PREFIX: &str = "</parameter";

const FUNCTION_HEADERS: [&str; 2] = ["\n<function=", "\r\n<function="];
// Longest closing sequence: `</function>\r\n</tool_call>`.
const CALL_END_MAX_LEN: usize = FUNCTION_CLOSE.len() + 2 + TOOL_CALL_CLOSE.len();

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
	pub id: String,
	pub name: String,
	pub arguments: Value,
}

/// Output produced by feeding a chunk to [`ToolCallParser`] or finishing the stream.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParseOutput {
	pub text: String,
	pub calls: Vec<ToolCall>,
}

impl ParseOutput {
	/// Append another chunk's text and completed tool calls onto this output.
	pub fn extend(&mut self, other: Self) {
		self.text.push_str(&other.text);
		self.calls.extend(other.calls);
	}
}

#[derive(Clone, Debug, Default)]
struct ToolSchema {
	properties: Map<String, Value>,
	required: HashSet<String>,
	additional_properties: Option<Value>,
}

impl ToolSchema {
	fn from_parameters(parameters: Option<&Value>) -> Self {
		let Some(params) = parameters else {
			return Self::default();
		};
		let properties = params.get("properties").and_then(Value::as_object).cloned().unwrap_or_default();
		let mut required = HashSet::new();
		collect_required_keys(params, &mut required);
		let additional_properties = params.get("additionalProperties").cloned();
		Self { properties, required, additional_properties }
	}

	fn parameter_schema(&self, name: &str) -> Option<&Value> {
		self.properties.get(name).or(self.additional_properties.as_ref())
	}

	fn is_declared(&self, name: &str) -> bool {
		self.properties.contains_key(name)
	}

	/// Lightweight check that all required keys are present and decoded arguments match their
	/// declared schemas. Used to gate splitting an unclosed parameter at an embedded tag.
	fn accepts_arguments(&self, arguments: &Map<String, Value>) -> bool {
		if !self.required.iter().all(|key| arguments.contains_key(key)) {
			return false;
		}
		arguments.iter().all(|(key, value)| {
			let Some(schema) = self.parameter_schema(key) else {
				return true;
			};
			value_matches_schema(value, schema)
		})
	}
}

fn collect_required_keys(schema: &Value, out: &mut HashSet<String>) {
	if let Some(required) = schema.get("required").and_then(Value::as_array) {
		for key in required.iter().filter_map(Value::as_str) {
			out.insert(key.to_string());
		}
	}
	if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
		for branch in branches {
			collect_required_keys(branch, out);
		}
	}
}

/// Declared schemas of each tool a request offers, by tool name.
#[derive(Clone, Debug, Default)]
pub struct ToolSchemas(HashMap<String, ToolSchema>);

impl ToolSchemas {
	/// Read OpenAI-shaped tool definitions, wrapped in `function` or bare.
	pub fn new(tools: Option<&Value>) -> Self {
		let tools = tools.and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
		Self(
			tools
				.iter()
				.filter_map(|tool| {
					let function = tool.get("function").unwrap_or(tool);
					let name = function.get("name")?.as_str()?.to_string();
					let schema = ToolSchema::from_parameters(function.get("parameters"));
					Some((name, schema))
				})
				.collect(),
		)
	}

	pub fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	fn tool(&self, name: &str) -> Option<&ToolSchema> {
		self.0.get(name)
	}
}

/// Collect every JSON type a parameter schema admits.
fn declared_types<'s>(schema: &'s Value, types: &mut Vec<&'s str>) {
	match schema.get("type") {
		Some(Value::String(t)) => types.push(t),
		Some(Value::Array(several)) => types.extend(several.iter().filter_map(Value::as_str)),
		_ => {
			if let Some(constant) = schema.get("const") {
				types.push(type_name(constant));
			}
			if let Some(values) = schema.get("enum").and_then(Value::as_array) {
				for value in values {
					types.push(type_name(value));
				}
			}
			if schema.get("properties").is_some() {
				types.push("object");
			}
			if schema.get("items").is_some() {
				types.push("array");
			}
		}
	}
	for union in ["anyOf", "oneOf", "allOf"] {
		for member in schema.get(union).and_then(Value::as_array).into_iter().flatten() {
			declared_types(member, types);
		}
	}
}

fn type_name(value: &Value) -> &'static str {
	match value {
		Value::Null => "null",
		Value::Bool(_) => "boolean",
		Value::Number(n) if n.is_f64() => "number",
		Value::Number(_) => "integer",
		Value::String(_) => "string",
		Value::Array(_) => "array",
		Value::Object(_) => "object",
	}
}

fn value_matches_types(value: &Value, types: &[&str]) -> bool {
	let name = type_name(value);
	types.contains(&name) || (name == "integer" && types.contains(&"number"))
}

fn value_matches_schema(value: &Value, schema: &Value) -> bool {
	if schema == &Value::Bool(false) {
		return false;
	}
	if !schema.is_object() {
		return true;
	}
	if let Some(constant) = schema.get("const")
		&& value != constant
	{
		return false;
	}
	if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
		&& !allowed.contains(value)
	{
		return false;
	}
	if let Some(branches) = schema.get("allOf").and_then(Value::as_array)
		&& !branches.iter().all(|b| value_matches_schema(value, b))
	{
		return false;
	}
	for union in ["anyOf", "oneOf"] {
		if let Some(branches) = schema.get(union).and_then(Value::as_array)
			&& !branches.is_empty()
			&& !branches.iter().any(|b| value_matches_schema(value, b))
		{
			return false;
		}
	}
	let mut types = Vec::new();
	declared_types(schema, &mut types);
	types.is_empty() || value_matches_types(value, &types)
}

/// Fallback for Python-cased boolean/None literals (`True`, `False`, `None`) on non-string
/// typed parameters when JSON parsing fails.
fn decode_python_literal(raw: &str, types: &[&str]) -> Option<Value> {
	let trimmed = raw.trim();
	if types.contains(&"boolean") {
		if trimmed.eq_ignore_ascii_case("true") {
			return Some(Value::Bool(true));
		}
		if trimmed.eq_ignore_ascii_case("false") {
			return Some(Value::Bool(false));
		}
	}
	if types.contains(&"null") && trimmed == "None" {
		return Some(Value::Null);
	}
	None
}

/// Type a parameter's raw value text by its schema.
///
/// Text for a string-only parameter is kept verbatim, even when it happens to be valid JSON.
/// Without a declared type, valid JSON wins. For non-string typed parameters, only JSON values
/// (or Python-cased `True`/`False`/`None`) admitted by the schema are decoded.
fn argument_value(text: &str, schema: Option<&Value>) -> Value {
	let verbatim = || Value::String(text.to_string());
	let mut types = Vec::new();
	if let Some(schema) = schema {
		declared_types(schema, &mut types);
	}
	if types.is_empty() {
		return serde_json::from_str(text).unwrap_or_else(|_| verbatim());
	}
	if types.contains(&"string") {
		if types.iter().all(|&t| t == "string") {
			return verbatim();
		}
		return serde_json::from_str::<Value>(text)
			.ok()
			.filter(|v| !v.is_string() && value_matches_types(v, &types))
			.unwrap_or_else(verbatim);
	}
	if let Ok(parsed) = serde_json::from_str::<Value>(text)
		&& value_matches_types(&parsed, &types)
	{
		return parsed;
	}
	decode_python_literal(text, &types).unwrap_or_else(verbatim)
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
	/// Exact checkpoint grammar: each parameter ends at a line that is literally `</parameter>`.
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
	if last.starts_with("</") {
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

		if line == PARAMETER_CLOSE {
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

/// Read the arguments of a single function body, applying SGLang's checkpoint-first repair order:
/// 1. Strict checkpoint grammar.
/// 2. Repair missing/misspelled `</parameter>` without splitting parameter values.
/// 3. If both failed, allow splitting at any declared parameter; or if a required parameter was
///    never opened while an embedded line inside another value would open it, re-read with
///    splitting on those unopened required parameters if the split satisfies the schema.
fn parse_function_arguments(body: &str, schema: Option<&ToolSchema>) -> Option<Value> {
	if body.trim().is_empty() {
		return Some(Value::Object(Map::new()));
	}
	let normalized = body.replace("\r\n", "\n");
	let mut lines: Vec<&str> = normalized.split('\n').collect();
	if lines.last() == Some(&"") {
		lines.pop();
	}

	let is_declared = |key: &str| schema.is_some_and(|s| s.is_declared(key));

	let reading = parse_parameter_lines(&lines, ParseMode::Strict, is_declared)
		.or_else(|| parse_parameter_lines(&lines, ParseMode::Repair, is_declared));

	let Some(parsed) = reading else {
		let split = parse_parameter_lines(&lines, ParseMode::RepairSplit, is_declared)?;
		return Some(Value::Object(decode_arguments(&split.values, schema)));
	};

	if let Some(tool_schema) = schema {
		let unopened: HashSet<&str> =
			parsed.embedded.iter().copied().filter(|k| tool_schema.required.contains(*k)).collect();
		if !unopened.is_empty()
			&& let Some(split) =
				parse_parameter_lines(&lines, ParseMode::RepairSplit, |k| unopened.contains(k))
		{
			let candidate = decode_arguments(&split.values, Some(tool_schema));
			if tool_schema.accepts_arguments(&candidate) {
				return Some(Value::Object(candidate));
			}
		}
	}

	Some(Value::Object(decode_arguments(&parsed.values, schema)))
}

/// Fallback for a `<tool_call>` block holding multiple `<function=...>` sections separated by
/// standalone `</function>` + `<function=NAME>` lines outside parameters.
fn parse_multi_function_block(
	first_name: &str, body: &str, schemas: &ToolSchemas,
) -> Option<Vec<(String, Value)>> {
	let normalized = body.replace("\r\n", "\n");
	let mut lines: Vec<&str> = normalized.split('\n').collect();
	if lines.last() == Some(&"") {
		lines.pop();
	}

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

fn parse_block_calls(
	first_name: &str, body: &str, schemas: &ToolSchemas,
) -> Option<Vec<(String, Value)>> {
	if let Some(args) = parse_function_arguments(body, schemas.tool(first_name)) {
		return Some(vec![(first_name.to_string(), args)]);
	}
	parse_multi_function_block(first_name, body, schemas)
}

#[derive(Debug, Default)]
enum ScanState {
	/// Scanning ordinary text for `<tool_call>\r?\n<function=`.
	#[default]
	Outside,
	/// Collecting the `<function=NAME>` header line until `\n`.
	ReadingName { raw: String, name_start: usize },
	/// Collecting the body until a line-initial `</function>\r?\n</tool_call>`.
	InBody { raw: String, name_range: Range<usize>, body_start: usize, scanned_to: usize },
}

/// Incrementally parses tool calls from streamed text.
///
/// Unrepairable and unclosed blocks come back verbatim as text, as does everything when the
/// request offered no tools.
#[derive(Debug)]
pub struct ToolCallParser {
	schemas: ToolSchemas,
	state: ScanState,
	/// Unprocessed text waiting for more input or the next scan step.
	buf: String,
	/// Whitespace-only text buffered immediately after a valid tool call; dropped if another
	/// valid call or end-of-stream follows, flushed if ordinary text follows.
	after_call: bool,
	held_space: String,
	next_id: u32,
}

impl ToolCallParser {
	pub fn new(schemas: ToolSchemas) -> Self {
		Self {
			schemas,
			state: ScanState::Outside,
			buf: String::new(),
			after_call: false,
			held_space: String::new(),
			next_id: 0,
		}
	}

	/// Feed a streamed text chunk. Returns any safe content text and completed tool calls.
	#[must_use]
	pub fn push(&mut self, chunk: &str) -> ParseOutput {
		if self.schemas.is_empty() {
			return ParseOutput { text: chunk.to_string(), calls: Vec::new() };
		}
		if chunk.is_empty() {
			return ParseOutput::default();
		}
		self.buf.push_str(chunk);
		let mut out = ParseOutput::default();
		self.drain_available(&mut out);
		out
	}

	/// Flush any remaining buffered text at the end of the stream.
	///
	/// Partial opening tags or unclosed `<tool_call>` blocks are returned verbatim as text;
	/// trailing whitespace-only text after a completed call is dropped.
	#[must_use]
	pub fn finish(&mut self) -> ParseOutput {
		if self.schemas.is_empty() {
			return ParseOutput::default();
		}
		let mut out = ParseOutput::default();
		self.drain_available(&mut out);
		let state = std::mem::take(&mut self.state);
		match state {
			ScanState::Outside => {
				let rem = std::mem::take(&mut self.buf);
				if !rem.is_empty() {
					self.emit_text(&rem, &mut out.text);
				}
			}
			ScanState::ReadingName { mut raw, .. } | ScanState::InBody { mut raw, .. } => {
				raw.push_str(&std::mem::take(&mut self.buf));
				self.emit_text(&raw, &mut out.text);
			}
		}
		self.held_space.clear();
		self.after_call = false;
		out
	}

	fn emit_text(&mut self, text: &str, out: &mut String) {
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

	fn drain_available(&mut self, out: &mut ParseOutput) {
		loop {
			match &mut self.state {
				ScanState::Outside => {
					let Some(open_pos) = self.buf.find(TOOL_CALL_OPEN) else {
						let held = partial_open_len(&self.buf);
						let emit_len = self.buf.len() - held;
						if emit_len > 0 {
							let safe: String = self.buf.drain(..emit_len).collect();
							self.emit_text(&safe, &mut out.text);
						}
						return;
					};
					if open_pos > 0 {
						let prefix: String = self.buf.drain(..open_pos).collect();
						self.emit_text(&prefix, &mut out.text);
					}
					let after = &self.buf[TOOL_CALL_OPEN.len()..];
					match match_function_header(after) {
						HeaderMatch::Matched(header_len) => {
							let name_start = TOOL_CALL_OPEN.len() + header_len;
							let raw: String = self.buf.drain(..name_start).collect();
							self.state = ScanState::ReadingName { raw, name_start };
						}
						HeaderMatch::NeedMore => return,
						HeaderMatch::NotHeader => {
							self.buf.drain(..TOOL_CALL_OPEN.len());
							self.emit_text(TOOL_CALL_OPEN, &mut out.text);
						}
					}
				}
				ScanState::ReadingName { raw, name_start } => {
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
						self.state = ScanState::InBody { raw, name_range, body_start, scanned_to: body_start };
					} else {
						let mut raw = std::mem::take(raw);
						let rest = raw.split_off(TOOL_CALL_OPEN.len());
						self.buf.insert_str(0, &rest);
						self.state = ScanState::Outside;
						self.emit_text(TOOL_CALL_OPEN, &mut out.text);
					}
				}
				ScanState::InBody { raw, name_range, body_start, scanned_to } => {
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
					self.state = ScanState::Outside;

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
						None => self.emit_text(&raw, &mut out.text),
					}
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

pub fn tool_calls_to_openai(calls: &[ToolCall]) -> Value {
	let arr: Vec<Value> = calls
		.iter()
		.map(|c| {
			json!({
							"id": c.id,
							"type": "function",
							"function": {
											"name": c.name,
											"arguments": c.arguments.to_string()
							}
			})
		})
		.collect();
	Value::Array(arr)
}

pub fn tool_calls_to_anthropic(calls: &[ToolCall]) -> Vec<Value> {
	calls
		.iter()
		.map(|c| {
			json!({
							"type": "tool_use",
							"id": c.id,
							"name": c.name,
							"input": c.arguments
			})
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	fn default_schemas() -> ToolSchemas {
		ToolSchemas::new(Some(&json!([{"name": "f"}])))
	}

	fn parser() -> ToolCallParser {
		ToolCallParser::new(default_schemas())
	}

	/// Parse `input` whole and in small chunks, requiring identical results at every split size.
	fn parse_with(schemas: &ToolSchemas, input: &str) -> (String, Vec<(String, Value)>) {
		let run = |chunk_chars: usize| {
			let mut p = ToolCallParser::new(schemas.clone());
			let mut total = ParseOutput::default();
			let chars: Vec<char> = input.chars().collect();
			for chunk in chars.chunks(chunk_chars) {
				total.extend(p.push(&chunk.iter().collect::<String>()));
			}
			total.extend(p.finish());
			(total.text, total.calls.into_iter().map(|c| (c.name, c.arguments)).collect::<Vec<_>>())
		};
		let whole = run(usize::MAX);
		for chunk_chars in [1, 2, 3, 7, 13] {
			assert_eq!(run(chunk_chars), whole, "chunks of {chunk_chars}: {input:?}");
		}
		whole
	}

	fn parse(input: &str) -> (String, Vec<(String, Value)>) {
		parse_with(&default_schemas(), input)
	}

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
		let (text, calls) = parse_with(&schemas, &input);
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

		// First parameter missing </parameter>; second is required and closed.
		let one_missing = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_with(&schemas, one_missing);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		// Neither parameter has </parameter>; second is required.
		let both_missing = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n<parameter=content>\nfn main() {}\n</function>\n</tool_call>";
		let (text, calls) = parse_with(&schemas, both_missing);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		// First parameter has a misspelled closing tag before required second parameter.
		let misspelled_before_required = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter1>\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_with(&schemas, misspelled_before_required);
		assert_eq!(text, "");
		assert_eq!(
			calls,
			[("edit".to_string(), json!({"path": "src/main.rs", "content": "fn main() {}"}))]
		);

		// Embedded optional parameter tag inside a closed value does NOT falsely split.
		let embedded_optional = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=content>\nline1\n<parameter=note>\nliteral\n</parameter>\n</function>\n</tool_call>";
		let (text, calls) = parse_with(&schemas, embedded_optional);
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
		let (_, calls) = parse_with(&schemas, input);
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

		// Qwen3.8 separates consecutive tool calls with a newline.
		let (text, calls) = parse(&format!("{}\n{}\n", call("a"), call("b")));
		assert_eq!(text, "");
		assert_eq!(calls, [("a".to_string(), json!({})), ("b".to_string(), json!({}))]);

		// Qwen4 places consecutive tool calls back-to-back.
		let (text, calls) = parse(&format!("{}{}", call("a"), call("b")));
		assert_eq!(text, "");
		assert_eq!(calls, [("a".to_string(), json!({})), ("b".to_string(), json!({}))]);

		// Real text or a fallback malformed block after whitespace keeps the whitespace.
		let (text, calls) = parse(&format!("{}\nDone", call("a")));
		assert_eq!(text, "\nDone");
		assert_eq!(calls, [("a".to_string(), json!({}))]);

		let (text, calls) = parse(&format!("{} <tool_call>\n<function=b>\n", call("a")));
		assert_eq!(text, " <tool_call>\n<function=b>\n");
		assert_eq!(calls, [("a".to_string(), json!({}))]);
	}

	#[test]
	fn non_call_tool_call_tag_streams_immediately() {
		let mut p = parser();
		let out = p.push("Use <tool_call> in prose and keep streaming");
		assert_eq!(out.text, "Use <tool_call> in prose and keep streaming");
		assert!(out.calls.is_empty());
		assert_eq!(p.finish(), ParseOutput::default());
	}

	#[test]
	fn requests_without_tools_get_their_text_untouched() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
		let input = "Format: <tool_call>\n<function=f>\n</function>\n</tool_call> or <tool_";
		let out = p.push(input);
		assert_eq!(out.text, input);
		assert!(out.calls.is_empty());
		assert_eq!(p.finish(), ParseOutput::default());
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
		let (_, calls) = parse_with(&schemas, &input);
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
		let mut p = parser();

		let out1 = p.push("hello <tool_");
		assert_eq!(out1.text, "hello ");
		assert!(out1.calls.is_empty());

		let mut out2 = p.push("call>\n<function=test>\n</function>\n</tool_call>done");
		out2.extend(p.finish());
		assert_eq!(out2.text, "done");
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
