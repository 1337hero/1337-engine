//! Parser for the model's `<tool_call>` output format.
//!
//! Format:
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
//! Incremental-safe: handles tags split across Event::Text chunks.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

#[derive(Debug, Clone)]
pub struct ToolCall {
	pub id: String,
	pub name: String,
	pub arguments: Value,
}

/// Declared parameters of each tool a request offers, by tool name.
#[derive(Clone, Debug, Default)]
pub struct ToolSchemas(HashMap<String, Value>);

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
					let parameters = function.pointer("/parameters/properties").cloned().unwrap_or_default();
					Some((name, parameters))
				})
				.collect(),
		)
	}

	pub fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	fn parameter(&self, tool: &str, parameter: &str) -> Option<&Value> {
		self.0.get(tool)?.get(parameter)
	}
}

/// Collect every JSON type a parameter schema admits.
fn declared_types<'s>(schema: &'s Value, types: &mut Vec<&'s str>) {
	match schema.get("type") {
		Some(Value::String(t)) => types.push(t),
		Some(Value::Array(several)) => types.extend(several.iter().filter_map(Value::as_str)),
		_ => {
			let values = schema.get("enum").and_then(Value::as_array);
			for value in values.into_iter().flatten() {
				types.push(type_name(value));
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

/// Type a parameter's raw text by its schema. Text for a string parameter is kept verbatim, even
/// when it happens to be valid JSON; without a declared type, valid JSON wins.
fn argument_value(raw: &str, schema: Option<&Value>) -> Value {
	let text = strip_edge_newlines(raw);
	let verbatim = || Value::String(text.to_string());
	let parsed: Option<Value> = serde_json::from_str(text).ok();

	let mut types = Vec::new();
	if let Some(schema) = schema {
		declared_types(schema, &mut types);
	}
	if !types.contains(&"string") {
		return parsed.unwrap_or_else(verbatim);
	}
	let declared = |v: &Value| {
		let name = type_name(v);
		types.contains(&name) || (name == "integer" && types.contains(&"number"))
	};
	parsed.filter(|v| !v.is_string() && declared(v)).unwrap_or_else(verbatim)
}

/// Drop the one newline the call format puts on each side of a value; the rest belongs to it.
fn strip_edge_newlines(raw: &str) -> &str {
	let text = raw.strip_prefix("\r\n").or_else(|| raw.strip_prefix('\n')).unwrap_or(raw);
	text.strip_suffix("\r\n").or_else(|| text.strip_suffix('\n')).unwrap_or(text)
}

/// Tags around a run of calls. The model sometimes leaves out the outer `<tool_call>`.
struct BlockTags {
	open: &'static str,
	close: &'static str,
}

const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

const TOOL_CALL: BlockTags = BlockTags { open: "<tool_call>", close: "</tool_call>" };
const BARE_FUNCTION: BlockTags = BlockTags { open: FUNCTION_OPEN, close: FUNCTION_CLOSE };

/// Position and tags of the first block opened in `text`.
fn first_block(text: &str) -> Option<(usize, BlockTags)> {
	[TOOL_CALL, BARE_FUNCTION]
		.into_iter()
		.filter_map(|tags| Some((text.find(tags.open)?, tags)))
		.min_by_key(|&(start, _)| start)
}

/// Length of the tail of `text` that could be the start of an opening tag.
fn partial_open_len(text: &str) -> usize {
	text
		.rfind('<')
		.map(|at| &text[at..])
		.filter(|tail| [TOOL_CALL, BARE_FUNCTION].iter().any(|tags| tags.open.starts_with(tail)))
		.map_or(0, str::len)
}

/// Split `<tag=NAME>rest` into its name and the rest.
fn named_tag<'t>(text: &'t str, open: &str) -> Option<(&'t str, &'t str)> {
	let (name, rest) = text.strip_prefix(open)?.split_once('>')?;
	let name = name.trim();
	(!name.is_empty() && !name.contains('<')).then_some((name, rest))
}

/// Parse a block that holds complete calls and nothing else. A partly readable block yields
/// `None`: running a call that lost some of its arguments is worse than running none.
fn parse_functions(block: &str, schemas: &ToolSchemas) -> Option<Vec<(String, Value)>> {
	let mut functions = Vec::new();
	let mut rest = block.trim();
	while !rest.is_empty() {
		let (name, mut body) = named_tag(rest, FUNCTION_OPEN)?;
		let mut arguments = Map::new();
		loop {
			body = body.trim_start();
			if let Some(after) = body.strip_prefix(FUNCTION_CLOSE) {
				rest = after.trim_start();
				break;
			}
			let (parameter, value) = named_tag(body, PARAMETER_OPEN)?;
			let (raw, after) = value.split_once(PARAMETER_CLOSE)?;
			arguments.insert(parameter.to_string(), argument_value(raw, schemas.parameter(name, parameter)));
			body = after;
		}
		functions.push((name.to_string(), Value::Object(arguments)));
	}
	(!functions.is_empty()).then_some(functions)
}

/// Incrementally parses tool calls from streamed text. Malformed and unclosed blocks come back
/// verbatim as text, as does everything when the request offered no tools.
pub struct ToolCallParser {
	schemas: ToolSchemas,
	/// Text not yet returned: an open block, or a tail that may be the start of one.
	buf: String,
	next_id: u32,
}

impl ToolCallParser {
	pub fn new(schemas: ToolSchemas) -> Self {
		Self { schemas, buf: String::new(), next_id: 0 }
	}

	/// Push new text from the stream. Returns (safe_text, completed_calls).
	/// `last` indicates this is the final chunk (flushes any held-back text).
	pub fn push(&mut self, chunk: &str, last: bool) -> (String, Vec<ToolCall>) {
		if self.schemas.is_empty() {
			return (chunk.to_string(), Vec::new());
		}
		self.buf.push_str(chunk);
		let (mut text, mut calls) = (String::new(), Vec::new());

		while let Some((start, tags)) = first_block(&self.buf) {
			text.extend(self.buf.drain(..start));
			let Some(close) = self.buf.find(tags.close) else {
				if last {
					text.push_str(&std::mem::take(&mut self.buf));
				}
				return (text, calls);
			};
			let block: String = self.buf.drain(..close + tags.close.len()).collect();
			let functions = block
				.strip_prefix(TOOL_CALL.open)
				.map_or(Some(block.as_str()), |inner| inner.strip_suffix(TOOL_CALL.close))
				.and_then(|functions| parse_functions(functions, &self.schemas));
			match functions {
				Some(functions) => {
					calls.extend(functions.into_iter().map(|(name, arguments)| self.call(name, arguments)));
				}
				None => text.push_str(&block),
			}
		}

		let held = if last { 0 } else { partial_open_len(&self.buf) };
		text.extend(self.buf.drain(..self.buf.len() - held));
		(text, calls)
	}

	fn call(&mut self, name: String, arguments: Value) -> ToolCall {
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

	fn parser() -> ToolCallParser {
		ToolCallParser::new(ToolSchemas::new(Some(&json!([{"name": "f"}]))))
	}

	/// Parse `input` whole and in small chunks, requiring the same result every time.
	fn parse(input: &str) -> (String, Vec<(String, Value)>) {
		let run = |chunk_chars: usize| {
			let mut p = parser();
			let (mut text, mut calls) = (String::new(), Vec::new());
			let chars: Vec<char> = input.chars().collect();
			for chunk in chars.chunks(chunk_chars) {
				let (t, c) = p.push(&chunk.iter().collect::<String>(), false);
				text.push_str(&t);
				calls.extend(c);
			}
			let (t, c) = p.push("", true);
			text.push_str(&t);
			calls.extend(c);
			(text, calls.into_iter().map(|c| (c.name, c.arguments)).collect::<Vec<_>>())
		};
		let whole = run(usize::MAX);
		for chunk_chars in [1, 3, 7] {
			assert_eq!(run(chunk_chars), whole, "chunks of {chunk_chars}: {input}");
		}
		whole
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
		] {
			let input = format!("é before {block} after");
			assert_eq!(parse(&input), (input.clone(), vec![]));
		}
	}

	#[test]
	fn unclosed_blocks_pass_through_verbatim() {
		for input in [
			"text <tool_call>",
			"text <tool_call>\n<function=f>\n<parameter=a>\nhalf a val",
			"text <function=f><parameter=a>1</parameter>",
			"text <tool_",
			"a < b",
		] {
			assert_eq!(parse(input), (input.to_string(), vec![]));
		}
	}

	#[test]
	fn a_malformed_block_leaves_its_neighbours_intact() {
		let good = |name: &str| format!("<tool_call><function={name}></function></tool_call>");
		let bad = "<tool_call>oops</tool_call>";
		let (text, calls) = parse(&format!("{}{bad}{}", good("f"), good("g")));
		assert_eq!(text, bad);
		assert_eq!(calls, [("f".to_string(), json!({})), ("g".to_string(), json!({}))]);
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
	fn a_function_outside_tool_call_tags_is_still_a_call() {
		let (text, calls) = parse("Sure. <function=f><parameter=a>1</parameter></function> ok");
		assert_eq!(text, "Sure.  ok");
		assert_eq!(calls, [("f".to_string(), json!({"a": 1}))]);
	}

	#[test]
	fn a_value_may_contain_the_function_closing_tag() {
		let (text, calls) =
			parse("<tool_call><function=f><parameter=a>x</function>y</parameter></function></tool_call>");
		assert_eq!(text, "");
		assert_eq!(calls, [("f".to_string(), json!({"a": "x</function>y"}))]);
	}

	#[test]
	fn requests_without_tools_get_their_text_untouched() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
		let input = "Format: <tool_call><function=f></function></tool_call> or <tool_";
		let (text, calls) = p.push(input, false);
		assert_eq!(text, input);
		assert!(calls.is_empty());
	}

	#[test]
	fn parse_single_call() {
		let mut p = parser();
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

		let (text, calls) = p.push(input, true);
		assert_eq!(text, "Sure! ");
		assert_eq!(calls.len(), 1);
		assert_eq!(calls[0].name, "get_weather");
		assert_eq!(calls[0].arguments["location"], "San Francisco");
		assert_eq!(calls[0].arguments["unit"], "celsius");
	}

	fn edit_arguments(properties: Value, body: &str) -> Value {
		let tools = json!([{"type": "function", "function": {
			"name": "edit", "parameters": {"type": "object", "properties": properties}
		}}]);
		let mut p = ToolCallParser::new(ToolSchemas::new(Some(&tools)));
		let (_, calls) =
			p.push(&format!("<tool_call>\n<function=edit>\n{body}\n</function>\n</tool_call>"), true);
		calls[0].arguments.clone()
	}

	#[test]
	fn string_parameters_are_verbatim() {
		let properties = json!({"text": {"type": "string"}});
		for text in
			["    return x", "\nblank lines kept\n", "{\"name\": \"app\"}", "12345", "null", "\"q\"", ""]
		{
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
		});
		let body = "<parameter=count>\n3\n</parameter>\n<parameter=ratio>\n2\n</parameter>\n\
			<parameter=path>\nnull\n</parameter>\n<parameter=mode>\n1\n</parameter>\n\
			<parameter=items>\n[1, 2]\n</parameter>\n<parameter=undeclared>\ntrue\n</parameter>";
		assert_eq!(
			edit_arguments(properties, body),
			json!({"count": 3, "ratio": 2, "path": null, "mode": "1", "items": [1, 2], "undeclared": true})
		);
	}

	#[test]
	fn parse_multiple_calls() {
		let mut p = parser();
		let input = r#"<tool_call>
<function=foo>
<parameter=a>1</parameter>
</function>
</tool_call>middle<tool_call>
<function=bar>
<parameter=b>"x"</parameter>
</function>
</tool_call>end"#;

		let (text, calls) = p.push(input, true);
		assert_eq!(text, "middleend");
		assert_eq!(calls.len(), 2);
		assert_eq!(calls[0].name, "foo");
		assert_eq!(calls[0].arguments["a"], 1);
		assert_eq!(calls[1].name, "bar");
		assert_eq!(calls[1].arguments["b"], "x");
	}

	#[test]
	fn incremental_across_chunks() {
		let mut p = parser();

		let (t1, c1) = p.push("hello <tool_", false);
		assert_eq!(t1, "hello ");
		assert!(c1.is_empty());

		let (t2, c2) = p.push("call>\n<function=test>\n</function>\n</tool_call>done", true);
		assert_eq!(t2, "done");
		assert_eq!(c2.len(), 1);
		assert_eq!(c2[0].name, "test");
	}

	#[test]
	fn no_tool_calls() {
		let mut p = parser();
		let (text, calls) = p.push("Just regular text with no calls", true);
		assert_eq!(text, "Just regular text with no calls");
		assert!(calls.is_empty());
	}

	#[test]
	fn json_number_parameter() {
		let mut p = parser();
		let input = r#"<tool_call>
<function=calculate>
<parameter=x>42</parameter>
<parameter=y>1.25</parameter>
</function>
</tool_call>"#;

		let (_, calls) = p.push(input, true);
		assert_eq!(calls[0].arguments["x"], 42);
		assert!((calls[0].arguments["y"].as_f64().unwrap() - 1.25).abs() < 0.001);
	}
}
