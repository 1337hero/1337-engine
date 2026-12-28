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

/// Incrementally parses tool calls from streamed text.
pub struct ToolCallParser {
	schemas: ToolSchemas,
	buf: String,
	next_id: u32,
	/// Text that is safe to emit as content (before any tool_call start).
	pending_text: String,
	/// Completed tool calls ready to emit.
	pending_calls: Vec<ToolCall>,
	in_tool_call: bool,
}

impl ToolCallParser {
	pub fn new(schemas: ToolSchemas) -> Self {
		Self {
			schemas,
			buf: String::new(),
			next_id: 0,
			pending_text: String::new(),
			pending_calls: Vec::new(),
			in_tool_call: false,
		}
	}

	/// Push new text from the stream. Returns (safe_text, completed_calls).
	/// `last` indicates this is the final chunk (flushes any held-back text).
	pub fn push(&mut self, text: &str, last: bool) -> (String, Vec<ToolCall>) {
		self.buf.push_str(text);
		self.parse_buffer(last);

		let text_out = std::mem::take(&mut self.pending_text);
		let calls_out = std::mem::take(&mut self.pending_calls);
		(text_out, calls_out)
	}

	fn parse_buffer(&mut self, last: bool) {
		loop {
			if !self.in_tool_call {
				if let Some(pos) = self.buf.find("<tool_call>") {
					self.pending_text.push_str(&self.buf[..pos]);
					self.buf.drain(..pos + "<tool_call>".len());
					self.in_tool_call = true;
					continue;
				}
				// Hold back a tail that could be the start of <tool_call>
				let hold = if last { 0 } else { "<tool_call>".len().saturating_sub(1).min(self.buf.len()) };
				let safe = self.buf.len().saturating_sub(hold);
				let mut safe = safe;
				while safe > 0 && !self.buf.is_char_boundary(safe) {
					safe -= 1;
				}
				if safe > 0 {
					self.pending_text.push_str(&self.buf[..safe]);
					self.buf.drain(..safe);
				}
				break;
			} else {
				if let Some(end_pos) = self.buf.find("</tool_call>") {
					let call_text = self.buf[..end_pos].to_string();
					if let Some(call) = self.parse_tool_call(&call_text) {
						self.pending_calls.push(call);
					}
					self.buf.drain(..end_pos + "</tool_call>".len());
					self.in_tool_call = false;
					continue;
				}
				// Not complete yet; if last, discard malformed content
				if last {
					self.buf.clear();
					self.in_tool_call = false;
				}
				break;
			}
		}
	}

	fn parse_tool_call(&mut self, text: &str) -> Option<ToolCall> {
		let func_start = text.find("<function=")?;
		let name_start = func_start + "<function=".len();
		let name_end = text[name_start..].find('>')? + name_start;
		let name = text[name_start..name_end].trim().to_string();

		if name.is_empty() {
			return None;
		}

		let mut arguments = Map::new();
		let func_content_start = name_end + 1;
		let func_end = text[func_content_start..].find("</function>")? + func_content_start;
		let func_body = &text[func_content_start..func_end];

		let mut rest = func_body;
		while let Some(param_start) = rest.find("<parameter=") {
			let after_tag = param_start + "<parameter=".len();
			let Some(name_end_rel) = rest[after_tag..].find('>') else {
				break;
			};
			let param_name = rest[after_tag..after_tag + name_end_rel].trim();

			let value_start = after_tag + name_end_rel + 1;
			let Some(end_tag) = rest[value_start..].find("</parameter>") else {
				break;
			};
			let raw = &rest[value_start..value_start + end_tag];
			let value = argument_value(raw, self.schemas.parameter(&name, param_name));

			arguments.insert(param_name.to_string(), value);
			rest = &rest[value_start + end_tag + "</parameter>".len()..];
		}

		let id = format!("call_{}", self.next_id);
		self.next_id += 1;

		Some(ToolCall { id, name, arguments: Value::Object(arguments) })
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

	#[test]
	fn parse_single_call() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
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
		let mut p = ToolCallParser::new(ToolSchemas::default());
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
		let mut p = ToolCallParser::new(ToolSchemas::default());

		// Split right in the middle of <tool_call>
		// We hold back up to 10 chars to detect partial tags, so "hello <tool_" (12 chars)
		// emits only "he" (12 - 10 = 2).
		let (t1, c1) = p.push("hello <tool_", false);
		assert_eq!(t1, "he");
		assert!(c1.is_empty());

		let (t2, c2) = p.push("call>\n<function=test>\n</function>\n</tool_call>done", true);
		// "llo <tool_call>..." completes the tag, so "llo " goes before it and "done" after.
		assert_eq!(t2, "llo done");
		assert_eq!(c2.len(), 1);
		assert_eq!(c2[0].name, "test");
	}

	#[test]
	fn no_tool_calls() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
		let (text, calls) = p.push("Just regular text with no calls", true);
		assert_eq!(text, "Just regular text with no calls");
		assert!(calls.is_empty());
	}

	#[test]
	fn json_number_parameter() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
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

	#[test]
	fn malformed_incomplete() {
		let mut p = ToolCallParser::new(ToolSchemas::default());
		// Incomplete tool call at end, no closing tag
		let (text, calls) = p.push("text<tool_call><function=bad>", true);
		assert_eq!(text, "text");
		assert!(calls.is_empty()); // Malformed is discarded
	}
}
