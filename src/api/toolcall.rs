//! Shared tool-call types, JSON Schema argument typing, and wire-format conversions.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
	pub id: String,
	pub name: String,
	pub arguments: Value,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ToolSchema {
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

	pub(crate) fn parameter_schema(&self, name: &str) -> Option<&Value> {
		self.properties.get(name).or(self.additional_properties.as_ref())
	}

	pub(crate) fn is_declared(&self, name: &str) -> bool {
		self.properties.contains_key(name)
	}

	pub(crate) fn is_required(&self, name: &str) -> bool {
		self.required.contains(name)
	}

	/// Lightweight check that all required keys are present and decoded arguments match their
	/// declared schemas. Used to gate splitting an unclosed parameter at an embedded tag.
	pub(crate) fn accepts_arguments(&self, arguments: &Map<String, Value>) -> bool {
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

	pub(crate) fn tool(&self, name: &str) -> Option<&ToolSchema> {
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
pub(crate) fn argument_value(text: &str, schema: Option<&Value>) -> Value {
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
