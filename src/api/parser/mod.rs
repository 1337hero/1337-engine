//! Unified stateful response parser splitting reasoning, content, and atomic tool calls.

mod qwen_xml;

use crate::chat::ChatProtocol;
use crate::sched::Event;
use crate::tokenizer::Tokenizer;

use super::internal::Thinking;
use super::toolcall::{ToolCall, ToolSchemas};
use qwen_xml::QwenXmlParser;

/// Output produced by feeding a text chunk, special token, or finishing the response stream.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ResponseDelta {
	pub reasoning: String,
	pub content: String,
	pub calls: Vec<ToolCall>,
}

impl ResponseDelta {
	/// Append another delta's reasoning, content, and completed tool calls onto this one.
	pub fn extend(&mut self, other: Self) {
		self.reasoning.push_str(&other.reasoning);
		self.content.push_str(&other.content);
		self.calls.extend(other.calls);
	}
}

#[derive(Debug)]
enum ParserKind {
	QwenXml(QwenXmlParser),
}

/// Stateful per-request response parser dispatched by [`ChatProtocol`].
#[derive(Debug)]
pub struct ResponseParser {
	kind: ParserKind,
}

impl ResponseParser {
	/// Construct a response parser for `protocol`, resolving control-token IDs from `tok`.
	pub fn new(
		protocol: ChatProtocol, tok: &Tokenizer, thinking: Thinking, tools: ToolSchemas,
	) -> Self {
		let kind = match protocol {
			ChatProtocol::Qwen4 | ChatProtocol::Qwen38 => {
				ParserKind::QwenXml(QwenXmlParser::new(tok, thinking, tools))
			}
		};
		Self { kind }
	}

	/// Construct a text-only Qwen XML parser without resolved control-token IDs.
	#[allow(dead_code)]
	pub fn for_text_only(thinking: Thinking, tools: ToolSchemas) -> Self {
		Self { kind: ParserKind::QwenXml(QwenXmlParser::text_only(thinking, tools)) }
	}

	/// Feed ordinary decoded text.
	#[must_use]
	pub fn push_text(&mut self, chunk: &str) -> ResponseDelta {
		match &mut self.kind {
			ParserKind::QwenXml(parser) => parser.push_text(chunk),
		}
	}

	/// Feed a single special/protocol token emitted by the model.
	#[must_use]
	pub fn push_special(&mut self, id: u32, text: &str) -> ResponseDelta {
		match &mut self.kind {
			ParserKind::QwenXml(parser) => parser.push_special(id, text),
		}
	}

	/// Feed a scheduler event if it carries model output (`Text` or `Special`).
	/// Returns `None` for non-output events (`Logprobs`, `Done`, `Error`).
	#[must_use]
	pub fn push_event(&mut self, event: &Event) -> Option<ResponseDelta> {
		match event {
			Event::Text(text) => Some(self.push_text(text)),
			Event::Special { id, text } => Some(self.push_special(*id, text)),
			Event::Logprobs(_) | Event::Done(_) | Event::Error(_) => None,
		}
	}

	/// Flush any remaining buffered text or unclosed blocks at end of stream.
	#[must_use]
	pub fn finish(&mut self) -> ResponseDelta {
		match &mut self.kind {
			ParserKind::QwenXml(parser) => parser.finish(),
		}
	}
}
