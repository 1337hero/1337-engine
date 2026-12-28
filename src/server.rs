//! Multi-protocol HTTP front end: OpenAI, Anthropic, llama-native APIs.
//! One thread per connection; generation itself happens on the driver thread.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::api;
use crate::api::internal::GenRequest;
use crate::api::parser::ResponseParser;
use crate::chat::ChatTemplate;
use crate::sampler::SampleParams;
use crate::sched::{CancelFlag, Error, Event, Job, JobSender};
use crate::tokenizer::Tokenizer;

/// Room for a full context of text plus JSON escaping and tool schemas.
const MAX_BODY_BYTES: u64 = 64 << 20;
/// Request line and headers together.
const MAX_HEAD_BYTES: u64 = 64 << 10;
/// How often a waiting request checks that its client is still connected.
const HANGUP_CHECK_INTERVAL: Duration = Duration::from_millis(250);

pub struct Shared {
	pub model: String,
	pub tok: Tokenizer,
	pub template: ChatTemplate,
	/// Template variables applied unless the request overrides them (e.g. enable_thinking).
	pub default_kwargs: Map<String, Value>,
	pub defaults: SampleParams,
	pub jobs: JobSender,
	/// Number of slots (for /props, /slots).
	pub n_slots: usize,
	/// Context size (for /props).
	pub ctx_size: usize,
}

pub fn serve(listener: TcpListener, shared: Arc<Shared>) {
	for conn in listener.incoming().flatten() {
		let shared = shared.clone();
		std::thread::spawn(move || {
			let _ = handle(conn, &shared);
		});
	}
}

fn respond_cors(conn: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
	let body = body.to_string();
	let phrase = reason(status);
	write!(
		conn,
		"HTTP/1.1 {status} {phrase}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n{body}"
	)
}

fn respond_options(conn: &mut TcpStream) -> std::io::Result<()> {
	write!(
		conn,
		"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS, DELETE\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Max-Age: 86400\r\nConnection: close\r\n\r\n"
	)
}

struct Request {
	method: String,
	path: String,
	body: Vec<u8>,
}

enum RequestError {
	/// The connection failed; there is nobody to answer.
	Io(std::io::Error),
	/// The request itself is refused.
	Refused(Error),
}

impl From<std::io::Error> for RequestError {
	fn from(err: std::io::Error) -> Self {
		Self::Io(err)
	}
}

fn parse_request(conn: &TcpStream) -> Result<Request, RequestError> {
	let refuse = |message: String| RequestError::Refused(message.into());
	let mut reader = BufReader::new(conn).take(MAX_HEAD_BYTES);
	let mut line = String::new();
	reader.read_line(&mut line)?;
	let mut parts = line.split_whitespace();
	let method = parts.next().unwrap_or("").to_string();
	let full_path = parts.next().unwrap_or("").to_string();
	let path = full_path.split('?').next().unwrap_or("").to_string();

	let mut len = 0u64;
	loop {
		let mut h = String::new();
		if reader.read_line(&mut h)? == 0 || h.trim().is_empty() {
			break;
		}
		if let Some((k, v)) = h.split_once(':')
			&& k.eq_ignore_ascii_case("content-length")
		{
			len = v.trim().parse().map_err(|_| refuse(format!("invalid Content-Length: {}", v.trim())))?;
		}
		// Accept and ignore Authorization, anthropic-version, x-api-key headers
	}
	if reader.limit() == 0 {
		return Err(refuse(format!("request headers are longer than {MAX_HEAD_BYTES} bytes")));
	}
	if len > MAX_BODY_BYTES {
		return Err(RequestError::Refused(Error::BodyTooLarge { got: len, max: MAX_BODY_BYTES }));
	}

	// Grows with the bytes that arrive, not with the length the client claims.
	let mut body = Vec::new();
	reader.set_limit(len);
	reader.read_to_end(&mut body)?;
	if (body.len() as u64) < len {
		return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
	}

	Ok(Request { method, path, body })
}

/// Answer a request whose body was not read. Closing with unread bytes resets the connection and
/// can lose the answer, so the client gets a moment to finish sending first.
fn refuse(mut conn: TcpStream, err: Error) -> std::io::Result<()> {
	respond_error(&mut conn, err)?;
	conn.shutdown(Shutdown::Write)?;
	conn.set_read_timeout(Some(Duration::from_secs(1)))?;
	std::io::copy(&mut conn.take(MAX_BODY_BYTES), &mut std::io::sink())?;
	Ok(())
}

/// Events of one submitted job. Iteration ends early when the client hangs up, and dropping
/// this cancels the job, so a handler that returns for any reason stops its generation.
struct JobEvents {
	rx: Receiver<Event>,
	conn: TcpStream,
	cancel: CancelFlag,
	next_check: Instant,
}

impl Iterator for JobEvents {
	type Item = Event;

	fn next(&mut self) -> Option<Event> {
		loop {
			let now = Instant::now();
			if now >= self.next_check {
				if hung_up(&self.conn) {
					return None;
				}
				self.next_check = now + HANGUP_CHECK_INTERVAL;
			}
			match self.rx.recv_timeout(self.next_check - now) {
				Ok(event) => return Some(event),
				Err(RecvTimeoutError::Timeout) => {}
				Err(RecvTimeoutError::Disconnected) => return None,
			}
		}
	}
}

impl Drop for JobEvents {
	fn drop(&mut self) {
		self.cancel.cancel();
	}
}

/// Whether the client closed its side. Bytes past the request body are discarded: every response
/// closes the connection, so nothing after the first request is served.
fn hung_up(mut conn: &TcpStream) -> bool {
	if conn.set_nonblocking(true).is_err() {
		return true;
	}
	let closed = match conn.read(&mut [0u8; 512]) {
		Ok(n) => n == 0,
		Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
	};
	// Response writes share this socket and expect it to block.
	conn.set_nonblocking(false).is_err() || closed
}

/// Queue a parsed request for generation.
fn submit(conn: &TcpStream, sh: &Shared, gen_req: &GenRequest) -> Result<JobEvents, Error> {
	let prompt = gen_req.prompt.to_ids(&sh.tok);
	sh.tok.validate_ids(&prompt)?;
	// Fails only when the process is out of descriptors, which passes like any other shortage.
	let conn = conn.try_clone().map_err(|_| Error::AtCapacity)?;
	let (tx, rx) = channel();
	let cancel = sh.jobs.send(Job {
		prompt,
		max_tokens: gen_req.max_tokens,
		sampling: gen_req.sampling.clone(),
		stop: gen_req.stop.clone(),
		logprobs: gen_req.logprobs,
		tx,
	})?;
	Ok(JobEvents { rx, conn, cancel, next_check: Instant::now() + HANGUP_CHECK_INTERVAL })
}

fn handle(mut conn: TcpStream, sh: &Shared) -> std::io::Result<()> {
	conn.set_nodelay(true)?;
	let req = match parse_request(&conn) {
		Ok(req) => req,
		Err(RequestError::Io(err)) => return Err(err),
		Err(RequestError::Refused(err)) => return refuse(conn, err),
	};

	if req.method == "OPTIONS" {
		return respond_options(&mut conn);
	}

	match (req.method.as_str(), req.path.as_str()) {
		("GET", "/health" | "/v1/health") => respond_cors(&mut conn, 200, &api::llama_native::health()),

		("GET", "/v1/models" | "/models") => respond_cors(
			&mut conn,
			200,
			&json!({
							"object": "list",
							"data": [{
											"id": sh.model,
											"object": "model",
											"owned_by": "local"
							}]
			}),
		),

		("POST", "/v1/chat/completions" | "/chat/completions") => {
			handle_chat_completions(conn, sh, &req.body)
		}

		("POST", "/v1/completions" | "/completions") => handle_completions(conn, sh, &req.body),

		("POST", "/v1/responses") => handle_responses(conn, sh, &req.body),

		("POST", "/v1/messages") => handle_anthropic_messages(conn, sh, &req.body),

		("POST", "/v1/messages/count_tokens") => handle_anthropic_count_tokens(&mut conn, sh, &req.body),

		("POST", "/completion") => handle_llama_completion(conn, sh, &req.body),

		("POST", "/tokenize") => match serde_json::from_slice::<Value>(&req.body) {
			Ok(r) => respond_cors(&mut conn, 200, &api::llama_native::tokenize(&r, &sh.tok)),
			Err(e) => respond_error(&mut conn, format!("invalid JSON: {e}").into()),
		},

		("POST", "/detokenize") => match serde_json::from_slice::<Value>(&req.body) {
			Ok(r) => respond_cors(&mut conn, 200, &api::llama_native::detokenize(&r, &sh.tok)),
			Err(e) => respond_error(&mut conn, format!("invalid JSON: {e}").into()),
		},

		("POST", "/apply-template") => match serde_json::from_slice::<Value>(&req.body) {
			Ok(r) => match api::llama_native::apply_template(&r, &sh.template, &sh.default_kwargs) {
				Ok(v) => respond_cors(&mut conn, 200, &v),
				Err(e) => respond_error(&mut conn, e.into()),
			},
			Err(e) => respond_error(&mut conn, format!("invalid JSON: {e}").into()),
		},

		("GET", "/props") => respond_cors(
			&mut conn,
			200,
			&api::llama_native::props(&sh.model, &sh.defaults, sh.n_slots, sh.ctx_size),
		),

		("GET", "/slots") => respond_cors(&mut conn, 200, &api::llama_native::slots(sh.n_slots)),

		("POST", p) if p.starts_with("/v1/images") => respond_cors(
			&mut conn,
			501,
			&json!({
							"error": {
											"message": "Image generation is not supported by this model",
											"type": "invalid_request_error",
											"code": "model_not_supported"
							}
			}),
		),

		_ => respond_cors(
			&mut conn,
			404,
			&api::internal::openai_error_body(&Error::Invalid { param: None, message: "not found".into() }),
		),
	}
}

fn reason(code: u16) -> &'static str {
	match code {
		200 => "OK",
		400 => "Bad Request",
		404 => "Not Found",
		413 => "Content Too Large",
		429 => "Too Many Requests",
		500 => "Internal Server Error",
		501 => "Not Implemented",
		503 => "Service Unavailable",
		_ => unreachable!("no reason phrase for status {code}"),
	}
}

fn respond_error(conn: &mut TcpStream, err: Error) -> std::io::Result<()> {
	respond_cors(conn, err.status(), &api::internal::openai_error_body(&err))
}

fn respond_anthropic_error(conn: &mut TcpStream, err: Error) -> std::io::Result<()> {
	respond_cors(conn, err.status(), &api::internal::anthropic_error_body(&err))
}

fn handle_chat_completions(mut conn: TcpStream, sh: &Shared, body: &[u8]) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_error(&mut conn, format!("invalid JSON: {e}").into());
		}
	};

	if has_image_content(&req, "messages") {
		return respond_error(
			&mut conn,
			Error::Unsupported {
				param: "messages",
				message: "image input is not supported; this model is text-only".into(),
			},
		);
	}

	let gen_req = match api::openai_chat::parse_request(
		&req,
		&sh.template,
		&sh.tok,
		&sh.default_kwargs,
		&sh.defaults,
	) {
		Ok(r) => r,
		Err(e) => return respond_error(&mut conn, e),
	};

	let events = match submit(&conn, sh, &gen_req) {
		Ok(events) => events,
		Err(e) => return respond_error(&mut conn, e),
	};

	let parser = ResponseParser::new(sh.template.protocol(), &sh.tok, gen_req.thinking, gen_req.tools);
	if gen_req.stream {
		api::openai_chat::handle_stream(
			conn,
			events,
			&sh.model,
			parser,
			gen_req.stream_include_usage,
			gen_req.logprobs.map(|_| &sh.tok),
		)
	} else {
		match api::openai_chat::handle_sync(events, &sh.model, parser, gen_req.logprobs.map(|_| &sh.tok))
		{
			Ok(resp) => respond_cors(&mut conn, 200, &resp),
			Err(e) => respond_error(&mut conn, e),
		}
	}
}

fn handle_completions(mut conn: TcpStream, sh: &Shared, body: &[u8]) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_error(&mut conn, format!("invalid JSON: {e}").into());
		}
	};

	let gen_req = match api::openai_completions::parse_request(&req, &sh.tok, &sh.defaults) {
		Ok(r) => r,
		Err(e) => return respond_error(&mut conn, e),
	};

	let echo_prefix = if gen_req.echo { gen_req.prompt.to_text(&sh.tok) } else { String::new() };
	let events = match submit(&conn, sh, &gen_req) {
		Ok(events) => events,
		Err(e) => return respond_error(&mut conn, e),
	};

	let logprobs = gen_req.logprobs.map(|_| &sh.tok);
	if gen_req.stream {
		api::openai_completions::handle_stream(conn, events, &sh.model, &echo_prefix, logprobs)
	} else {
		match api::openai_completions::handle_sync(events, &sh.model, &echo_prefix, logprobs) {
			Ok(resp) => respond_cors(&mut conn, 200, &resp),
			Err(e) => respond_error(&mut conn, e),
		}
	}
}

fn handle_responses(mut conn: TcpStream, sh: &Shared, body: &[u8]) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_error(&mut conn, format!("invalid JSON: {e}").into());
		}
	};

	if has_image_in_responses_input(&req) {
		return respond_error(
			&mut conn,
			Error::Unsupported {
				param: "input",
				message: "image input is not supported; this model is text-only".into(),
			},
		);
	}

	let gen_req = match api::openai_responses::parse_request(
		&req,
		&sh.template,
		&sh.tok,
		&sh.default_kwargs,
		&sh.defaults,
	) {
		Ok(r) => r,
		Err(e) => return respond_error(&mut conn, e),
	};

	let events = match submit(&conn, sh, &gen_req) {
		Ok(events) => events,
		Err(e) => return respond_error(&mut conn, e),
	};

	let parser = ResponseParser::new(sh.template.protocol(), &sh.tok, gen_req.thinking, gen_req.tools);
	if gen_req.stream {
		api::openai_responses::handle_stream(conn, events, &sh.model, parser)
	} else {
		match api::openai_responses::handle_sync(events, &sh.model, parser) {
			Ok(resp) => respond_cors(&mut conn, 200, &resp),
			Err(e) => respond_error(&mut conn, e),
		}
	}
}

fn handle_anthropic_messages(mut conn: TcpStream, sh: &Shared, body: &[u8]) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_anthropic_error(&mut conn, format!("invalid JSON: {e}").into());
		}
	};

	if has_anthropic_image_content(&req) {
		return respond_anthropic_error(
			&mut conn,
			Error::Unsupported {
				param: "messages",
				message: "image input is not supported; this model is text-only".into(),
			},
		);
	}

	let gen_req = match api::anthropic::parse_request(
		&req,
		&sh.template,
		&sh.tok,
		&sh.default_kwargs,
		&sh.defaults,
	) {
		Ok(r) => r,
		Err(e) => return respond_anthropic_error(&mut conn, e),
	};

	let events = match submit(&conn, sh, &gen_req) {
		Ok(events) => events,
		Err(e) => return respond_anthropic_error(&mut conn, e),
	};

	let parser = ResponseParser::new(sh.template.protocol(), &sh.tok, gen_req.thinking, gen_req.tools);
	if gen_req.stream {
		api::anthropic::handle_stream(conn, events, &sh.model, parser)
	} else {
		match api::anthropic::handle_sync(events, &sh.model, parser) {
			Ok(resp) => respond_cors(&mut conn, 200, &resp),
			Err(e) => respond_anthropic_error(&mut conn, e),
		}
	}
}

fn handle_anthropic_count_tokens(
	conn: &mut TcpStream, sh: &Shared, body: &[u8],
) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_anthropic_error(conn, format!("invalid JSON: {e}").into());
		}
	};

	match api::anthropic::count_tokens(&req, &sh.template, &sh.tok, &sh.default_kwargs) {
		Ok(v) => respond_cors(conn, 200, &v),
		Err(e) => respond_anthropic_error(conn, e),
	}
}

fn handle_llama_completion(mut conn: TcpStream, sh: &Shared, body: &[u8]) -> std::io::Result<()> {
	let req: Value = match serde_json::from_slice(body) {
		Ok(r) => r,
		Err(e) => {
			return respond_error(&mut conn, format!("invalid JSON: {e}").into());
		}
	};

	let gen_req = match api::llama_native::parse_completion_request(&req, &sh.tok, &sh.defaults) {
		Ok(r) => r,
		Err(e) => return respond_error(&mut conn, e),
	};

	let events = match submit(&conn, sh, &gen_req) {
		Ok(events) => events,
		Err(e) => return respond_error(&mut conn, e),
	};

	if gen_req.stream {
		api::llama_native::handle_completion_stream(
			conn,
			events,
			&sh.model,
			gen_req.return_tokens,
			gen_req.logprobs.is_some(),
			&sh.tok,
		)
	} else {
		match api::llama_native::handle_completion_sync(
			events,
			&sh.model,
			gen_req.return_tokens,
			gen_req.logprobs.is_some(),
			&sh.tok,
		) {
			Ok(resp) => respond_cors(&mut conn, 200, &resp),
			Err(e) => respond_error(&mut conn, e),
		}
	}
}

fn has_image_content(req: &Value, key: &str) -> bool {
	if let Some(Value::Array(msgs)) = req.get(key) {
		for msg in msgs {
			if let Some(Value::Array(content)) = msg.get("content") {
				for part in content {
					if part.get("type").and_then(Value::as_str) == Some("image_url") {
						return true;
					}
				}
			}
		}
	}
	false
}

fn has_image_in_responses_input(req: &Value) -> bool {
	if let Some(Value::Array(items)) = req.get("input") {
		for item in items {
			if item.get("type").and_then(Value::as_str) == Some("input_image") {
				return true;
			}
			if let Some(Value::Array(content)) = item.get("content") {
				for part in content {
					if part.get("type").and_then(Value::as_str) == Some("input_image") {
						return true;
					}
				}
			}
		}
	}
	false
}

fn has_anthropic_image_content(req: &Value) -> bool {
	if let Some(Value::Array(msgs)) = req.get("messages") {
		for msg in msgs {
			if let Some(Value::Array(content)) = msg.get("content") {
				for block in content {
					if block.get("type").and_then(Value::as_str) == Some("image") {
						return true;
					}
				}
			}
		}
	}
	false
}
