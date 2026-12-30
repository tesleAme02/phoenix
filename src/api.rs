//! The server that programs talk to: OpenAI's chat and text completions and its responses, and
//! Anthropic's messages.

use crate::engine::{Control, Engine, Failure, Report, Request, Sink};
use crate::guide::{Answer as Form, Calls, Guide};
use crate::http::{ApiError, Http, Refused};
use crate::key::{Keys, same};
use crate::model::Model;
use crate::prompt::{Template, python_json};
use crate::reply::{Call, Dialect, Stops, Thinking, ToolText, Utf8};
use crate::sample::Sampling;
use crate::text::Text;
use crate::{Error, Result};
use serde_json::{Map, Value as Json, json};
use std::collections::VecDeque;
use std::hash::{BuildHasher, RandomState};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

/// Requests that wait for the engine; more are told to come back.
const WAITING: usize = 8;
const WAIT: Duration = Duration::from_secs(300);
const CONNECTIONS: usize = 64;
/// A long prompt says nothing for a minute, and many clients hang up before.
const KEEP_ALIVE: Duration = Duration::from_secs(10);
/// The ends of a turn: small models sometimes spell them out instead of using their token.
const TURN_ENDS: [&str; 2] = ["<|im_end|>", "<|im_start|>"];
/// For a model that sees tools and may not call them: it would write its call as text.
const NO_CALLS: &str = "The tools cannot be used now: answer with what you know.";
/// Anthropic signs the thoughts, and its clients send them back signed.
const SIGNATURE: &str = "phoenix";

type Answer<T> = std::result::Result<T, ApiError>;

pub struct Settings {
    /// The name clients give the model.
    pub id: String,
    /// Given when the server was started.
    pub key: Option<String>,
    /// Those that `phoenix key` makes: from the first one on, nobody gets in without a key.
    pub keys: Option<Keys>,
    /// Names other than this machine's own that a request may be sent to; "*" is any.
    pub hosts: Vec<String>,
    /// Web pages that may use the server; "*" is any.
    pub origins: Vec<String>,
}

pub struct Server {
    settings: Settings,
    engine: Mutex<Engine>,
    text: Arc<Text>,
    template: Option<Template>,
    context: usize,
    created: u64,
    line: Line,
    connections: AtomicUsize,
    /// There have been keys: it goes on asking for one, even if their file is lost.
    asks: AtomicBool,
}

/// The requests that wait for the engine, in the order they came.
#[derive(Default)]
struct Line {
    state: Mutex<Waiting>,
    moved: Condvar,
}

#[derive(Default)]
struct Waiting {
    busy: bool,
    next: u64,
    tickets: VecDeque<u64>,
}

struct Turn<'a>(&'a Line);

impl Line {
    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// Waits for its turn. None if the client hung up.
    fn enter(&self, gone: impl Fn() -> bool) -> Answer<Option<Turn<'_>>> {
        let mut w = self.lock();
        if w.busy && w.tickets.len() >= WAITING {
            return Err(ApiError::new(429, "The queue is full.").code("queue_full"));
        }
        let (ticket, start) = (w.next, Instant::now());
        w.next += 1;
        w.tickets.push_back(ticket);
        loop {
            if !w.busy && w.tickets.front() == Some(&ticket) {
                w.tickets.pop_front();
                w.busy = true;
                return Ok(Some(Turn(self)));
            }
            let late = start.elapsed() > WAIT;
            if late || gone() {
                w.tickets.retain(|t| *t != ticket);
                self.moved.notify_all();
                return if late { Err(ApiError::new(429, "Timed out waiting for the model.").code("queue_timeout")) } else { Ok(None) };
            }
            w = self.moved.wait_timeout(w, Duration::from_millis(500)).unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.lock().busy = false;
        self.0.moved.notify_all();
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn unique(prefix: &str) -> String {
    let random = || RandomState::new().hash_one(0);
    format!("{prefix}{:016x}{:08x}", random(), random() as u32)
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::new(400, message).param(param).code("invalid_value")
}

fn unsupported(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::new(400, message).param(param).code("unsupported_parameter")
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Chat,
    Text,
    Responses,
    Anthropic,
}

/// A request, checked.
struct Ask {
    shape: Shape,
    prompt: String,
    /// The bytes at its beginning that other conversations will have too.
    opening: usize,
    /// The bytes at its end that the next one will not have.
    once: usize,
    tools: Vec<Json>,
    max_tokens: usize,
    sampling: Sampling,
    seed: Option<u64>,
    /// What the answer has to be.
    guide: Option<Guide>,
    stops: Vec<String>,
    stream: bool,
    usage: bool,
    /// The client wants to see the thoughts, where that is asked for.
    think: bool,
    /// What a response repeats of its request.
    repeats: Json,
}

impl Server {
    pub fn new(engine: Engine, template: Option<Template>, settings: Settings) -> Server {
        let created = now();
        let (text, context) = (engine.text.clone(), engine.model.context());
        let (line, connections) = Default::default();
        let asks = settings.keys.as_ref().is_some_and(|k| !matches!(k.list(), Ok(None))).into();
        Server { settings, engine: Mutex::new(engine), text, template, context, created, line, connections, asks }
    }

    pub fn run(self: Arc<Self>, listener: TcpListener) -> Result<()> {
        loop {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(e) => {
                    // out of files, for one: it passes
                    eprintln!("phoenix: a connection failed: {e}");
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };
            if self.connections.fetch_add(1, Ordering::Relaxed) >= CONNECTIONS {
                self.connections.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            let server = self.clone();
            let spawned = std::thread::Builder::new().name("client".into()).spawn(move || {
                server.connection(stream);
                server.connections.fetch_sub(1, Ordering::Relaxed);
            });
            if spawned.is_err() {
                self.connections.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn connection(&self, stream: TcpStream) {
        let (mut http, r) = match Http::read(stream, |http| self.admit(http)) {
            Err(Refused::Gone) => return,
            Err(Refused::Because(http, e)) => (*http, Err(e)),
            Ok(mut http) => {
                let r = self.handle(&mut http);
                (http, r)
            }
        };
        if let Err(e) = r {
            let anthropic = http.path.starts_with("/v1/messages");
            let body = error_body(&e, anthropic);
            if e.status >= 500 {
                eprintln!("phoenix: {} {}: {}", http.method, http.path, e.message);
            }
            if !http.started {
                if e.status == 429 {
                    http.extra += "Retry-After: 1\r\n";
                }
                let _ = http.json(e.status, &body);
            } else if anthropic {
                let _ = http.send(format!("event: error\ndata: {body}\n\n").as_bytes());
            } else {
                let _ = http.send(format!("data: {body}\n\n").as_bytes());
            }
        }
        http.close();
    }

    /// Whether it brings a good key. None if nobody is asked for one.
    fn key(&self, http: &Http) -> Option<bool> {
        // read each time: a key works as soon as it is made, and no longer once it is revoked
        let made = self.settings.keys.as_ref().and_then(|k| {
            k.list().unwrap_or_else(|e| {
                eprintln!("phoenix: nobody gets in with the keys of {e}");
                Some(Vec::new())
            })
        });
        if made.is_some() {
            self.asks.store(true, Ordering::Relaxed);
        }
        let own = self.settings.key.as_ref();
        if own.is_none() && !self.asks.load(Ordering::Relaxed) {
            return None;
        }
        let good = |k: &str| own.is_some_and(|own| same(k, own)) || made.iter().flatten().any(|m| m.is(k));
        let bearer = http.header("authorization").and_then(|a| a.strip_prefix("Bearer "));
        Some([bearer, http.header("x-api-key")].into_iter().flatten().any(good))
    }

    /// What the headers decide: who may ask, and from where.
    fn admit(&self, http: &mut Http) -> Answer<()> {
        let key = self.key(http);
        if key.is_none() {
            self.check_host(http)?;
        }
        let any = self.settings.origins.iter().any(|o| o == "*");
        let origin = http.header("origin").map(str::to_string);
        let known = origin.as_ref().is_some_and(|o| any || self.settings.origins.contains(o));
        if let Some(o) = origin.as_ref().filter(|_| known) {
            // the official libraries send many of their own, which change
            let headers =
                http.header("access-control-request-headers").unwrap_or("Authorization, Content-Type, x-api-key, anthropic-version");
            http.extra = format!(
                "Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                 Access-Control-Allow-Headers: {headers}\r\nAccess-Control-Max-Age: 600\r\n"
            );
        }
        match http.method.as_str() {
            "OPTIONS" => return Ok(()),
            "GET" | "POST" => {}
            _ => return Err(ApiError::new(405, "Only GET and POST.")),
        }
        // a page can post here without asking, and CORS only keeps it from reading the answer
        if let Some(o) = origin.filter(|o| http.method == "POST" && !known && o.split_once("//").map(|o| o.1) != http.header("host")) {
            return Err(
                ApiError::new(403, format!("Origin {o} is not allowed. Start the server with --origin {o} to allow it.")).code("forbidden")
            );
        }
        if key == Some(false) && (http.method != "GET" || http.path != "/health") {
            return Err(ApiError::new(401, "Invalid or missing API key.").code("invalid_api_key"));
        }
        Ok(())
    }

    /// One that was admitted.
    fn handle(&self, http: &mut Http) -> Answer<()> {
        let sent = |r: std::io::Result<()>| r.map_err(|_| ApiError::new(500, "the client hung up"));
        let (method, path) = (http.method.clone(), http.path.clone());
        if method == "OPTIONS" {
            return sent(http.head(204, "text/plain", Some(b"")));
        }
        if method == "GET" && path == "/health" {
            let down = self.engine.is_poisoned();
            let mut body = json!({"status": if down { "engine_down" } else { "ok" }});
            if self.key(http) != Some(false) {
                let w = self.line.lock();
                body["active"] = (w.busy as u32).into();
                body["queued"] = w.tickets.len().into();
                body["context_tokens"] = self.context.into();
            }
            return sent(http.json(if down { 503 } else { 200 }, &body));
        }
        if method == "GET" {
            let entry = json!({"id": self.settings.id, "object": "model", "created": self.created, "owned_by": "phoenix", "input_modalities": ["text"],
                               "context_length": self.context, "max_model_len": self.context});
            return match path.strip_prefix("/v1/models") {
                Some("") => sent(http.json(200, &json!({"object": "list", "data": [entry]}))),
                Some(id) if id.strip_prefix('/') == Some(&self.settings.id) => sent(http.json(200, &entry)),
                _ => Err(ApiError::new(404, "Not found.").code("not_found")),
            };
        }
        let shape = match path.as_str() {
            "/v1/chat/completions" => Shape::Chat,
            "/v1/completions" => Shape::Text,
            "/v1/responses" => Shape::Responses,
            "/v1/messages" | "/v1/messages/count_tokens" => Shape::Anthropic,
            _ => return Err(ApiError::new(404, "Not found.").code("not_found")),
        };
        let body: Json = serde_json::from_slice(&http.body).map_err(|_| ApiError::new(400, "The request's body must be valid JSON."))?;
        let Json::Object(mut body) = body else { return Err(ApiError::new(400, "The request's body must be a JSON object.")) };
        http.body = Vec::new();
        if body.get("model").and_then(Json::as_str) != Some(&self.settings.id) {
            let name = body.get("model").and_then(Json::as_str).unwrap_or("");
            let message = format!("The model `{name}` does not exist: this server has `{}`.", self.settings.id);
            return Err(ApiError::new(404, message).param("model").code("model_not_found"));
        }
        let counting = path.ends_with("/count_tokens");
        if shape == Shape::Anthropic {
            if !counting && body.get("max_tokens").is_none_or(Json::is_null) {
                return Err(invalid("`max_tokens` is required.", "max_tokens"));
            }
            body = from_anthropic(body)?;
        }
        if shape == Shape::Responses {
            let repeats = repeated(&body);
            let ask = from_responses(body).and_then(|b| self.ask(shape, &b));
            return ask.and_then(|ask| self.generate(http, &Ask { repeats, ..ask })).map_err(|mut e| {
                // what chat completions call by another name
                let names = [("messages", "input"), ("response_format", "text.format"), ("reasoning_effort", "reasoning.effort")];
                let own = names.iter().find(|n| e.param.as_deref() == Some(n.0));
                e.param = own.map(|n| n.1.into()).or(e.param);
                e
            });
        }
        let ask = self.ask(shape, &body)?;
        if counting {
            let n = self.text.prompt(&ask.prompt).map_err(|e| ApiError::new(500, e.to_string()))?.len();
            return sent(http.json(200, &json!({"input_tokens": n})));
        }
        self.generate(http, &ask)
    }

    /// A page can make its own name point to this machine and then talk to it as its own site: the
    /// name it was called by gives it away. It has no key: who brings one is not asked for the name.
    fn check_host(&self, http: &Http) -> Answer<()> {
        let host = http.header("host").unwrap_or_default().to_ascii_lowercase();
        let name = match host.strip_prefix('[') {
            Some(v6) => v6.split(']').next().unwrap_or_default(),
            None => host.rsplit_once(':').map_or(&host[..], |h| h.0),
        };
        let own = matches!(name, "" | "localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        // what a tunnel brings does not come from this machine, whatever name it says
        if own && http.header("x-forwarded-for").is_none() || self.settings.hosts.iter().any(|h| h == "*" || h.eq_ignore_ascii_case(name)) {
            return Ok(());
        }
        let message =
            format!("Host {name} is only allowed with a key (phoenix key new NAME), or if the server starts with --allow-host {name}.");
        Err(ApiError::new(403, message).code("forbidden"))
    }

    fn ask(&self, shape: Shape, body: &Map<String, Json>) -> Answer<Ask> {
        let get = |k: &str| body.get(k).filter(|v| !v.is_null());
        for (key, only) in [("n", 1), ("best_of", 1)] {
            if get(key).is_some_and(|v| v.as_i64() != Some(only)) {
                return Err(invalid(format!("Only `{key}` = {only} is supported."), key));
            }
        }
        for key in ["logit_bias", "logprobs", "top_logprobs", "echo", "suffix", "audio", "functions", "web_search_options"] {
            let empty = |v: &Json| [json!(false), json!(0), json!([]), json!({})].contains(v);
            // to ask for the web it is enough to say `{}`
            if get(key).is_some_and(|v| !empty(v) || key == "web_search_options") {
                return Err(unsupported(format!("`{key}` is not supported."), key));
            }
        }
        let number = |key: &str, default: f64, ok: fn(f64) -> bool, range: &str| match get(key) {
            None => Ok(default),
            Some(v) => v.as_f64().filter(|v| ok(*v)).ok_or_else(|| invalid(format!("`{key}` must be {range}."), key)),
        };
        let penalty = |key: &str| number(key, 0.0, |v| (-2.0..=2.0).contains(&v), "between -2 and 2").map(|v| v as f32);
        let sampling = Sampling {
            temperature: number("temperature", 0.7, |v| (0.0..=2.0).contains(&v), "between 0 and 2")? as f32,
            top_p: number("top_p", 0.9, |v| v > 0.0 && v <= 1.0, "over 0 and at most 1")? as f32,
            // -1 is how some say that any will do
            top_k: number("top_k", 0.0, |v| v >= -1.0 && v.fract() == 0.0, "a whole number, or 0 for any")? as usize,
            min_p: number("min_p", 0.0, |v| (0.0..=1.0).contains(&v), "between 0 and 1")? as f32,
            presence: penalty("presence_penalty")?,
            frequency: penalty("frequency_penalty")?,
        };
        let flag = |v: Option<&Json>, key: &str| match v {
            None | Some(Json::Null) => Ok(false),
            Some(v) => v.as_bool().ok_or_else(|| invalid(format!("`{key}` must be a boolean."), key)),
        };
        // no limit given, or one over the context: the context is the limit
        let key = ["max_completion_tokens", "max_output_tokens"].into_iter().find(|k| get(k).is_some()).unwrap_or("max_tokens");
        let max_tokens = match get(key) {
            None => self.context,
            Some(v) => match v.as_u64() {
                Some(n) if n > 0 => usize::try_from(n).unwrap_or(usize::MAX),
                _ => return Err(invalid(format!("`{key}` must be a positive integer."), key)),
            },
        };
        let mut stops = match get("stop") {
            None => Vec::new(),
            Some(Json::String(s)) => vec![s.clone()],
            Some(Json::Array(a)) => a.iter().filter_map(|s| s.as_str().map(Into::into)).collect(),
            Some(_) => Vec::new(),
        };
        let asked = get("stop").map_or(0, |s| s.as_array().map_or(1, Vec::len));
        if stops.len() != asked || asked > if shape == Shape::Anthropic { 64 } else { 4 } || stops.iter().any(String::is_empty) {
            return Err(invalid("`stop` must be a string or up to 4 of them, none empty.", "stop"));
        }
        let schema = get("response_format").map_or(Ok(None), schema)?;
        let tools = tools(body)?;
        let choice = tool_choice(get("tool_choice"), &tools)?;
        let many = get("parallel_tool_calls").is_none() || flag(get("parallel_tool_calls"), "parallel_tool_calls")?;
        // it sees tools that it may not call: those offered, or those that it called before
        let called = |m: &Json| m["tool_calls"].as_array().is_some_and(|c| !c.is_empty());
        let closed = if tools.is_empty() {
            get("messages").and_then(Json::as_array).is_some_and(|m| m.iter().any(called))
        } else {
            choice == Choice::None
        };
        // off unless asked for, as in OpenAI's API
        let effort = match get("reasoning_effort").map(Json::as_str) {
            None => None,
            Some(Some(e @ ("none" | "minimal" | "low" | "medium" | "high" | "xhigh"))) => Some(e != "none"),
            _ => return Err(invalid("`reasoning_effort` must be none, minimal, low, medium, high or xhigh.", "reasoning_effort")),
        };
        // NVIDIA's name for it, and Qwen's
        let mut budget = None;
        for key in ["reasoning_budget", "thinking_budget"] {
            let n = number(key, -1.0, |v| v >= -1.0 && v.fract() == 0.0, "a number of tokens, or -1 for any")?;
            budget = if n < 0.0 { budget } else { Some(n as usize) };
        }
        let own = get("enable_thinking").or_else(|| get("chat_template_kwargs")?.get("enable_thinking"));
        let asked = if own.is_some() { flag(own, "enable_thinking")? } else { effort.unwrap_or(budget.is_some()) };
        let think = asked && budget != Some(0);
        let (prompt, opening, open) = match shape {
            Shape::Text => match get("prompt") {
                Some(Json::String(s)) if !s.is_empty() => (s.clone(), 0, true),
                _ => return Err(invalid("`prompt` must be a string, and not empty.", "prompt")),
            },
            _ => self.prompt(get("messages"), &tools, schema.as_ref(), closed, think)?,
        };
        let form = match (&choice, &schema) {
            (Choice::Must, _) => Form::Text { tools: &tools, calls: Calls::Must(None), many },
            (Choice::Only(name), _) => Form::Text { tools: &tools, calls: Calls::Must(Some(name)), many },
            (Choice::Free, Some(schema)) if !tools.is_empty() => Form::JsonOrCalls { schema, tools: &tools, many },
            (_, Some(schema)) => Form::Json(schema),
            _ if closed => Form::Text { tools: &tools, calls: Calls::Never, many },
            _ if tools.is_empty() => Form::Free,
            _ => Form::Text { tools: &tools, calls: Calls::May, many },
        };
        // only what is free to say anything may spell out the end of a turn
        if shape != Shape::Text && matches!(form, Form::Free | Form::Text { calls: Calls::May | Calls::Never, .. }) {
            stops.extend(TURN_ENDS.map(Into::into));
        }
        let guide = if open && budget.is_none() && matches!(form, Form::Free) {
            None
        } else {
            let dialect = self.template.as_ref().map_or(Dialect::Qwen, Template::dialect);
            let after = if shape == Shape::Text { "" } else { &prompt };
            let guide = Guide::new(dialect, after, think, budget, form)
                .map_err(|e| invalid(format!("The schema cannot be followed: {e}."), "response_format"))?;
            Some(if open { guide } else { guide.never_empty() })
        };
        Ok(Ask {
            shape,
            opening,
            once: prompt.rfind(NO_CALLS).filter(|_| closed).map_or(0, |at| prompt.len() - at),
            prompt,
            max_tokens,
            tools: if choice == Choice::None { Vec::new() } else { tools },
            sampling,
            seed: match get("seed") {
                None => None,
                Some(v) => Some(v.as_i64().map(|v| v as u64).or(v.as_u64()).ok_or_else(|| invalid("`seed` must be an integer.", "seed"))?),
            },
            guide,
            stops,
            stream: flag(get("stream"), "stream")?,
            think,
            repeats: Json::Null,
            usage: flag(get("stream_options").and_then(|o| o.get("include_usage")), "stream_options.include_usage")?,
        })
    }

    /// What the model reads, how many of its bytes are the instructions and the tools, and whether it
    /// goes on with what is already begun. `closed` if it sees tools that it may not call.
    fn prompt(
        &self,
        raw: Option<&Json>,
        tools: &[Json],
        schema: Option<&Json>,
        closed: bool,
        think: bool,
    ) -> Answer<(String, usize, bool)> {
        let mut messages = messages(raw)?;
        if let Some(schema) = schema {
            // it could write nothing else, but it does better if it knows
            let when = if tools.is_empty() { "Answer" } else { "Unless you call a function, answer" };
            let how = if *schema == any_object() {
                format!("{when} with a JSON object, and nothing else.")
            } else {
                format!("{when} with JSON that follows this schema, and nothing else:\n{}", python_json(schema))
            };
            if messages[0]["role"] == "system" {
                let system = messages[0]["content"].as_str().unwrap_or_default();
                messages[0]["content"] = format!("{system}\n\n{how}").into();
            } else {
                messages.insert(0, json!({"role": "system", "content": how}));
            }
        }
        let last = &messages[messages.len() - 1];
        // an answer already begun is gone on with, as Anthropic's API does
        let open = last["role"] == "assistant"
            && last.get("tool_calls").is_none()
            && last["content"].as_str().is_some_and(|c| !c.trim().is_empty());
        let template =
            self.template.as_ref().ok_or_else(|| invalid("This model has no chat template: use /v1/completions.", "messages"))?;
        if closed && !open {
            template.note(&mut messages, NO_CALLS);
        }
        let tools = (!tools.is_empty()).then(|| Json::Array(tools.to_vec()));
        let prompt = template.render(&messages, tools.as_ref(), open, think).map_err(|e| invalid(e.to_string(), "messages"))?;
        // as far as a conversation that asks something else would say the same
        let system = messages.iter().take_while(|m| m["role"] == "system").count();
        let other = [&messages[..system], &[json!({"role": "user", "content": ""})]].concat();
        let other = template.render(&other, tools.as_ref(), false, think).unwrap_or_default();
        let opening = prompt.chars().zip(other.chars()).take_while(|(a, b)| a == b).map(|(c, _)| c.len_utf8()).sum();
        Ok((prompt, opening, open))
    }

    fn generate(&self, http: &mut Http, ask: &Ask) -> Answer<()> {
        let down = |_| ApiError::new(503, "The engine has stopped: restart phoenix.").code("engine_down");
        if self.engine.is_poisoned() {
            return Err(down(()));
        }
        let Some(_turn) = self.line.enter(|| http.gone())? else { return Ok(()) };
        let mut engine = self.engine.lock().map_err(|_| down(()))?;
        let id = unique(match ask.shape {
            Shape::Chat => "chatcmpl-",
            Shape::Text => "cmpl-",
            Shape::Responses => "resp_",
            Shape::Anthropic => "msg_",
        });
        let dialect = self.template.as_ref().map_or(Dialect::Qwen, Template::dialect);
        let tools = (!ask.tools.is_empty()).then(|| ToolText::new(dialect));
        let stops = Stops::new(ask.stops.clone());
        let mut live = Live {
            http,
            ask,
            id,
            model: &self.settings.id,
            created: now(),
            utf8: Utf8::default(),
            stops,
            tools,
            text: String::new(),
            // plain text is given as it is
            thinking: (ask.shape != Shape::Text).then(|| Thinking::after(&ask.prompt, dialect)),
            thoughts: String::new(),
            thought: 0,
            block: None,
            blocks: 0,
            items: Vec::new(),
            events: 0,
        };
        let request = Request {
            prompt: &ask.prompt,
            opening: ask.opening,
            once: ask.once,
            max_tokens: ask.max_tokens,
            sampling: ask.sampling,
            seed: ask.seed,
            guide: ask.guide.as_ref(),
        };
        match engine.answer(&request, &mut live) {
            Ok(r) if r.control == Some(Control::Cancel) => Ok(()),
            // the client is not there to be told
            Ok(r) => live.finish(&r).or(Ok(())),
            Err(Failure::Sink(_)) => Ok(()),
            Err(Failure::EmptyPrompt) => Err(invalid("The prompt is empty.", "messages")),
            Err(Failure::ContextExceeded { prompt, context }) => Err(ApiError::new(
                400,
                format!(
                    "This model's maximum context length is {context} tokens, however your messages resulted in {prompt} tokens. \
                     Shorten the conversation, or restart the server with a larger --ctx."
                ),
            )
            .param("messages")
            .code("context_length_exceeded")),
            Err(Failure::Engine(e)) => Err(ApiError::new(500, format!("The engine failed: {e}")).code("engine_error")),
        }
    }
}

/// An answer on its way to a client.
struct Live<'a> {
    http: &'a mut Http,
    ask: &'a Ask,
    id: String,
    model: &'a str,
    created: u64,
    utf8: Utf8,
    stops: Stops,
    /// Some if there may be calls in the text.
    tools: Option<ToolText>,
    /// What was not sent as it came.
    text: String,
    thinking: Option<Thinking>,
    thoughts: String,
    /// The tokens of the thoughts.
    thought: usize,
    /// The kind of Anthropic's block or of the item of a response that is open,
    block: Option<&'static str>,
    /// how many blocks have been,
    blocks: usize,
    /// and the items, with the open one, whose text is in `text`.
    items: Vec<Json>,
    /// The events of a response that were sent.
    events: usize,
}

impl Live<'_> {
    fn event(&mut self, name: &str, data: &Json) -> Result<()> {
        let name = if name.is_empty() { String::new() } else { format!("event: {name}\n") };
        Ok(self.http.send(format!("{name}data: {data}\n\n").as_bytes())?)
    }

    fn chunk(&mut self, choices: Json, usage: Option<Json>) -> Result<()> {
        let object = if self.ask.shape == Shape::Chat { "chat.completion.chunk" } else { "text_completion" };
        let mut data = json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices});
        if self.ask.usage {
            data["usage"] = usage.into();
        }
        self.event("", &data)
    }

    fn delta(&mut self, delta: Json, finish: Option<&str>) -> Result<()> {
        self.chunk(json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]), None)
    }

    fn show(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if self.ask.shape == Shape::Responses {
            return self.show_item("output_text", text);
        }
        if !self.ask.stream {
            self.text.push_str(text);
            return Ok(());
        }
        match self.ask.shape {
            Shape::Chat | Shape::Responses => self.delta(json!({"content": text}), None),
            Shape::Text => self.chunk(json!([{"index": 0, "text": text, "logprobs": null, "finish_reason": null}]), None),
            Shape::Anthropic => self.show_block("text", json!({"type": "text_delta", "text": text})),
        }
    }

    fn show_thoughts(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if self.ask.shape == Shape::Responses {
            return self.show_item("reasoning_text", text);
        }
        if !self.ask.stream {
            self.thoughts.push_str(text);
            return Ok(());
        }
        match self.ask.shape {
            Shape::Anthropic if self.ask.think => self.show_block("thinking", json!({"type": "thinking_delta", "thinking": text})),
            // it was not asked for, and its clients do not expect it
            Shape::Anthropic => Ok(()),
            _ => self.delta(json!({"reasoning_content": text}), None),
        }
    }

    /// A piece of one of Anthropic's blocks, which is opened if it is not.
    fn show_block(&mut self, kind: &'static str, delta: Json) -> Result<()> {
        if self.block != Some(kind) {
            self.close_block()?;
            let mut block = json!({"type": kind});
            block[kind] = "".into();
            if kind == "thinking" {
                block["signature"] = "".into();
            }
            self.event("content_block_start", &json!({"type": "content_block_start", "index": self.blocks, "content_block": block}))?;
            self.block = Some(kind);
        }
        self.event("content_block_delta", &json!({"type": "content_block_delta", "index": self.blocks, "delta": delta}))
    }

    fn close_block(&mut self) -> Result<()> {
        let Some(kind) = self.block.take() else { return Ok(()) };
        if kind == "thinking" {
            let delta = json!({"type": "signature_delta", "signature": SIGNATURE});
            self.event("content_block_delta", &json!({"type": "content_block_delta", "index": self.blocks, "delta": delta}))?;
        }
        self.event("content_block_stop", &json!({"type": "content_block_stop", "index": self.blocks}))?;
        self.blocks += 1;
        Ok(())
    }

    /// An event of a response, which says its kind and is numbered, if they were asked for.
    fn tell(&mut self, kind: &str, mut data: Json) -> Result<()> {
        if !self.ask.stream {
            return Ok(());
        }
        data["type"] = kind.into();
        data["sequence_number"] = self.events.into();
        self.events += 1;
        self.event(kind, &data)
    }

    /// One about the last item.
    fn tell_item(&mut self, kind: &str, mut data: Json) -> Result<()> {
        let at = self.items.len() - 1;
        data["output_index"] = at.into();
        data["item_id"] = self.items[at]["id"].clone();
        self.tell(kind, data)
    }

    /// A piece of the text of a response or of its thoughts, whose item is opened if it is not.
    fn show_item(&mut self, kind: &'static str, mut text: &str) -> Result<()> {
        if self.block != Some(kind) {
            if !self.ask.tools.is_empty() {
                // the blank lines before a call are no message
                text = text.trim_start();
                if text.is_empty() {
                    return Ok(());
                }
            }
            self.close_item("completed")?;
            self.items.push(match kind {
                "output_text" => {
                    json!({"id": unique("msg_"), "type": "message", "status": "in_progress", "role": "assistant", "content": []})
                }
                _ => json!({"id": unique("rs_"), "type": "reasoning", "status": "in_progress", "summary": [], "content": []}),
            });
            self.block = Some(kind);
            let at = self.items.len() - 1;
            self.tell("response.output_item.added", json!({"output_index": at, "item": self.items[at]}))?;
            self.tell_item("response.content_part.added", json!({"content_index": 0, "part": part(kind, "")}))?;
        }
        self.text.push_str(text);
        let mut data = json!({"content_index": 0, "delta": text});
        if kind == "output_text" {
            data["logprobs"] = json!([]);
        }
        self.tell_item(&format!("response.{kind}.delta"), data)
    }

    fn close_item(&mut self, status: &str) -> Result<()> {
        let Some(kind) = self.block.take() else { return Ok(()) };
        let whole = part(kind, &std::mem::take(&mut self.text));
        let mut data = json!({"content_index": 0, "text": whole["text"]});
        if kind == "output_text" {
            data["logprobs"] = json!([]);
        }
        self.tell_item(&format!("response.{kind}.done"), data)?;
        self.tell_item("response.content_part.done", json!({"content_index": 0, "part": whole}))?;
        let at = self.items.len() - 1;
        self.items[at]["content"] = json!([whole]);
        self.items[at]["status"] = status.into();
        self.tell("response.output_item.done", json!({"output_index": at, "item": self.items[at]}))
    }

    /// The response so far, or all of it.
    fn response(&self, status: &str) -> Json {
        let mut r =
            json!({"id": self.id, "object": "response", "created_at": self.created, "status": status, "model": self.model, "output": []});
        for (key, value) in self.ask.repeats.as_object().into_iter().flatten() {
            r[key] = value.clone();
        }
        r
    }

    fn write(&mut self, text: String) -> Result<()> {
        let (thoughts, text) = match &mut self.thinking {
            Some(t) => t.feed(&text),
            None => (String::new(), text),
        };
        self.show_thoughts(&thoughts)?;
        self.answer(text)
    }

    fn answer(&mut self, text: String) -> Result<()> {
        let text = match &mut self.tools {
            Some(t) => t.feed(&text),
            None => text,
        };
        self.show(&text)
    }

    fn finish(mut self, r: &Report) -> Result<()> {
        let text = self.stops.feed(self.utf8.finish()) + &self.stops.finish();
        self.write(text)?;
        if let Some((thoughts, text)) = self.thinking.as_mut().map(Thinking::finish) {
            self.show_thoughts(&thoughts)?;
            self.answer(text)?;
        }
        let mut calls = Vec::new();
        if let Some(t) = self.tools.take() {
            let (rest, found) = t.finish(&self.ask.tools);
            self.show(&rest)?;
            calls = found;
        }
        let matched = self.stops.matched.take();
        let finish = match () {
            _ if !calls.is_empty() => "tool_calls",
            _ if r.limited && matched.is_none() => "length",
            _ => "stop",
        };
        match self.ask.shape {
            Shape::Anthropic => self.finish_anthropic(r, &calls, finish, matched),
            Shape::Responses => self.finish_response(r, &calls, finish),
            Shape::Chat | Shape::Text => self.finish_openai(r, &calls, finish),
        }
    }

    fn finish_openai(mut self, r: &Report, calls: &[Call], finish: &str) -> Result<()> {
        let usage = json!({"prompt_tokens": r.prompt, "completion_tokens": r.made, "total_tokens": r.prompt + r.made,
                           "prompt_tokens_details": {"cached_tokens": r.held}, "completion_tokens_details": {"reasoning_tokens": self.thought}});
        let calls: Vec<Json> = calls
            .iter()
            .map(|c| json!({"id": unique("call_"), "type": "function", "function": {"name": c.name, "arguments": python_json(&Json::Object(c.arguments.clone()))}}))
            .collect();
        if self.ask.stream {
            for (i, mut call) in calls.into_iter().enumerate() {
                call["index"] = i.into();
                self.delta(json!({"tool_calls": [call]}), None)?;
            }
            match self.ask.shape {
                Shape::Chat => self.delta(json!({}), Some(finish))?,
                _ => self.chunk(json!([{"index": 0, "text": "", "logprobs": null, "finish_reason": finish}]), None)?,
            }
            if self.ask.usage {
                self.chunk(json!([]), Some(usage))?;
            }
            return Ok(self.http.send(b"data: [DONE]\n\n")?);
        }
        let mut choice = json!({"index": 0, "logprobs": null, "finish_reason": finish});
        let object = if self.ask.shape == Shape::Chat {
            let text = if self.ask.tools.is_empty() { &self.text[..] } else { self.text.trim() };
            let content = if text.is_empty() && !calls.is_empty() { Json::Null } else { text.into() };
            choice["message"] = json!({"role": "assistant", "content": content, "refusal": null});
            if !self.thoughts.is_empty() {
                choice["message"]["reasoning_content"] = std::mem::take(&mut self.thoughts).into();
            }
            if !calls.is_empty() {
                choice["message"]["tool_calls"] = calls.into();
            }
            "chat.completion"
        } else {
            choice["text"] = std::mem::take(&mut self.text).into();
            "text_completion"
        };
        let body =
            json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": [choice], "usage": usage});
        Ok(self.http.json(200, &body)?)
    }

    fn finish_response(mut self, r: &Report, calls: &[Call], finish: &str) -> Result<()> {
        if self.items.is_empty() && calls.is_empty() {
            // clients expect a message, if an empty one
            self.show_item("output_text", "")?;
        }
        let status = if finish == "length" { "incomplete" } else { "completed" };
        self.close_item(if calls.is_empty() { status } else { "completed" })?;
        for c in calls {
            let arguments = python_json(&Json::Object(c.arguments.clone()));
            let mut item = json!({"id": unique("fc_"), "type": "function_call", "status": "in_progress", "call_id": unique("call_"),
                                  "name": c.name, "arguments": ""});
            let at = self.items.len();
            self.tell("response.output_item.added", json!({"output_index": at, "item": item}))?;
            item["status"] = "completed".into();
            item["arguments"] = arguments.clone().into();
            self.items.push(item);
            self.tell_item("response.function_call_arguments.delta", json!({"delta": arguments}))?;
            self.tell_item("response.function_call_arguments.done", json!({"name": c.name, "arguments": arguments}))?;
            self.tell("response.output_item.done", json!({"output_index": at, "item": self.items[at]}))?;
        }
        let mut whole = self.response(status);
        whole["output"] = std::mem::take(&mut self.items).into();
        if status == "incomplete" {
            whole["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        whole["usage"] = json!({"input_tokens": r.prompt, "input_tokens_details": {"cached_tokens": r.held}, "output_tokens": r.made,
                                "output_tokens_details": {"reasoning_tokens": self.thought}, "total_tokens": r.prompt + r.made});
        if self.ask.stream {
            return self.tell(&format!("response.{status}"), json!({"response": whole}));
        }
        Ok(self.http.json(200, &whole)?)
    }

    fn finish_anthropic(mut self, r: &Report, calls: &[Call], finish: &str, matched: Option<String>) -> Result<()> {
        let matched = matched.filter(|m| finish == "stop" && !TURN_ENDS.contains(&m.as_str()));
        let reason = match finish {
            "tool_calls" => "tool_use",
            "length" => "max_tokens",
            _ if matched.is_some() => "stop_sequence",
            _ => "end_turn",
        };
        let usage = anthropic_usage(r.prompt, r.held, r.made);
        if self.ask.stream {
            if self.blocks == 0 && self.block.is_none() && calls.is_empty() {
                // clients expect a block, if an empty one
                self.show_block("text", json!({"type": "text_delta", "text": ""}))?;
            }
            self.close_block()?;
            for (i, c) in (self.blocks..).zip(calls) {
                let block = json!({"type": "tool_use", "id": unique("toolu_"), "name": c.name, "input": {}});
                let delta = json!({"type": "input_json_delta", "partial_json": Json::Object(c.arguments.clone()).to_string()});
                self.event("content_block_start", &json!({"type": "content_block_start", "index": i, "content_block": block}))?;
                self.event("content_block_delta", &json!({"type": "content_block_delta", "index": i, "delta": delta}))?;
                self.event("content_block_stop", &json!({"type": "content_block_stop", "index": i}))?;
            }
            let delta = json!({"stop_reason": reason, "stop_sequence": matched});
            self.event("message_delta", &json!({"type": "message_delta", "delta": delta, "usage": usage}))?;
            return self.event("message_stop", &json!({"type": "message_stop"}));
        }
        let text = if calls.is_empty() { &self.text[..] } else { self.text.trim() };
        let mut content = Vec::new();
        if self.ask.think && !self.thoughts.is_empty() {
            content.push(json!({"type": "thinking", "thinking": self.thoughts, "signature": SIGNATURE}));
        }
        if !text.is_empty() {
            content.push(json!({"type": "text", "text": text}));
        }
        content.extend(calls.iter().map(|c| json!({"type": "tool_use", "id": unique("toolu_"), "name": c.name, "input": c.arguments})));
        let body = json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": content,
                          "stop_reason": reason, "stop_sequence": matched, "usage": usage});
        Ok(self.http.json(200, &body)?)
    }
}

impl Sink for Live<'_> {
    fn accept(&mut self, prompt_tokens: usize, held: usize) -> Result<()> {
        if !self.ask.stream {
            return Ok(());
        }
        self.http.head(200, "text/event-stream", None)?;
        match self.ask.shape {
            Shape::Chat => self.delta(json!({"role": "assistant", "content": ""}), None),
            Shape::Text => Ok(()),
            Shape::Responses => {
                let begun = json!({"response": self.response("in_progress")});
                self.tell("response.created", begun.clone())?;
                self.tell("response.in_progress", begun)
            }
            Shape::Anthropic => {
                let message = json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null,
                                     "stop_sequence": null, "usage": anthropic_usage(prompt_tokens, held, 0)});
                self.event("message_start", &json!({"type": "message_start", "message": message}))
            }
        }
    }

    fn piece(&mut self, bytes: &[u8]) -> Result<()> {
        self.thought += self.thinking.as_ref().is_some_and(Thinking::inside) as usize;
        let text = self.utf8.feed(bytes);
        let text = self.stops.feed(&text);
        self.write(text)
    }

    fn control(&mut self) -> Result<Option<Control>> {
        if self.stops.matched.is_some() {
            return Ok(Some(Control::Stop));
        }
        if self.http.gone() {
            return Ok(Some(Control::Cancel));
        }
        if self.ask.stream && self.http.last_write.elapsed() > KEEP_ALIVE {
            match self.ask.shape {
                Shape::Anthropic => self.event("ping", &json!({"type": "ping"}))?,
                // a comment, which readers of events skip
                _ => self.http.send(b": reading\n\n")?,
            }
        }
        Ok(None)
    }
}

/// What an item of a response holds.
fn part(kind: &str, text: &str) -> Json {
    match kind {
        "output_text" => json!({"type": kind, "text": text, "annotations": [], "logprobs": []}),
        _ => json!({"type": kind, "text": text}),
    }
}

/// Anthropic counts apart what did not have to be read, and its clients add it up.
fn anthropic_usage(prompt: usize, held: usize, made: usize) -> Json {
    json!({"input_tokens": prompt - held, "cache_read_input_tokens": held, "output_tokens": made})
}

fn error_body(e: &ApiError, anthropic: bool) -> Json {
    let kind = match e.status {
        401 => "authentication_error",
        429 => "rate_limit_error",
        403 if anthropic => "permission_error",
        404 if anthropic => "not_found_error",
        s if s >= 500 => {
            if anthropic {
                "api_error"
            } else {
                "server_error"
            }
        }
        _ => "invalid_request_error",
    };
    if anthropic {
        let mut error = json!({"type": kind, "message": e.message});
        if let Some(code) = e.code {
            error["details"] = json!({"error_code": code});
        }
        return json!({"type": "error", "error": error});
    }
    json!({"error": {"message": e.message, "type": kind, "param": e.param, "code": e.code}})
}

/// The text of a message: a string, or its parts of text.
fn content(v: &Json, param: &str) -> Answer<String> {
    let parts = match v {
        Json::Null => return Ok(String::new()),
        Json::String(s) => return Ok(s.clone()),
        Json::Array(parts) => parts,
        _ => return Err(invalid("A message's content must be a string or an array of parts.", param)),
    };
    let text = |p: &Json| match p["type"].as_str() {
        Some("text" | "input_text" | "output_text") => p["text"].as_str().map(str::to_string),
        _ => None,
    };
    parts.iter().map(text).collect::<Option<String>>().ok_or_else(|| {
        ApiError::new(400, "Only text can be read: this model sees no images or audio.").param(param).code("unsupported_content_type")
    })
}

/// The conversation as chat templates want it: text for content, and objects for arguments.
fn messages(raw: Option<&Json>) -> Answer<Vec<Json>> {
    let raw = raw
        .and_then(Json::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| invalid("`messages` must be an array, and not empty.", "messages"))?;
    let one = |(i, m): (usize, &Json)| {
        let at = |what: &str| format!("messages.{i}.{what}");
        let role = match m["role"].as_str() {
            Some("system" | "developer") => "system",
            Some(r @ ("user" | "assistant" | "tool")) => r,
            r => return Err(invalid(format!("Role `{}` is not supported.", r.unwrap_or_default()), &at("role"))),
        };
        let mut message = json!({"role": role, "content": content(&m["content"], &at("content"))?});
        // some templates write back what was thought since the last question
        if let Some(thoughts) = m["reasoning_content"].as_str().filter(|_| role == "assistant") {
            message["reasoning_content"] = thoughts.into();
        }
        // and some name the tool that answered by the call it answers, as Gemma's
        if let Some(call) = m["tool_call_id"].as_str().filter(|_| role == "tool") {
            message["tool_call_id"] = call.into();
        }
        let calls = match &m["tool_calls"] {
            Json::Array(c) if role == "assistant" && !c.is_empty() => c,
            Json::Null | Json::Array(_) => return Ok(message),
            _ => return Err(invalid("`tool_calls` must be an array.", &at("tool_calls"))),
        };
        let calls = calls.iter().map(|c| {
            let f = c.get("function").unwrap_or(c);
            let name = f["name"]
                .as_str()
                .filter(|n| !n.is_empty())
                .ok_or_else(|| invalid("A tool call needs a `function.name`.", &at("tool_calls")))?;
            let arguments = match &f["arguments"] {
                Json::Null => json!({}),
                Json::String(s) if s.trim().is_empty() => json!({}),
                Json::String(s) => serde_json::from_str(s).unwrap_or_default(),
                v => v.clone(),
            };
            if !arguments.is_object() {
                return Err(invalid("`function.arguments` must be a JSON object.", &at("tool_calls")));
            }
            Ok(json!({"id": c["id"], "type": "function", "function": {"name": name, "arguments": arguments}}))
        });
        message["tool_calls"] = calls.collect::<Answer<Vec<Json>>>()?.into();
        Ok(message)
    };
    raw.iter().enumerate().map(one).collect()
}

fn tools(body: &Map<String, Json>) -> Answer<Vec<Json>> {
    let raw = match body.get("tools") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Array(t)) => t,
        Some(_) => return Err(invalid("`tools` must be an array.", "tools")),
    };
    for (i, t) in raw.iter().enumerate() {
        let f = &t["function"];
        let schema = &f["parameters"];
        let is = |v: &Json, ok: bool| v.is_null() || ok;
        let good = f["name"].as_str().is_some_and(|n| !n.is_empty())
            && is(schema, schema.is_object())
            && is(&schema["properties"], schema["properties"].is_object())
            && is(&schema["required"], schema["required"].as_array().is_some_and(|r| r.iter().all(Json::is_string)));
        if !good {
            return Err(invalid(
                "A tool needs a `function` with a `name`, and `parameters` that are a JSON schema.",
                &format!("tools.{i}"),
            ));
        }
    }
    // templates read these without asking whether they are there
    let whole = raw.iter().cloned().map(|mut t| {
        if let Some(f) = t["function"].as_object_mut().filter(|f| f.get("description").is_some_and(|d| !d.is_string())) {
            f.shift_remove("description");
        }
        if t["function"]["parameters"].is_null() {
            t["function"]["parameters"] = json!({"type": "object", "properties": {}});
        }
        t
    });
    Ok(whole.collect())
}

fn any_object() -> Json {
    json!({"type": "object"})
}

/// The schema of a `response_format`, or None if any text will do.
fn schema(format: &Json) -> Answer<Option<Json>> {
    // OpenAI's place for it, and that of others
    let schema = format["json_schema"].get("schema").or_else(|| format.get("schema")).filter(|s| !s.is_null());
    match format["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object" | "json_schema") if schema.is_none_or(Json::is_object) => Ok(Some(schema.cloned().unwrap_or_else(any_object))),
        Some("json_object" | "json_schema") => Err(invalid("A `schema` must be an object.", "response_format")),
        _ => Err(invalid("`response_format.type` must be text, json_object or json_schema.", "response_format")),
    }
}

#[derive(PartialEq)]
enum Choice {
    Free,
    None,
    Must,
    Only(String),
}

fn tool_choice(v: Option<&Json>, tools: &[Json]) -> Answer<Choice> {
    let Some(v) = v else { return Ok(Choice::Free) };
    let choice = match (v.as_str(), v["function"]["name"].as_str()) {
        (Some("auto"), _) => Choice::Free,
        (Some("none"), _) => return Ok(Choice::None),
        (Some("required"), _) => Choice::Must,
        (_, Some(name)) if tools.iter().any(|t| t["function"]["name"] == name) => Choice::Only(name.into()),
        (_, Some(name)) => return Err(invalid(format!("`tool_choice` names `{name}`, which is not in `tools`."), "tool_choice")),
        _ => return Err(invalid("`tool_choice` must be auto, none, required or a function.", "tool_choice")),
    };
    if tools.is_empty() {
        return Err(invalid("`tool_choice` needs `tools`.", "tool_choice"));
    }
    Ok(choice)
}

/// What a response repeats of its request, or what holds if it does not say.
fn repeated(body: &Map<String, Json>) -> Json {
    let mut all = json!({"error": null, "incomplete_details": null, "instructions": null, "max_output_tokens": null, "metadata": {},
                         "parallel_tool_calls": true, "previous_response_id": null, "reasoning": {"effort": null, "summary": null},
                         "temperature": 0.7, "text": {"format": {"type": "text"}}, "tool_choice": "auto", "tools": [], "top_p": 0.9, "usage": null});
    for (key, value) in all.as_object_mut().expect("made above") {
        if let Some(given) = body.get(key).filter(|v| !v.is_null()) {
            *value = given.clone();
        }
    }
    // whatever was asked
    all["store"] = false.into();
    all["truncation"] = "disabled".into();
    all
}

/// A request for OpenAI's responses as one for its chat completions.
fn from_responses(mut body: Map<String, Json>) -> Answer<Map<String, Json>> {
    let kept = "This server keeps no responses: send the whole conversation in `input`, with `store` false";
    for (key, why) in [("previous_response_id", kept), ("conversation", kept), ("background", "Not supported"), ("prompt", "Not supported")]
    {
        if body.get(key).is_some_and(|v| !v.is_null() && *v != false) {
            return Err(unsupported(format!("{why}."), key));
        }
    }
    let mut messages = Vec::new();
    let system = content(body.get("instructions").unwrap_or(&Json::Null), "instructions")?;
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    let said;
    let items = match body.get("input") {
        Some(Json::String(s)) => {
            said = [json!({"role": "user", "content": s})];
            &said[..]
        }
        Some(Json::Array(items)) if !items.is_empty() => items,
        _ => return Err(invalid("`input` must be a string or an array of items, and not empty.", "input")),
    };
    // the thoughts, the text and the calls of a turn are items of their own, in that order
    for (i, item) in items.iter().enumerate() {
        let at = format!("input.{i}");
        let turn = messages.last_mut().filter(|m| m["role"] == "assistant");
        match item["type"].as_str().unwrap_or("message") {
            "message" => {
                let role = item["role"].as_str().filter(|r| ["user", "assistant", "system", "developer"].contains(r));
                let role = role.ok_or_else(|| invalid("A message's role is user, assistant, system or developer.", &at))?;
                let text = content(&item["content"], &at)?;
                match turn.filter(|t| role == "assistant" && t["content"] == "" && t.get("tool_calls").is_none()) {
                    Some(turn) => turn["content"] = text.into(),
                    None => messages.push(json!({"role": role, "content": text})),
                }
            }
            "reasoning" => {
                let thoughts: String = item["content"].as_array().into_iter().flatten().filter_map(|p| p["text"].as_str()).collect();
                if !thoughts.is_empty() {
                    messages.push(json!({"role": "assistant", "content": "", "reasoning_content": thoughts}));
                }
            }
            "function_call" => {
                let function = json!({"name": item["name"], "arguments": item["arguments"]});
                let call = json!({"id": item["call_id"], "type": "function", "function": function});
                match turn {
                    Some(turn) => match turn["tool_calls"].as_array_mut() {
                        Some(calls) => calls.push(call),
                        None => turn["tool_calls"] = json!([call]),
                    },
                    None => messages.push(json!({"role": "assistant", "content": "", "tool_calls": [call]})),
                }
            }
            "function_call_output" => {
                messages.push(json!({"role": "tool", "tool_call_id": item["call_id"], "content": content(&item["output"], &at)?}))
            }
            "item_reference" => return Err(unsupported(format!("{kept}."), &at)),
            kind => return Err(unsupported(format!("Items of type `{kind}` are not supported."), &at)),
        }
    }
    body.insert("messages".into(), messages.into());
    if let Some(tools) = body.get("tools").filter(|t| !t.is_null()) {
        let tools = tools.as_array().ok_or_else(|| invalid("`tools` must be an array.", "tools"))?;
        if let Some(kind) = tools.iter().map(|t| t["type"].as_str().unwrap_or_default()).find(|k| *k != "function") {
            return Err(unsupported(format!("The tool `{kind}` is OpenAI's own: give one of type `function`."), "tools"));
        }
        let one = |t: &Json| {
            let mut function = t.clone();
            function.as_object_mut().expect("it has a type").shift_remove("type");
            json!({"type": "function", "function": function})
        };
        let tools: Vec<Json> = tools.iter().map(one).collect();
        body.insert("tools".into(), tools.into());
    }
    if let Some(name) = body.get("tool_choice").and_then(|c| c.get("name")).cloned() {
        body.insert("tool_choice".into(), json!({"type": "function", "function": {"name": name}}));
    }
    for (from, key, to) in [("text", "format", "response_format"), ("reasoning", "effort", "reasoning_effort")] {
        if let Some(v) = body.get(from).and_then(|v| v.get(key)).cloned() {
            body.insert(to.into(), v);
        }
    }
    Ok(body)
}

/// A request for Anthropic's API as one for OpenAI's.
fn from_anthropic(mut body: Map<String, Json>) -> Answer<Map<String, Json>> {
    let sent = |key: &str| body.get(key).is_some_and(|v| !v.is_null() && *v != json!([]));
    if sent("thread") {
        // told with this code, Anthropic's library goes on without threads
        let message = "This server keeps no threads: send the whole conversation, without `thread`.";
        return Err(ApiError::new(400, message).code("thread_unsupported_request"));
    }
    if sent("mcp_servers") {
        return Err(unsupported("`mcp_servers` is not supported: give their tools in `tools`, and call them yourself.", "mcp_servers"));
    }
    let mut messages = Vec::new();
    let system = content(body.get("system").unwrap_or(&Json::Null), "system")?;
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    let raw = body.get("messages").and_then(Json::as_array).ok_or_else(|| invalid("`messages` must be an array.", "messages"))?;
    for (i, m) in raw.iter().enumerate() {
        let at = format!("messages.{i}");
        let role = m["role"].as_str().filter(|r| ["user", "assistant", "system"].contains(r));
        let role = role.ok_or_else(|| invalid("A message's role is user, assistant or system.", &at))?;
        let Some(blocks) = m["content"].as_array() else {
            messages.push(json!({"role": role, "content": content(&m["content"], &at)?}));
            continue;
        };
        let (mut text, mut calls, mut results, mut thoughts) = (String::new(), Vec::new(), Vec::new(), String::new());
        for b in blocks {
            match (b["type"].as_str(), role) {
                (Some("tool_use"), "assistant") => {
                    calls.push(json!({"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["input"]}}))
                }
                (Some("tool_result"), "user") => {
                    results.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": content(&b["content"], &at)?}))
                }
                (Some("thinking"), "assistant") => thoughts += b["thinking"].as_str().unwrap_or_default(),
                (Some("redacted_thinking"), "assistant") => {}
                _ => text += &content(&json!([b]), &at)?,
            }
        }
        let empty = text.is_empty() && calls.is_empty();
        // the results answer the turn before, so they go ahead of what the user adds
        let answered = !results.is_empty();
        messages.extend(results);
        if !empty || !answered {
            let mut message = json!({"role": role, "content": text});
            if !thoughts.is_empty() {
                message["reasoning_content"] = thoughts.into();
            }
            if !calls.is_empty() {
                message["tool_calls"] = calls.into();
            }
            messages.push(message);
        }
    }
    body.insert("messages".into(), messages.into());
    if let Some(tools) = body.get("tools").filter(|t| !t.is_null()) {
        let tools = tools.as_array().ok_or_else(|| invalid("`tools` must be an array.", "tools"))?;
        // those that run at Anthropic, or that its models know without a schema
        if let Some(kind) = tools.iter().filter_map(|t| t["type"].as_str()).find(|k| *k != "custom") {
            return Err(unsupported(format!("The tool `{kind}` is Anthropic's own: give one with an `input_schema`."), "tools"));
        }
        let one = |t: &Json| {
            let mut f = json!({"name": t["name"], "description": t["description"], "parameters": t["input_schema"]});
            if t["strict"] == true {
                f["strict"] = true.into();
            }
            json!({"type": "function", "function": f})
        };
        let tools: Vec<Json> = tools.iter().map(one).collect();
        body.insert("tools".into(), tools.into());
    }
    if let Some(c) = body.get("tool_choice").filter(|c| !c.is_null()) {
        let choice = match c["type"].as_str() {
            Some("auto") => "auto".into(),
            Some("any") => "required".into(),
            Some("none") => "none".into(),
            Some("tool") => json!({"type": "function", "function": {"name": c["name"]}}),
            _ => return Err(invalid("`tool_choice.type` must be auto, any, none or tool.", "tool_choice.type")),
        };
        if c["disable_parallel_tool_use"] == true {
            body.insert("parallel_tool_calls".into(), false.into());
        }
        body.insert("tool_choice".into(), choice);
    }
    if let Some(format) = body.get("output_config").and_then(|c| c.get("format")).filter(|f| !f.is_null()).cloned() {
        body.insert("response_format".into(), format);
    }
    if let Some(t) = body.remove("thinking").filter(|t| !t.is_null()) {
        let think = match t["type"].as_str() {
            Some("enabled" | "adaptive" | "between_tools") => true,
            Some("disabled") => false,
            _ => return Err(invalid("`thinking.type` must be enabled, disabled, adaptive or between_tools.", "thinking.type")),
        };
        if let Some(n) = t.get("budget_tokens").filter(|n| !n.is_null()) {
            body.insert("reasoning_budget".into(), n.clone());
        }
        body.insert("enable_thinking".into(), think.into());
    }
    if let Some(stop) = body.remove("stop_sequences") {
        body.insert("stop".into(), stop);
    }
    Ok(body)
}

/// The name a model is served by: the one its GGUF gives it, as names of models are written.
pub fn model_id(dir: &std::path::Path) -> String {
    let config = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice::<Json>(&b).ok()).unwrap_or_default();
    let folder = dir.canonicalize().ok().and_then(|d| Some(d.file_name()?.to_string_lossy().into_owned()));
    let name = config["colibri_gguf"]["name"].as_str().map(str::to_string).or(folder).unwrap_or_else(|| "model".into());
    name.trim().to_lowercase().replace(char::is_whitespace, "-")
}

/// What a server or a chat needs of a model.
pub fn load(dir: &std::path::Path, options: &crate::model::Options) -> Result<(Engine, Option<Template>)> {
    let template = Template::load(dir)?;
    let text = Text::load(dir)?;
    Ok((Engine::new(Model::load(dir, options)?, text.into()), template))
}

impl From<ApiError> for Error {
    fn from(e: ApiError) -> Self {
        Error::Format(e.message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gemma's template names the tool that answered by the call it answers.
    #[test]
    fn tool_messages_keep_their_call() {
        let m = messages(Some(&json!([{"role": "tool", "tool_call_id": "call_1", "content": "21"}]))).unwrap();
        assert_eq!(m[0]["tool_call_id"], "call_1");
    }

    /// What llama-server of b13660 writes for gemma-4-E4B-it (tests/families/gemma4.py template),
    /// after the BOS that it leaves to the tokenizer.
    #[test]
    #[ignore = "needs gemma-4-E4B-it imported, in PHOENIX_GEMMA4"]
    fn gemma_template_matches_llama() {
        let dir = std::path::PathBuf::from(std::env::var("PHOENIX_GEMMA4").unwrap());
        let template = Template::load(&dir).unwrap().unwrap();
        let cases: Map<String, Json> = serde_json::from_str(include_str!("../tests/families/gemma4-template.json")).unwrap();
        for (name, case) in cases {
            let request = case["request"].as_object().unwrap();
            let offered = tools(request).unwrap();
            let offered = (!offered.is_empty()).then(|| Json::Array(offered));
            let think = request["chat_template_kwargs"]["enable_thinking"].as_bool().unwrap();
            let text = template.render(&messages(request.get("messages")).unwrap(), offered.as_ref(), false, think).unwrap();
            let mut llama = case["prompt"].as_str().unwrap().to_string();
            if name == "text_and_call" {
                // it leaves the text where the template writes it, after the answer, and opens another turn
                llama = llama.replace("Lo miro.<turn|>\n<|turn>model\n", "").replace("<|tool_call>", "Lo miro.<|tool_call>");
            }
            assert_eq!(text, format!("<bos>{llama}"), "{name}");
        }
    }
}
