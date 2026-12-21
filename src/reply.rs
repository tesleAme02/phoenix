//! What the model writes, as it comes: its bytes joined into text, cut where the client asked, and
//! the calls to tools taken out of it.

use serde_json::{Map, Value as Json};

/// Joins the bytes of characters split between tokens.
#[derive(Default)]
pub struct Utf8 {
    rest: Vec<u8>,
}

impl Utf8 {
    pub fn feed(&mut self, bytes: &[u8]) -> String {
        self.rest.extend(bytes);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.rest) {
                Ok(s) => {
                    text.push_str(s);
                    self.rest.clear();
                    return text;
                }
                Err(e) => {
                    text.push_str(std::str::from_utf8(&self.rest[..e.valid_up_to()]).expect("checked"));
                    let bad = e.error_len();
                    self.rest.drain(..e.valid_up_to() + bad.unwrap_or(0));
                    if bad.is_none() {
                        return text;
                    }
                    text.push('\u{FFFD}');
                }
            }
        }
    }
    /// What is left of a character that never ended.
    pub fn finish(&mut self) -> &'static str {
        if std::mem::take(&mut self.rest).is_empty() { "" } else { "\u{FFFD}" }
    }
}

/// The bytes at the end of `text` that may be the start of one of `marks`.
fn may_start(text: &str, marks: &[impl AsRef<str>]) -> usize {
    let most = marks.iter().map(|m| m.as_ref().len()).max().unwrap_or(0).saturating_sub(1).min(text.len());
    let starts = |n: &usize| text.is_char_boundary(text.len() - n) && marks.iter().any(|m| m.as_ref().starts_with(&text[text.len() - n..]));
    (1..=most).rev().find(starts).unwrap_or(0)
}

/// Ends the text where one of the sequences appears, which is never shown, not even in part.
pub struct Stops {
    sequences: Vec<String>,
    pending: String,
    pub matched: Option<String>,
}

impl Stops {
    pub fn new(sequences: Vec<String>) -> Stops {
        Stops { sequences, pending: String::new(), matched: None }
    }
    pub fn feed(&mut self, text: &str) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        self.pending.push_str(text);
        // the first in the text, and the first asked for among those
        let first = self.sequences.iter().filter_map(|s| Some((self.pending.find(s.as_str())?, s))).min_by_key(|m| m.0);
        if let Some((at, s)) = first {
            self.matched = Some(s.clone());
            self.pending.truncate(at);
            return std::mem::take(&mut self.pending);
        }
        let hold = may_start(&self.pending, &self.sequences);
        let rest = self.pending.split_off(self.pending.len() - hold);
        std::mem::replace(&mut self.pending, rest)
    }
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

const THINK: [&str; 2] = ["<think>", "</think>"];

/// Takes apart what the model thinks aloud, between `<think>` and `</think>`, and its answer.
#[derive(Default)]
pub struct Thinking {
    inside: bool,
    /// Something other than space was said: a `<think>` after it is only text.
    begun: bool,
    /// Just out of the thoughts, where there are blank lines that are of neither.
    leaving: bool,
    pending: String,
}

impl Thinking {
    /// For the answer to `prompt`, which may open the thoughts itself.
    pub fn after(prompt: &str) -> Thinking {
        Thinking { inside: prompt.trim_end().ends_with(THINK[0]), ..Default::default() }
    }
    /// The new thoughts, and the new text.
    pub fn feed(&mut self, text: &str) -> (String, String) {
        self.pending.push_str(text);
        let (mut thoughts, mut answer) = (String::new(), String::new());
        loop {
            if self.leaving {
                let rest = self.pending.trim_start().len();
                self.pending.drain(..self.pending.len() - rest);
                self.leaving = self.pending.is_empty();
            }
            let mark = THINK[self.inside as usize];
            let (upto, found) = match self.pending.find(mark) {
                // the thoughts only open at the start
                Some(at) if self.inside || !self.begun && self.pending[..at].trim().is_empty() => (at, true),
                _ if self.inside || !self.begun => {
                    let upto = self.pending.len() - may_start(&self.pending, &[mark]);
                    // blank so far: thoughts may follow
                    let blank = !self.inside && self.pending[..upto].trim().is_empty();
                    (if blank { 0 } else { upto }, false)
                }
                _ => (self.pending.len(), false),
            };
            let part: String = self.pending.drain(..upto).collect();
            if self.inside {
                thoughts += &part;
            } else {
                self.begun |= !part.trim().is_empty();
                // the space before the thoughts is dropped with them
                if !found {
                    answer += &part;
                }
            }
            if !found {
                return (thoughts, answer);
            }
            self.pending.drain(..mark.len());
            self.begun |= self.inside;
            self.leaving = self.inside;
            self.inside = !self.inside;
        }
    }
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.pending);
        if self.inside { (rest, String::new()) } else { (String::new(), rest) }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Json>,
}

const MARKS: [&str; 2] = ["<tool_call>", "<function="];

/// Shows the text up to where a call may start, and holds the rest until it can be read whole.
#[derive(Default)]
pub struct ToolText {
    all: String,
    shown: usize,
    held: bool,
}

impl ToolText {
    pub fn feed(&mut self, text: &str) -> String {
        self.all.push_str(text);
        if self.held {
            return String::new();
        }
        let rest = &self.all[self.shown..];
        let mark = MARKS.iter().filter_map(|m| rest.find(m)).min();
        self.held = mark.is_some();
        let show = rest[..mark.unwrap_or(rest.len() - may_start(rest, &MARKS))].to_string();
        self.shown += show.len();
        show
    }
    /// The text not shown yet, without the calls, and the calls.
    pub fn finish(self, tools: &[Json]) -> (String, Vec<Call>) {
        let (text, calls) = calls(&self.all, tools);
        (text[self.shown.min(text.len())..].to_string(), calls)
    }
}

/// `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>`, as
/// Qwen3-Coder and Qwen3.5 write them, or `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`,
/// as Qwen3: the text without them, and the calls. What is not a call to one of
/// `tools` stays in the text; no tools, and any name will do.
pub fn calls(reply: &str, tools: &[Json]) -> (String, Vec<Call>) {
    let mut found = blocks(reply, true);
    // some quantized models leave the outer mark out; then nothing else may be there, or an
    // example in the text would be taken for a call
    let bare = found.is_empty() && !tools.is_empty() && !reply.contains(MARKS[0]);
    if bare {
        found = blocks(reply, false);
        let mut rest = 0;
        for b in &found {
            if !reply[rest..b.start].trim().is_empty() {
                return (reply.into(), Vec::new());
            }
            rest = b.end;
        }
        if !reply[rest..].trim().is_empty() {
            return (reply.into(), Vec::new());
        }
    }
    let (mut text, mut calls, mut end) = (String::new(), Vec::new(), 0);
    for b in found {
        match if b.body.starts_with('{') && b.name.is_empty() { json_call(b.body, tools) } else { call(b.name.trim(), b.body, tools) } {
            Ok(c) => {
                calls.push(c);
                text.push_str(&reply[end..b.start]);
                end = b.end;
            }
            Err(why) => {
                eprintln!("phoenix: a call to {:?} is left in the text: {why}", b.name);
                if bare {
                    return (reply.into(), Vec::new());
                }
            }
        }
    }
    text.push_str(&reply[end..]);
    (text, calls)
}

struct Block<'a> {
    start: usize,
    end: usize,
    name: &'a str,
    body: &'a str,
}

fn blocks(reply: &str, wrapped: bool) -> Vec<Block<'_>> {
    let mark = if wrapped { MARKS[0] } else { MARKS[1] };
    let (mut found, mut from) = (Vec::new(), 0);
    while let Some(start) = reply[from..].find(mark).map(|i| from + i) {
        match block(&reply[start..], wrapped) {
            Some((len, name, body)) => {
                found.push(Block { start, end: start + len, name, body });
                from = start + len;
            }
            None => from = start + mark.len(),
        }
    }
    found
}

/// The block that `text` starts with: its length, name and body.
fn block(text: &str, wrapped: bool) -> Option<(usize, &str, &str)> {
    let inner = if wrapped { text.strip_prefix(MARKS[0])?.trim_start() } else { text };
    if wrapped && inner.starts_with('{') {
        let end = "</tool_call>";
        let at = inner.find(end)?;
        return Some((text.len() - inner.len() + at + end.len(), "", &inner[..at]));
    }
    let inner = inner.strip_prefix(MARKS[1])?;
    let (name, body) = inner.split_at(inner.find(['>', '\n'])?);
    let body = body.strip_prefix('>').filter(|_| !name.is_empty())?.trim_start();
    for (at, close) in body.match_indices("</function>") {
        let mut rest = &body[at + close.len()..];
        if wrapped {
            let Some(r) = rest.trim_start().strip_prefix("</tool_call>") else { continue };
            rest = r;
        }
        return Some((text.len() - rest.len(), name, &body[..at]));
    }
    None
}

fn json_call(body: &str, tools: &[Json]) -> Result<Call, String> {
    let mut v: Json = serde_json::from_str(body.trim()).map_err(|_| "it is not JSON")?;
    let name = v["name"].as_str().ok_or("it has no name")?.to_string();
    declared(&name, tools)?;
    match v["arguments"].take() {
        Json::Object(arguments) => Ok(Call { name, arguments }),
        Json::Null => Ok(Call { name, arguments: Map::new() }),
        _ => Err("its arguments are not an object".into()),
    }
}

/// The function of that name. Null if any will do.
fn declared(name: &str, tools: &[Json]) -> Result<Json, String> {
    let function = |t: &Json| t.get("function").cloned().unwrap_or_else(|| t.clone());
    match tools.iter().map(function).find(|f| f["name"] == name) {
        None if !tools.is_empty() => Err("the request declares no such tool".into()),
        f => Ok(f.unwrap_or_default()),
    }
}

fn call(name: &str, body: &str, tools: &[Json]) -> Result<Call, String> {
    let tool = declared(name, tools)?;
    let schema = &tool["parameters"];
    let mut arguments = Map::new();
    let mut rest = body;
    while !rest.trim().is_empty() {
        let Some((key, value, after)) = parameter(rest.trim_start()) else { return Err("text outside its parameters".into()) };
        rest = after;
        let declared = schema["properties"].get(key);
        if declared.is_none() && schema["additionalProperties"] == false {
            return Err(format!("{key} is not declared"));
        }
        let kinds = declared.and_then(|d| kinds(d, schema, 8));
        let value = typed(value, kinds.as_deref()).ok_or_else(|| format!("{key} is not of its type"))?;
        if arguments.insert(key.into(), value).is_some() {
            return Err(format!("{key} is there twice"));
        }
    }
    for key in schema["required"].as_array().into_iter().flatten().filter_map(Json::as_str) {
        if !arguments.contains_key(key) {
            // strict schemas require every parameter, and those that are optional may be null
            let kinds = kinds(&schema["properties"][key], schema, 8).unwrap_or_default();
            if tool["strict"] != true || !kinds.iter().any(|k| k == "null") {
                return Err(format!("{key} is missing"));
            }
            arguments.insert(key.into(), Json::Null);
        }
    }
    Ok(Call { name: name.into(), arguments })
}

/// The parameter that `text` starts with: its name, its value and what follows.
fn parameter(text: &str) -> Option<(&str, &str, &str)> {
    let text = text.strip_prefix("<parameter=")?;
    let (key, value) = text.split_at(text.find(['>', '\n'])?);
    let value = value.strip_prefix('>').unwrap_or(value).strip_prefix('\n').filter(|_| !key.is_empty())?;
    value.match_indices("\n</parameter").find_map(|(at, close)| {
        let rest = &value[at + close.len()..];
        let after = match rest.chars().next() {
            Some('>' | '=') => &rest[1..],
            Some(c) if !c.is_whitespace() => return None,
            _ => rest,
        };
        Some((key.trim(), &value[..at], after))
    })
}

/// The JSON types that a schema allows, or None if it does not say. "" is any.
fn kinds(schema: &Json, root: &Json, depth: usize) -> Option<Vec<String>> {
    let depth = depth.checked_sub(1)?;
    match &schema["type"] {
        Json::Null => {}
        Json::Array(a) => return Some(a.iter().filter_map(|k| k.as_str().map(Into::into)).collect()),
        k => return Some(k.as_str().map(Into::into).into_iter().collect()),
    }
    if let Some(path) = schema["$ref"].as_str().and_then(|r| r.strip_prefix('#')) {
        return kinds(root.pointer(path)?, root, depth);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema[key].as_array().filter(|b| !b.is_empty()) {
            return Some(branches.iter().flat_map(|b| kinds(b, root, depth).unwrap_or_else(|| vec![String::new()])).collect());
        }
    }
    schema["allOf"].as_array()?.iter().find_map(|b| kinds(b, root, depth))
}

/// The text of a value as its type, or None if it is not of it.
fn typed(raw: &str, kinds: Option<&[String]>) -> Option<Json> {
    let is = |k: &str| kinds.is_some_and(|all| all.iter().any(|x| x == k));
    if kinds.is_none() || is("") {
        return Some(raw.into());
    }
    let word = raw.trim();
    if is("null") && matches!(word, "null" | "None") {
        return Some(Json::Null);
    }
    if is("string") {
        return Some(raw.into());
    }
    // the template writes Python's
    if is("boolean") && (word.eq_ignore_ascii_case("true") || word.eq_ignore_ascii_case("false")) {
        return Some(word.eq_ignore_ascii_case("true").into());
    }
    let v: Json = serde_json::from_str(raw).ok()?;
    let good = match &v {
        Json::Array(_) => is("array"),
        Json::Object(_) => is("object"),
        Json::Number(n) => is("number") || is("integer") && n.as_f64().is_some_and(|n| n.fract() == 0.0),
        _ => false,
    };
    good.then_some(v)
}
