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
const GEMMA_CALL: [&str; 2] = ["<|tool_call>", "<tool_call|>"];
/// Gemma's thoughts and their end: control tokens, never text, so they are marks wherever they are.
const GEMMA_THINK: [&str; 2] = ["<|channel>thought", "<channel|>"];

/// How a family writes its thoughts and its calls to tools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    /// Between `<think>` and `</think>`, and in `<tool_call>` with `<function=NAME>` and
    /// `<parameter=KEY>`: that of Qwen3-Coder and of Qwen from 3.5 on.
    #[default]
    Qwen,
    /// The same thoughts, and calls that are JSON in `<tool_call>`: Qwen3's.
    QwenJson,
    /// In `<|channel>thought` up to `<channel|>`, and `<|tool_call>call:NAME{...}<tool_call|>`:
    /// Gemma 4's.
    Gemma,
}

impl Dialect {
    /// By how the chat template writes calls, which is how llama.cpp tells.
    pub fn of(template: &str) -> Dialect {
        match () {
            _ if template.contains("<|tool_call>call:") => Dialect::Gemma,
            _ if template.contains("<function=") => Dialect::Qwen,
            _ => Dialect::QwenJson,
        }
    }
    pub(crate) fn opens(self) -> &'static str {
        if self == Dialect::Gemma { GEMMA_THINK[0] } else { THINK[0] }
    }
    /// What ends the thoughts. Gemma may call a tool without closing them: the call stays.
    pub(crate) fn closes(self) -> &'static [&'static str] {
        if self == Dialect::Gemma { &[GEMMA_THINK[1], GEMMA_CALL[0]] } else { &THINK[1..] }
    }
    /// What to write for thoughts to end, as the model does.
    pub(crate) fn stops_thinking(self) -> &'static str {
        if self == Dialect::Gemma { GEMMA_THINK[1] } else { "\n</think>\n\n" }
    }
    /// What a call starts with.
    pub(crate) fn call(self) -> &'static str {
        self.marks()[0]
    }
    /// Where a call may start.
    fn marks(self) -> &'static [&'static str] {
        if self == Dialect::Gemma { &GEMMA_CALL[..1] } else { &MARKS }
    }
}

/// Takes apart what the model thinks aloud, between `<think>` and `</think>` or as its dialect
/// marks it, and its answer.
#[derive(Clone, Default)]
pub struct Thinking {
    dialect: Dialect,
    inside: bool,
    /// Something other than space was said: a `<think>` after it is only text.
    begun: bool,
    /// Just out of the thoughts, where there are blank lines that are of neither.
    leaving: bool,
    pending: String,
}

impl Thinking {
    /// For the answer to `prompt`, which may open the thoughts itself.
    pub fn after(prompt: &str, dialect: Dialect) -> Thinking {
        let inside = prompt.trim_end().ends_with(dialect.opens());
        // Gemma's thoughts start on the line after the channel's name
        Thinking { dialect, inside, leaving: inside && dialect == Dialect::Gemma, ..Default::default() }
    }
    /// What comes is a thought.
    pub fn inside(&self) -> bool {
        self.inside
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
            // Gemma's open anywhere, and a stray end is dropped, as llama.cpp's parser does; Qwen's
            // thoughts only open at the start
            let (open, gemma) = ([self.dialect.opens()], self.dialect == Dialect::Gemma);
            let marks = match (self.inside, gemma) {
                (true, _) => self.dialect.closes(),
                (false, true) => &GEMMA_THINK[..],
                (false, false) => &open[..],
            };
            let first = marks.iter().filter_map(|&m| Some((self.pending.find(m)?, m))).min_by_key(|f| f.0);
            let (upto, found) = match first {
                Some((at, m)) if self.inside || gemma || !self.begun && self.pending[..at].trim().is_empty() => (at, Some(m)),
                _ if self.inside || gemma || !self.begun => {
                    let upto = self.pending.len() - may_start(&self.pending, marks);
                    // blank so far: thoughts may follow
                    let blank = !self.inside && !gemma && self.pending[..upto].trim().is_empty();
                    (if blank { 0 } else { upto }, None)
                }
                _ => (self.pending.len(), None),
            };
            let part: String = self.pending.drain(..upto).collect();
            if self.inside {
                thoughts += &part;
            } else {
                self.begun |= !part.trim().is_empty();
                // the space before Qwen's thoughts is dropped with them
                if found.is_none() || gemma {
                    answer += &part;
                }
            }
            let Some(mark) = found else { return (thoughts, answer) };
            if mark != GEMMA_CALL[0] {
                self.pending.drain(..mark.len());
            }
            if !self.inside && mark == GEMMA_THINK[1] {
                continue;
            }
            self.begun |= self.inside;
            self.leaving = self.inside || self.dialect == Dialect::Gemma;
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
    dialect: Dialect,
    all: String,
    shown: usize,
    held: bool,
}

impl ToolText {
    pub fn new(dialect: Dialect) -> ToolText {
        ToolText { dialect, ..Default::default() }
    }
    pub fn feed(&mut self, text: &str) -> String {
        self.all.push_str(text);
        if self.held {
            return String::new();
        }
        let (rest, marks) = (&self.all[self.shown..], self.dialect.marks());
        let mark = marks.iter().filter_map(|m| rest.find(m)).min();
        self.held = mark.is_some();
        let show = rest[..mark.unwrap_or(rest.len() - may_start(rest, marks))].to_string();
        self.shown += show.len();
        show
    }
    /// The text not shown yet, without the calls, and the calls.
    pub fn finish(self, tools: &[Json]) -> (String, Vec<Call>) {
        let (text, calls) = match self.dialect {
            Dialect::Gemma => gemma_calls(&self.all, tools),
            _ => calls(&self.all, tools),
        };
        (text[self.shown.min(text.len())..].to_string(), calls)
    }
}

/// `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>`, as
/// Qwen3-Coder and Qwen3.5 write them, or `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`,
/// as Qwen3: the text without them, and the calls. What is not a call to one of
/// `tools` stays in the text; no tools, and any name will do.
pub fn calls(reply: &str, tools: &[Json]) -> (String, Vec<Call>) {
    // some quantized models leave the outer mark out; then nothing else may be there, or an example
    // in the text would be taken for a call
    let bare = !tools.is_empty() && !reply.contains(MARKS[0]);
    let mark = if bare { MARKS[1] } else { MARKS[0] };
    let (mut text, mut calls, mut end, mut from) = (String::new(), Vec::new(), 0, 0);
    while let Some(start) = reply[from..].find(mark).map(|i| from + i) {
        let read = |b: Option<Block>| match b {
            None => Err("it does not end".into()),
            Some(b) if b.name.is_empty() => Ok((b.len, json_call(b.body, tools)?)),
            Some(b) => Ok((b.len, call(b.name.trim(), b.body, tools)?)),
        };
        // what is said in a call may have the text of its end. But one that lost its own would take
        // the next call for its words, so it has to be a good one, which only the tools can tell
        let short = block(&reply[start..], !bare, false);
        let (len, name) = short.as_ref().map_or((mark.len(), ""), |b| (b.len, b.name));
        let whole = block(&reply[start..], !bare, true).filter(|_| !tools.is_empty());
        match read(whole).or_else(|_: String| read(short)) {
            Ok((len, call)) => {
                calls.push(call);
                text.push_str(&reply[end..start]);
                (end, from) = (start + len, start + len);
            }
            Err(why) => {
                eprintln!("phoenix: a call to {name:?} is left in the text: {why}");
                from = start + len;
            }
        }
    }
    text.push_str(&reply[end..]);
    if bare && !text.trim().is_empty() { (reply.into(), Vec::new()) } else { (text, calls) }
}

struct Block<'a> {
    len: usize,
    /// Empty if the call is JSON.
    name: &'a str,
    body: &'a str,
}

/// The call that `text` starts with, up to the first end there is, or to the one after all that it
/// says.
fn block(text: &str, wrapped: bool, whole: bool) -> Option<Block<'_>> {
    let inner = if wrapped { text.strip_prefix(MARKS[0])?.trim_start() } else { text };
    if wrapped && inner.starts_with('{') {
        let mut json = serde_json::Deserializer::from_str(inner).into_iter::<Json>();
        let from = if whole { json.next().map_or(0, |_| json.byte_offset()) } else { 0 };
        let end = "</tool_call>";
        let at = from + inner[from..].find(end)?;
        return Some(Block { len: text.len() - inner.len() + at + end.len(), name: "", body: &inner[..at] });
    }
    let inner = inner.strip_prefix(MARKS[1])?;
    let (name, body) = inner.split_at(inner.find(['>', '\n'])?);
    let body = body.strip_prefix('>').filter(|_| !name.is_empty())?.trim_start();
    let mut left = body;
    while let Some(p) = parameter(left.trim_start()).filter(|_| whole) {
        left = p.2;
    }
    let from = body.len() - left.len();
    for (at, close) in left.match_indices("</function>") {
        let mut rest = &left[at + close.len()..];
        match rest.trim_start().strip_prefix("</tool_call>") {
            Some(r) => rest = r,
            None if wrapped => continue,
            // those that leave the outer mark out may write its end
            None => {}
        }
        return Some(Block { len: text.len() - rest.len(), name, body: &body[..from + at] });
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
    required(&tool, &mut arguments)?;
    Ok(Call { name: name.into(), arguments })
}

/// Whether `arguments` has what `tool` requires.
fn required(tool: &Json, arguments: &mut Map<String, Json>) -> Result<(), String> {
    let schema = &tool["parameters"];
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
    Ok(())
}

/// `<|tool_call>call:NAME{key:value,...}<tool_call|>`, as Gemma 4 writes them: the text without
/// them, and the calls. What is not a call to one of `tools` stays in the text; no tools, and any
/// name will do.
pub fn gemma_calls(reply: &str, tools: &[Json]) -> (String, Vec<Call>) {
    let (mut text, mut calls, mut end, mut from) = (String::new(), Vec::new(), 0, 0);
    while let Some(start) = reply[from..].find(GEMMA_CALL[0]).map(|i| from + i) {
        let body = start + GEMMA_CALL[0].len();
        match gemma_call(&reply[body..], tools) {
            Ok((call, len)) => {
                calls.push(call);
                text.push_str(&reply[end..start]);
                (end, from) = (body + len, body + len);
            }
            Err(why) => {
                eprintln!("phoenix: a call is left in the text: {why}");
                from = body;
            }
        }
    }
    text.push_str(&reply[end..]);
    (text, calls)
}

/// The call that `text` starts with, after its mark, and how long it is with its end.
fn gemma_call(text: &str, tools: &[Json]) -> Result<(Call, usize), String> {
    let rest = text.strip_prefix("call:").ok_or("it is not a call")?;
    let name = &rest[..rest.find('{').ok_or("it has no arguments")?];
    if name.is_empty() {
        return Err("it has no name".into());
    }
    let tool = declared(name, tools)?;
    let mut dsl = Dsl { text: &rest[name.len()..], at: 0, depth: 0 };
    let Json::Object(mut arguments) = dsl.value()? else { return Err("its arguments are not an object".into()) };
    let len = "call:".len() + name.len() + dsl.at;
    if !text[len..].starts_with(GEMMA_CALL[1]) {
        return Err("it does not end".into());
    }
    required(&tool, &mut arguments)?;
    Ok((Call { name: name.into(), arguments }, len + GEMMA_CALL[1].len()))
}

/// Gemma 4's notation for the arguments of calls, as llama.cpp reads it (common/parsers/gemma4.cpp):
/// JSON, with strings between `<|"|>` and the keys of objects bare, or quoted in any of three ways.
struct Dsl<'a> {
    text: &'a str,
    at: usize,
    depth: usize,
}

pub(crate) const QUOTE: &str = "<|\"|>";

impl Dsl<'_> {
    fn rest(&self) -> &str {
        &self.text[self.at..]
    }
    fn eat(&mut self, s: &str) -> bool {
        let found = self.rest().starts_with(s);
        self.at += if found { s.len() } else { 0 };
        found
    }
    fn space(&mut self) {
        self.at = self.text.len() - self.rest().trim_start().len();
    }
    /// What there is up to `end`, which is passed.
    fn until(&mut self, end: &str) -> Result<String, String> {
        let at = self.rest().find(end).ok_or("a string does not end")?;
        let s = self.rest()[..at].to_string();
        self.at += at + end.len();
        Ok(s)
    }
    fn value(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > 64 {
            return Err("it is nested too deep".into());
        }
        let v = if self.eat(QUOTE) {
            Json::String(self.until(QUOTE)?)
        } else if self.eat("{") {
            self.object()?
        } else if self.eat("[") {
            self.array()?
        } else if let Some(v) =
            [("true", Json::Bool(true)), ("false", Json::Bool(false)), ("null", Json::Null)].into_iter().find(|w| self.eat(w.0))
        {
            v.1
        } else {
            self.number()?
        };
        self.depth -= 1;
        Ok(v)
    }
    /// After its `{`.
    fn object(&mut self) -> Result<Json, String> {
        let mut members = Map::new();
        self.space();
        if self.eat("}") {
            return Ok(Json::Object(members));
        }
        loop {
            let key = self.key()?;
            self.space();
            members.insert(key, self.value()?);
            if !self.eat(",") {
                break;
            }
            self.space();
        }
        self.space();
        if !self.eat("}") {
            return Err("an object does not end".into());
        }
        Ok(Json::Object(members))
    }
    /// A key and its `:`.
    fn key(&mut self) -> Result<String, String> {
        let key = if self.eat(QUOTE) {
            self.until(QUOTE)?
        } else if let Some(q) = ["\"", "'"].into_iter().find(|q| self.eat(q)) {
            Some(self.until(q)?).filter(|k| !k.is_empty()).ok_or("an empty key")?
        } else {
            let len = self.rest().find([':', '}']).unwrap_or(self.rest().len());
            let key = self.rest()[..len].to_string();
            self.at += len;
            Some(key).filter(|k| !k.is_empty()).ok_or("an empty key")?
        };
        if !self.eat(":") {
            return Err(format!("{key} has no value"));
        }
        Ok(key)
    }
    /// After its `[`.
    fn array(&mut self) -> Result<Json, String> {
        let mut items = Vec::new();
        self.space();
        if self.eat("]") {
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            if !self.eat(",") {
                break;
            }
            self.space();
        }
        self.space();
        if !self.eat("]") {
            return Err("a list does not end".into());
        }
        Ok(Json::Array(items))
    }
    /// As JSON writes them.
    fn number(&mut self) -> Result<Json, String> {
        let b = self.rest().as_bytes();
        let digits = |mut i: usize| {
            let from = i;
            while b.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            (i > from).then_some(i)
        };
        let mut i = usize::from(b.first() == Some(&b'-'));
        i = if b.get(i) == Some(&b'0') { i + 1 } else { digits(i).ok_or("a value is none")? };
        if b.get(i) == Some(&b'.') {
            i = digits(i + 1).ok_or("a number does not end")?;
        }
        if matches!(b.get(i), Some(b'e' | b'E')) {
            i = digits(i + 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')))).ok_or("a number does not end")?;
        }
        let n = serde_json::from_str(&self.rest()[..i]).map_err(|e| e.to_string())?;
        self.at += i;
        Ok(n)
    }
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
