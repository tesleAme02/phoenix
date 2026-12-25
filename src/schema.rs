//! JSON schemas as grammars: values as JSON writes them, and as models write the arguments of their
//! calls. Types, fields, what is required, given values, lengths and how many items are kept.
//! Patterns, formats and the ranges of numbers are not.

use crate::grammar::{END, Grammar, Mark, Place, Symbol};
use crate::prompt::python_json;
use crate::reply::QUOTE;
use serde_json::{Map, Value as Json, json};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, String>;

/// How values are written.
#[derive(Clone, Copy, PartialEq)]
pub enum Notation {
    Json,
    /// Gemma 4's: strings between `<|"|>`, bare keys and no space.
    Gemma,
}

/// Schemas come from outside, and could go on without end.
const DEEP: usize = 200;
const STEPS: usize = 100_000;
/// Those that a `Symbol::List` can keep count of.
const FIELDS: usize = 64;
const ANY: u32 = u32::MAX;

pub struct Schema<'a> {
    grammar: &'a mut Grammar,
    root: &'a Json,
    notation: Notation,
    /// The parts that others refer to, by their paths, and that of any value, by none.
    parts: HashMap<String, Place>,
    /// Those referred to since something was last written: to come back to one is to write nothing.
    following: Vec<String>,
    deep: usize,
    steps: usize,
}

/// What an object may have: its fields, with whether they have to be there, and what others may be.
struct Members {
    fields: Vec<(String, Json, bool)>,
    other: Option<Json>,
}

impl<'a> Schema<'a> {
    pub fn new(grammar: &'a mut Grammar, root: &'a Json, notation: Notation) -> Schema<'a> {
        Schema { grammar, root, notation, parts: HashMap::new(), following: Vec::new(), deep: 0, steps: 0 }
    }

    /// A value as the whole schema wants it, before `next`.
    pub fn whole(&mut self, next: Place) -> Result<Place> {
        self.value(self.root, next)
    }

    /// The arguments of a call, as an object.
    pub fn arguments(&mut self, next: Place) -> Result<Place> {
        let s = self.flat(self.root)?;
        self.object(&s, next)
    }

    /// The arguments of a call as Qwen3-Coder writes them, each `<parameter=KEY>\nVALUE\n</parameter>\n`.
    pub fn parameters(&mut self, next: Place) -> Result<Place> {
        let Members { fields, other } = members(&self.flat(self.root)?)?;
        let not = fields.iter().map(|f| f.0.as_bytes().into()).collect();
        let mut places = Vec::new();
        for (name, s, required) in &fields {
            let end = self.grammar.text("\n</parameter>\n", END);
            let value = self.bare(s, end)?;
            places.push((self.grammar.text(&format!("<parameter={name}>\n"), value), *required));
        }
        let other = match other {
            None => None,
            Some(s) => {
                let end = self.grammar.text("\n</parameter>\n", END);
                let value = self.bare(&s, end)?;
                let value = self.grammar.text("\n", value);
                let key = self.grammar.add(Symbol::Key { not, end: b'>' }, value);
                Some(self.grammar.text("<parameter=", key))
            }
        };
        Ok(self.grammar.add(Symbol::List { fields: places, other, between: END, min: 0, max: ANY }, next))
    }

    fn enter(&mut self) -> Result<()> {
        (self.deep, self.steps) = (self.deep + 1, self.steps + 1);
        if self.deep > DEEP || self.steps > STEPS { Err("the schema is too large, or refers to itself".into()) } else { Ok(()) }
    }

    fn value(&mut self, s: &Json, next: Place) -> Result<Place> {
        self.enter()?;
        let place = if let Some(path) = s["$ref"].as_str() {
            let part = self.part(path)?;
            self.grammar.add(Symbol::Part(part), next)
        } else if s["allOf"].is_array() {
            let s = self.flat(s)?;
            self.value(&s, next)?
        } else if let Some(values) = values(s)? {
            let written: Vec<String> = values.iter().map(|v| self.written(v)).collect();
            self.words(&written, next)
        } else if let Some(ways) = ways(s) {
            let ways = ways.iter().map(|w| self.value(w, next)).collect::<Result<_>>()?;
            self.grammar.add(Symbol::Any(ways), END)
        } else {
            match kind(s)? {
                "" => {
                    let any = self.any()?;
                    self.grammar.add(Symbol::Part(any), next)
                }
                "null" => self.grammar.text("null", next),
                "boolean" => self.words(&["true", "false"], next),
                "string" => {
                    let (min, max) = range(s, "minLength", "maxLength")?;
                    if self.notation == Notation::Json {
                        let rest = self.grammar.add(Symbol::Quoted { min, max }, next);
                        self.grammar.text("\"", rest)
                    } else {
                        let rest = self.until(QUOTE, next, min, max);
                        self.grammar.text(QUOTE, rest)
                    }
                }
                "array" => self.array(s, next)?,
                "object" => self.object(s, next)?,
                number => self.grammar.add(Symbol::Number { integer: number == "integer" }, next),
            }
        };
        self.deep -= 1;
        Ok(place)
    }

    /// A value as the text of one of Qwen's parameters: strings as they are, and the rest as JSON or
    /// as Python writes it. It is what `reply::calls` reads.
    fn bare(&mut self, s: &Json, next: Place) -> Result<Place> {
        self.enter()?;
        let s = &self.flat(s)?;
        let place = if let Some(values) = values(s)? {
            let written = |v: &Json| match v {
                Json::String(s) => vec![s.clone()],
                Json::Bool(true) => vec!["true".into(), "True".into()],
                Json::Bool(false) => vec!["false".into(), "False".into()],
                Json::Null => vec!["null".into(), "None".into()],
                v => vec![python_json(v)],
            };
            self.words(&values.into_iter().flat_map(written).collect::<Vec<_>>(), next)
        } else if let Some(ways) = ways(s) {
            let ways = ways.iter().map(|w| self.bare(w, next)).collect::<Result<_>>()?;
            self.grammar.add(Symbol::Any(ways), END)
        } else {
            match kind(s)? {
                "" | "string" => {
                    let (min, max) = range(s, "minLength", "maxLength")?;
                    // the reader ends it here, whatever comes after
                    let end = self.grammar.text(">\n", END);
                    self.until("\n</parameter", end, min, max)
                }
                "boolean" => self.words(&["true", "false", "True", "False"], next),
                "null" => self.words(&["null", "None"], next),
                _ => self.value(s, next)?,
            }
        };
        self.deep -= 1;
        Ok(place)
    }

    fn array(&mut self, s: &Json, next: Place) -> Result<Place> {
        let (min, max) = range(s, "minItems", "maxItems")?;
        let outer = std::mem::take(&mut self.following);
        let item = self.value(&s["items"], END)?;
        self.following = outer;
        let close = self.grammar.text("]", next);
        Ok(self.list("[", Vec::new(), Some(item), min, max, close))
    }

    fn object(&mut self, s: &Json, next: Place) -> Result<Place> {
        let Members { fields, other } = members(s)?;
        let outer = std::mem::take(&mut self.following);
        let json = self.notation == Notation::Json;
        let mut places = Vec::new();
        for (name, s, required) in &fields {
            let value = self.value(s, END)?;
            let value = if json { self.colon(value) } else { value };
            let name = self.name(name);
            places.push((self.grammar.text(&name, value), *required));
        }
        let other = match other {
            None => None,
            Some(s) => {
                let value = self.value(&s, END)?;
                let not = fields.iter().map(|f| f.0.as_bytes().into()).collect();
                Some(if !json {
                    self.grammar.add(Symbol::Key { not, end: b':' }, value)
                } else {
                    let value = self.colon(value);
                    // any name at all, if none is taken
                    let key = if fields.is_empty() { Symbol::Quoted { min: 0, max: ANY } } else { Symbol::Key { not, end: b'"' } };
                    let key = self.grammar.add(key, value);
                    self.grammar.text("\"", key)
                })
            }
        };
        self.following = outer;
        let close = self.grammar.text("}", next);
        Ok(self.list("{", places, other, 0, ANY, close))
    }

    fn list(&mut self, open: &str, fields: Vec<(Place, bool)>, other: Option<Place>, min: u32, max: u32, close: Place) -> Place {
        let after = self.space(END);
        let comma = self.grammar.text(",", after);
        let (between, close) = (self.space(comma), self.space(close));
        let list = self.grammar.add(Symbol::List { fields, other, between, min, max }, close);
        let list = self.space(list);
        self.grammar.text(open, list)
    }

    fn space(&mut self, next: Place) -> Place {
        if self.notation == Notation::Json { self.grammar.add(Symbol::Space, next) } else { next }
    }

    fn colon(&mut self, value: Place) -> Place {
        let value = self.space(value);
        let colon = self.grammar.text(":", value);
        self.space(colon)
    }

    /// Anything up to `mark`, and what follows it.
    fn until(&mut self, mark: &'static str, then: Place, min: u32, max: u32) -> Place {
        // the end has no place of its own to go to
        let then = if then == END { self.grammar.add(Symbol::Any(vec![END]), END) } else { then };
        self.grammar.add(Symbol::Until { marks: vec![Mark { text: mark, then: Some(then), first: false }], ends: false, min, max }, END)
    }

    fn words(&mut self, words: &[impl AsRef<str>], next: Place) -> Place {
        let ways = words.iter().map(|w| self.grammar.text(w.as_ref(), next)).collect();
        self.grammar.add(Symbol::Any(ways), END)
    }

    /// The part that `path` refers to.
    fn part(&mut self, path: &str) -> Result<Place> {
        if self.following.iter().any(|p| p == path) {
            return Err(format!("`{path}` refers to itself, and says nothing"));
        }
        if let Some(part) = self.parts.get(path) {
            return Ok(*part);
        }
        let target = self.find(path)?;
        let part = self.grammar.later();
        self.parts.insert(path.into(), part);
        self.following.push(path.into());
        let written = self.value(target, END)?;
        self.following.pop();
        self.grammar.now(part, written);
        Ok(part)
    }

    fn find(&self, path: &str) -> Result<&'a Json> {
        path.strip_prefix('#').and_then(|p| self.root.pointer(p)).ok_or_else(|| format!("`{path}` is not in the schema"))
    }

    /// Any value at all.
    fn any(&mut self) -> Result<Place> {
        if let Some(part) = self.parts.get("") {
            return Ok(*part);
        }
        let part = self.grammar.later();
        self.parts.insert(String::new(), part);
        let all = json!({"type": ["null", "boolean", "number", "string", "array", "object"]});
        let written = self.value(&all, END)?;
        self.grammar.now(part, written);
        Ok(part)
    }

    /// `s` without references at its start, and with the parts of `allOf` in it.
    fn flat(&mut self, s: &Json) -> Result<Json> {
        self.enter()?;
        let flat = if let Some(path) = s["$ref"].as_str() {
            self.flat(self.find(path)?)?
        } else if let Some(parts) = s["allOf"].as_array() {
            let mut all = without(s, "allOf");
            for p in parts {
                all = both(&all, &self.flat(p)?);
            }
            all
        } else {
            s.clone()
        };
        self.deep -= 1;
        Ok(flat)
    }

    fn written(&self, v: &Json) -> String {
        match (self.notation, v) {
            (Notation::Json, v) => python_json(v),
            (_, Json::String(s)) => format!("{QUOTE}{s}{QUOTE}"),
            (_, Json::Array(a)) => format!("[{}]", a.iter().map(|v| self.written(v)).collect::<Vec<_>>().join(",")),
            (_, Json::Object(o)) => {
                format!("{{{}}}", o.iter().map(|(k, v)| self.name(k) + &self.written(v)).collect::<Vec<_>>().join(","))
            }
            (_, v) => v.to_string(),
        }
    }

    /// A key, with Gemma's `:`.
    fn name(&self, name: &str) -> String {
        let plain = name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.$".contains(&b));
        match self.notation {
            Notation::Json => Json::from(name).to_string(),
            Notation::Gemma if plain && !name.is_empty() => format!("{name}:"),
            Notation::Gemma => format!("{QUOTE}{name}{QUOTE}:"),
        }
    }
}

/// The values that a schema gives, if it gives them.
fn values(s: &Json) -> Result<Option<Vec<&Json>>> {
    if let Some(v) = s.get("const") {
        return Ok(Some(vec![v]));
    }
    let values = s["enum"].as_array();
    if values.is_some_and(Vec::is_empty) { Err("an `enum` has no values".into()) } else { Ok(values.map(|v| v.iter().collect())) }
}

/// The schemas any of which will do, if there are several, each with what is said for all.
fn ways(s: &Json) -> Option<Vec<Json>> {
    for key in ["anyOf", "oneOf"] {
        if let Some(ways) = s[key].as_array().filter(|w| !w.is_empty()) {
            let rest = without(s, key);
            return Some(ways.iter().map(|w| both(&rest, w)).collect());
        }
    }
    let types = s["type"].as_array().filter(|t| !t.is_empty())?;
    Some(types.iter().map(|t| both(s, &json!({"type": t}))).collect())
}

/// The type of a schema, or "" if it takes any.
fn kind(s: &Json) -> Result<&str> {
    let says = |keys: &[&str]| keys.iter().any(|k| !s[*k].is_null());
    match &s["type"] {
        Json::Null if says(&["properties", "additionalProperties", "required"]) => Ok("object"),
        Json::Null if says(&["items", "minItems", "maxItems"]) => Ok("array"),
        Json::Null => Ok(""),
        Json::String(k) if ["null", "boolean", "integer", "number", "string", "array", "object"].contains(&k.as_str()) => Ok(k),
        k => Err(format!("{k} is not a type of JSON's")),
    }
}

fn range(s: &Json, least: &str, most: &str) -> Result<(u32, u32)> {
    let get = |k: &str| s[k].as_u64().map(|n| u32::try_from(n).unwrap_or(ANY));
    let (min, max) = (get(least).unwrap_or(0), get(most).unwrap_or(ANY));
    if min > max { Err(format!("`{least}` is over `{most}`")) } else { Ok((min, max)) }
}

fn members(s: &Json) -> Result<Members> {
    let named = s["properties"].as_object();
    let required: Vec<&str> = s["required"].as_array().into_iter().flatten().filter_map(Json::as_str).collect();
    let field = |(k, s): (&String, &Json)| (k.clone(), s.clone(), required.contains(&k.as_str()));
    let mut fields: Vec<_> = named.into_iter().flatten().map(field).collect();
    for k in required {
        if fields.iter().all(|f| f.0 != k) {
            if s["additionalProperties"] == false {
                return Err(format!("`{k}` is required, and it is not one of the `properties`"));
            }
            fields.push((k.into(), json!({}), true));
        }
    }
    if fields.len() > FIELDS {
        return Err(format!("an object has over {FIELDS} fields"));
    }
    // most who name some fields and say no more do not expect others
    let other = match &s["additionalProperties"] {
        Json::Null => named.is_none().then(|| json!({})),
        Json::Bool(false) => None,
        s => Some(s.clone()),
    };
    Ok(Members { fields, other })
}

/// What both schemas say, and `b` where they differ.
fn both(a: &Json, b: &Json) -> Json {
    let (Json::Object(a), Json::Object(b)) = (a, b) else { return if b.is_object() { b } else { a }.clone() };
    let mut all: Map<String, Json> = a.clone();
    for (k, v) in b {
        match (k.as_str(), all.get_mut(k), v) {
            ("properties", Some(Json::Object(have)), Json::Object(more)) => have.extend(more.clone()),
            ("required", Some(Json::Array(have)), Json::Array(more)) => have.extend(more.clone()),
            _ => drop(all.insert(k.clone(), v.clone())),
        }
    }
    Json::Object(all)
}

fn without(s: &Json, key: &str) -> Json {
    let mut s = s.clone();
    if let Some(s) = s.as_object_mut() {
        s.shift_remove(key);
    }
    s
}
