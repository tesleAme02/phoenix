//! Conversations as the text that the model was trained on: its own chat template, rendered as
//! Hugging Face's `apply_chat_template` does.

use crate::reply::Dialect;
use crate::{Error, Result};
use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, ErrorKind};
use serde_json::{Value as Json, json};
use std::path::Path;

pub struct Template {
    env: Environment<'static>,
    dialect: Dialect,
    /// What the template writes first, where it asks for it: the tokenizer does not add it.
    bos: Option<String>,
    /// It writes a system message wherever it is. Qwen3.5's refuses one that is not the first, and
    /// Qwen3.6's leaves it out.
    places: bool,
}

impl Template {
    /// The model's, or None if it has none.
    pub fn load(dir: &Path) -> Result<Option<Template>> {
        let path = dir.join("tokenizer_config.json");
        let config: Json = serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        let source = match &config["chat_template"] {
            Json::String(s) => s.clone(),
            // several, by name
            Json::Array(a) => match a.iter().find(|t| t["name"] == "default").and_then(|t| t["template"].as_str()) {
                Some(s) => s.into(),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let mut template = Template::new(source)?;
        template.bos = config["bos_token"].as_str().map(str::to_string);
        Ok(Some(template))
    }

    pub fn new(source: String) -> Result<Template> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_formatter(|out, _, v| {
            let text = if v.is_undefined() { String::new() } else { python(v, false) };
            out.write_str(&text).map_err(minijinja::Error::from)
        });
        env.add_filter("string", |v: Value| python(&v, false));
        env.add_filter("tojson", |v: Value, options: Kwargs| {
            // spaces are all they change
            for name in ["indent", "ensure_ascii", "separators"] {
                let _: Option<Value> = options.get(name)?;
            }
            options.assert_all_used()?;
            let json = serde_json::to_value(&v).map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(Value::from_safe_string(python_json(&json)))
        });
        env.add_function("raise_exception", |m: String| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, m))
        });
        let source_text = source.clone();
        env.add_template_owned("chat", source).map_err(|e| Error::Format(format!("the model's chat template: {e:#}")))?;
        let mut template = Template { env, dialect: Dialect::of(&source_text), bos: None, places: true };
        let roles = ["system", "system", "user", "assistant", "system", "user"];
        let talk: Vec<Json> = roles.iter().enumerate().map(|(i, r)| json!({"role": r, "content": format!("({i})")})).collect();
        let written = template.render(&talk, None, false, false).unwrap_or_default();
        let at: Vec<_> = (0..roles.len()).map(|i| written.find(&format!("({i})"))).collect();
        template.places = at.is_sorted() && at.iter().all(Option::is_some);
        Ok(template)
    }

    /// How the model writes its thoughts and calls.
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    /// Tells the model something at the end of `messages`, where all that comes before stays as it was
    /// read. The best place is a message of the system's own: at the end of what a tool answered,
    /// Gemma takes it for part of the answer.
    pub fn note(&self, messages: &mut Vec<Json>, note: &str) {
        if self.places {
            messages.push(json!({"role": "system", "content": note}));
        } else if let Some(m) = messages.iter_mut().rev().find(|m| m["role"] != "assistant") {
            m["content"] = format!("{}\n\n{note}", m["content"].as_str().unwrap_or_default()).into();
        }
    }

    /// `messages` as the template wants them (`api::messages` makes them so). With `open`, the last
    /// one is an answer to go on with. `think` is for the models that can do it or not.
    pub fn render(&self, messages: &[Json], tools: Option<&Json>, open: bool, think: bool) -> Result<String> {
        let mut with = serde_json::Map::new();
        // Gemma's writes a message's text after its calls and what the tools answered, but Gemma said it
        // before: with "Now I will edit it" as the last thing it reads, it edits again. As a message of
        // its own the text goes first, and the template joins the two in one turn.
        let apart: Vec<Json>;
        let messages = if self.dialect == Dialect::Gemma {
            apart = messages.iter().flat_map(text_first).collect();
            &apart[..]
        } else {
            messages
        };
        let system = |m: &&Json| m["role"] == "system";
        if self.places || !messages.iter().skip(1).any(|m| system(&m)) {
            with.insert("messages".into(), messages.into());
        } else {
            // all of them in the first, where the template takes them
            let text: Vec<&str> = messages.iter().filter(system).filter_map(|m| m["content"].as_str()).collect();
            let first = json!({"role": "system", "content": text.join("\n\n")});
            with.insert("messages".into(), std::iter::once(&first).chain(messages.iter().filter(|m| !system(m))).cloned().collect());
        }
        with.insert("add_generation_prompt".into(), (!open).into());
        with.insert("enable_thinking".into(), think.into());
        if let Some(bos) = &self.bos {
            with.insert("bos_token".into(), bos.as_str().into());
        }
        if let Some(tools) = tools {
            with.insert("tools".into(), tools.clone());
        }
        let bad = |e: minijinja::Error| {
            Error::Format(format!("the model's chat template: {}", e.detail().unwrap_or("it cannot write this conversation")))
        };
        let mut text = self.env.get_template("chat").and_then(|t| t.render(Value::from_serialize(&with))).map_err(bad)?;
        if open {
            let last = messages.last().and_then(|m| m["content"].as_str()).unwrap_or_default();
            let end = [last, last.trim()].iter().find_map(|l| Some(text.rfind(l)? + l.len()));
            text.truncate(end.ok_or_else(|| Error::Format("the model's chat template drops the last message".into()))?);
        }
        Ok(text)
    }
}

/// A message with text and calls as two: the text, and the calls.
fn text_first(m: &Json) -> Vec<Json> {
    let mut text = m.clone();
    match text.as_object_mut().and_then(|t| t.shift_remove("tool_calls")) {
        Some(calls) if m["content"] != "" => vec![text, json!({"role": "assistant", "content": "", "tool_calls": calls})],
        _ => vec![m.clone()],
    }
}

/// What Python's `str` gives, and its `repr` for what is inside a list or a dictionary.
fn python(v: &Value, inside: bool) -> String {
    match v.kind() {
        ValueKind::Bool => if v.is_true() { "True" } else { "False" }.into(),
        ValueKind::None | ValueKind::Undefined => "None".into(),
        ValueKind::String if inside => {
            let s = v.to_string();
            let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
            let s = s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t").replace('\r', "\\r");
            format!("{quote}{}{quote}", if quote == '\'' { s.replace('\'', "\\'") } else { s })
        }
        ValueKind::Seq => {
            let items: Vec<String> = v.try_iter().into_iter().flatten().map(|v| python(&v, true)).collect();
            format!("[{}]", items.join(", "))
        }
        ValueKind::Map => {
            let items = v.try_iter().into_iter().flatten();
            let items: Vec<String> =
                items.map(|k| format!("{}: {}", python(&k, true), python(&v.get_item(&k).unwrap_or_default(), true))).collect();
            format!("{{{}}}", items.join(", "))
        }
        _ => v.to_string(),
    }
}

/// What Python's `json.dumps(v, ensure_ascii=False)` gives.
pub fn python_json(v: &Json) -> String {
    match v {
        Json::Array(a) => format!("[{}]", a.iter().map(python_json).collect::<Vec<_>>().join(", ")),
        Json::Object(o) => {
            let items: Vec<String> = o.iter().map(|(k, v)| format!("{}: {}", Json::from(k.as_str()), python_json(v))).collect();
            format!("{{{}}}", items.join(", "))
        }
        v => v.to_string(),
    }
}
