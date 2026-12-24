//! Conversations as the text that the model was trained on: its own chat template, rendered as
//! Hugging Face's `apply_chat_template` does.

use crate::reply::Dialect;
use crate::{Error, Result};
use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, ErrorKind};
use serde_json::Value as Json;
use std::path::Path;

pub struct Template {
    env: Environment<'static>,
    dialect: Dialect,
    /// What the template writes first, where it asks for it: the tokenizer does not add it.
    bos: Option<String>,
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
        Ok(Template { env, dialect: Dialect::of(&source_text), bos: None })
    }

    /// How the model writes its thoughts and calls.
    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    /// `messages` as the template wants them (`api::messages` makes them so). With `open`, the last
    /// one is an answer to go on with. `think` is for the models that can do it or not.
    pub fn render(&self, messages: &[Json], tools: Option<&Json>, open: bool, think: bool) -> Result<String> {
        let mut with = serde_json::Map::new();
        with.insert("messages".into(), messages.into());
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
        // Gemma's leaves no turn for the model after it answered and called a tool, as llama.cpp
        // finds; it opens one (common/parsers/gemma4.cpp)
        if !open && self.dialect == Dialect::Gemma && text.ends_with("<turn|>\n") {
            text.push_str("<|turn>model\n");
        }
        if open {
            let last = messages.last().and_then(|m| m["content"].as_str()).unwrap_or_default();
            let end = [last, last.trim()].iter().find_map(|l| Some(text.rfind(l)? + l.len()));
            text.truncate(end.ok_or_else(|| Error::Format("the model's chat template drops the last message".into()))?);
        }
        Ok(text)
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
