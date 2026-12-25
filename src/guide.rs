//! Keeps what a model writes to what was asked for: JSON that follows a schema, calls that can be
//! made, and thoughts that end. The model still chooses, among what may come next.

use crate::grammar::{END, Grammar, Mark, Place, Symbol, Walker};
use crate::reply::{Dialect, Thinking};
use crate::schema::{Notation, Schema};
use serde_json::{Value as Json, json};

const ANY: u32 = u32::MAX;

/// What an answer has to be, once the model has thought.
pub enum Answer<'a> {
    Free,
    /// JSON that follows this schema.
    Json(&'a Json),
    /// Text, calls to `tools`, or both. If not `many`, one call at most.
    Text {
        tools: &'a [Json],
        calls: Calls<'a>,
        many: bool,
    },
    JsonOrCalls {
        schema: &'a Json,
        tools: &'a [Json],
        many: bool,
    },
}

#[derive(Clone, Copy)]
pub enum Calls<'a> {
    /// The model decides, and a call that it starts is one that can be made.
    May,
    /// Nothing else, and at least one: to the tool of that name, if any.
    Must(Option<&'a str>),
    Never,
}

#[derive(Clone)]
pub struct Guide {
    /// None if any text will do.
    form: Option<Walker>,
    dialect: Dialect,
    thinking: Thinking,
    /// The tokens that it may still think.
    left: Option<usize>,
    /// Whether it has said what it has to before it ends.
    said: bool,
}

impl Guide {
    /// For the answer to `prompt`. If it may `think`, the thoughts come first and are free, up to
    /// `budget` tokens. The error says what is wrong with the schema.
    pub fn new(dialect: Dialect, prompt: &str, think: bool, budget: Option<usize>, answer: Answer) -> Result<Guide, String> {
        let thinking = Thinking::after(prompt, dialect);
        let mut g = Grammar::default();
        // where it starts, and where Gemma's thoughts may go on with a call
        let (start, call) = match answer {
            Answer::Free => return Ok(Guide { form: None, dialect, thinking, left: budget, said: true }),
            Answer::Json(schema) => (json(&mut g, schema)?, None),
            Answer::Text { calls: Calls::Never, .. } => (text(&mut g, dialect, None, think), None),
            Answer::Text { tools, calls: Calls::May, many } => {
                let c = Call::to(&mut g, dialect, tools);
                let again = if many {
                    let marks = vec![Mark { text: dialect.call(), then: Some(c.one), first: false }];
                    let more = g.add(Symbol::Until { marks, ends: true, min: 0, max: ANY }, END);
                    repeated(&mut g, more)
                } else {
                    END
                };
                let first = g.add(Symbol::Part(c.one), again);
                (text(&mut g, dialect, Some((first, c.bare)), think), Some(first))
            }
            Answer::Text { tools, calls: Calls::Must(name), many } => {
                let only: Vec<Json> = tools.iter().filter(|t| name.is_none_or(|n| t["function"]["name"] == n)).cloned().collect();
                let (start, first) = calls(&mut g, dialect, &only, many);
                (start, Some(first))
            }
            Answer::JsonOrCalls { schema, tools, many } => {
                let json = json(&mut g, schema)?;
                let (start, first) = calls(&mut g, dialect, tools, many);
                (g.add(Symbol::Any(vec![json, start]), END), Some(first))
            }
        };
        let start = if thinking.inside() || think {
            let after = g.add(Symbol::Space, start);
            let mut marks = vec![Mark { text: dialect.closes()[0], then: Some(after), first: false }];
            if dialect == Dialect::Gemma {
                marks.push(Mark { text: dialect.call(), then: call, first: false });
            }
            let thoughts = g.add(Symbol::Until { marks, ends: false, min: 0, max: ANY }, END);
            if thinking.inside() {
                thoughts
            } else {
                let open = g.text(dialect.opens(), thoughts);
                g.add(Symbol::Any(vec![start, open]), END)
            }
        } else {
            start
        };
        Ok(Guide { form: Some(Walker::new(g, start)), dialect, thinking, left: budget, said: true })
    }

    /// It may not end before it says something that can be read, thoughts apart. When a tool answers
    /// with a whole sentence, Gemma has nothing to add.
    pub fn never_empty(self) -> Guide {
        Guide { said: false, ..self }
    }

    /// Whether anything will do.
    pub fn is_free(&self) -> bool {
        self.said && self.form.is_none()
    }
    /// Whether a token of these bytes may be next.
    pub fn allows(&self, piece: &[u8]) -> bool {
        !piece.is_empty() && self.form.as_ref().is_none_or(|f| f.allows(piece))
    }
    pub fn may_end(&self) -> bool {
        self.said && self.form.as_ref().is_none_or(Walker::may_end)
    }
    /// The answer is whole, and nothing can follow it.
    pub fn over(&self) -> bool {
        self.form.as_ref().is_some_and(Walker::over)
    }
    /// A token was written.
    pub fn feed(&mut self, piece: &[u8]) {
        if let Some(f) = &mut self.form {
            f.feed(piece);
        }
        if self.left.is_some() || !self.said {
            let before = self.thinking.inside();
            let (_, text) = self.thinking.feed(&String::from_utf8_lossy(piece));
            self.said |= !text.trim().is_empty();
            if let Some(left) = self.left.as_mut().filter(|_| before && self.thinking.inside()) {
                *left = left.saturating_sub(1);
            }
        }
    }
    /// What has to be written now, because it has thought all it may.
    pub fn due(&self) -> Option<&'static str> {
        (self.left == Some(0) && self.thinking.inside()).then(|| self.dialect.stops_thinking())
    }
}

fn json(g: &mut Grammar, schema: &Json) -> Result<Place, String> {
    Schema::new(g, schema, Notation::Json).whole(END)
}

/// Any number of `part`.
fn repeated(g: &mut Grammar, part: Place) -> Place {
    g.add(Symbol::List { fields: Vec::new(), other: Some(part), between: END, min: 0, max: ANY }, END)
}

/// Text that may end anywhere, up to a call: what follows its mark, and what follows Qwen's when it
/// leaves out the first. None if there may be no calls.
fn text(g: &mut Grammar, dialect: Dialect, call: Option<(Place, Place)>, think: bool) -> Place {
    let mut marks = vec![Mark { text: dialect.call(), then: call.map(|c| c.0), first: false }];
    if dialect == Dialect::Gemma && !think {
        // after what a tool answered its template does not say that it may not think
        marks.push(Mark { text: "<|channel>", then: None, first: false });
    }
    if dialect == Dialect::Qwen {
        marks.push(Mark { text: "<function=", then: call.map(|c| c.1), first: true });
    }
    g.add(Symbol::Until { marks, ends: true, min: 0, max: ANY }, END)
}

/// Calls and nothing else: where they start, and the same after the first mark.
fn calls(g: &mut Grammar, dialect: Dialect, tools: &[Json], many: bool) -> (Place, Place) {
    let one = Call::to(g, dialect, tools).one;
    let again = if many {
        let more = g.text(dialect.call(), one);
        let more = if dialect == Dialect::Gemma { more } else { g.add(Symbol::Space, more) };
        repeated(g, more)
    } else {
        END
    };
    let first = g.add(Symbol::Part(one), again);
    (g.text(dialect.call(), first), first)
}

/// A call to one of the tools, as its dialect writes it.
struct Call {
    /// What follows the mark of a call.
    one: Place,
    /// What follows `<function=`, for the models that leave the mark out: they may write its end.
    bare: Place,
}

impl Call {
    fn to(g: &mut Grammar, dialect: Dialect, tools: &[Json]) -> Call {
        let ways = tools.iter().map(|t| {
            let (f, any) = (t.get("function").unwrap_or(t), json!({"type": "object"}));
            let name = f["name"].as_str().unwrap_or_default();
            let mut arguments = |schema: &Json| match dialect {
                Dialect::Qwen => {
                    let end = g.text("</function>", END);
                    let rest = Schema::new(g, schema, Notation::Json).parameters(end)?;
                    Ok::<_, String>(g.text(&format!("{name}>\n"), rest))
                }
                Dialect::QwenJson => {
                    let end = g.text("}\n</tool_call>", END);
                    let rest = Schema::new(g, schema, Notation::Json).arguments(end)?;
                    Ok(g.text(&format!("\n{{\"name\": {}, \"arguments\": ", f["name"]), rest))
                }
                Dialect::Gemma => {
                    let end = g.text("<tool_call|>", END);
                    let rest = Schema::new(g, schema, Notation::Gemma).arguments(end)?;
                    Ok(g.text(&format!("call:{name}"), rest))
                }
            };
            // one that cannot be kept may be called with anything, as if it said nothing
            arguments(&f["parameters"]).or_else(|_| arguments(&any)).expect("any object can be kept")
        });
        let ways = ways.collect();
        let any = g.add(Symbol::Any(ways), END);
        if dialect != Dialect::Qwen {
            return Call { one: any, bare: any };
        }
        let end = g.text("\n</tool_call>", END);
        let wrapped = g.add(Symbol::Part(any), end);
        let end = g.text("</tool_call>", END);
        let end = g.add(Symbol::Space, end);
        let end = g.add(Symbol::Any(vec![END, end]), END);
        Call { one: g.text("\n<function=", wrapped), bare: g.add(Symbol::Part(any), end) }
    }
}
