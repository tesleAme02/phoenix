//! A conversation in the terminal.

use crate::engine::{Control, Engine, Failure, Request, Sink};
use crate::prompt::Template;
use crate::reply::Thinking;
use crate::sample::Sampling;
use crate::{Error, Result, sys};
use serde_json::{Value as Json, json};
use std::io::{BufRead, Write};

/// Prompt tokens from which reading them takes long enough to say so.
const LONG: usize = 200;

struct Screen<'a> {
    answer: &'a mut Vec<u8>,
}

impl Sink for Screen<'_> {
    fn accept(&mut self, prompt_tokens: usize, _held: usize) -> Result<()> {
        if prompt_tokens > LONG {
            eprintln!("(a conversation of {prompt_tokens} tokens: what is new is read first)");
        }
        Ok(())
    }
    fn piece(&mut self, bytes: &[u8]) -> Result<()> {
        self.answer.extend(bytes);
        let mut out = std::io::stdout().lock();
        out.write_all(bytes)?;
        Ok(out.flush()?)
    }
    fn control(&mut self) -> Result<Option<Control>> {
        Ok(sys::interrupted().then_some(Control::Stop))
    }
}

/// Talks until the input ends or `:q`.
pub fn chat(engine: &mut Engine, template: &Template, system: Option<&str>, temperature: f32, think: bool) -> Result<()> {
    let start: Vec<Json> = system.map(|s| json!({"role": "system", "content": s})).into_iter().collect();
    let mut messages = start.clone();
    let mut input = std::io::stdin().lock();
    println!("Write and press Enter. Ctrl-C stops an answer, :new starts another conversation, :q leaves.");
    loop {
        print!("\n> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        sys::on_interrupt(sys::OnInterrupt::Leave);
        if input.read_line(&mut line)? == 0 {
            println!();
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            ":q" | ":quit" | ":exit" => return Ok(()),
            ":new" | ":reset" => {
                messages = start.clone();
                println!("A new conversation.");
                continue;
            }
            text => messages.push(json!({"role": "user", "content": text})),
        }
        sys::on_interrupt(sys::OnInterrupt::Remember);
        let prompt = template.render(&messages, None, false, think)?;
        let mut answer = Vec::new();
        println!();
        let sampling = Sampling { temperature, top_p: 0.9, ..Default::default() };
        let request = Request { prompt: &prompt, opening: 0, once: 0, max_tokens: usize::MAX, sampling, seed: None, guide: None };
        match engine.answer(&request, &mut Screen { answer: &mut answer }) {
            Ok(r) => {
                let rate = r.made as f64 / r.time.as_secs_f64().max(1e-9);
                println!("\n\n({} tokens, {rate:.1} a second)", r.made);
                let mut parts = Thinking::after(&prompt, template.dialect());
                let (first, last) = (parts.feed(&String::from_utf8_lossy(&answer)), parts.finish());
                messages.push(json!({"role": "assistant", "content": first.1 + &last.1, "reasoning_content": first.0 + &last.0}));
            }
            Err(Failure::ContextExceeded { prompt, context }) => {
                messages.pop();
                println!(
                    "The conversation has {prompt} tokens and {context} fit. Start another with :new, or run phoenix with a larger --ctx."
                );
            }
            Err(Failure::Engine(e)) => {
                messages.pop();
                println!("\nThe answer failed: {e}");
            }
            Err(Failure::Sink(e)) => return Err(e),
            Err(Failure::EmptyPrompt) => return Err(Error::Format("the model's chat template gives no text".into())),
        }
    }
}
