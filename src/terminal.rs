//! A conversation in the terminal.

use crate::engine::{Control, Engine, Failure, Request, Sink};
use crate::prompt::Template;
use crate::reply::{Thinking, Utf8};
use crate::sample::Sampling;
use crate::{Error, Result, sys};
use serde_json::{Value as Json, json};
use std::io::{BufRead, Write};

/// Prompt tokens from which reading them takes long enough to say so.
const LONG: usize = 200;

/// An answer as it comes: what the model thinks, if it does, and then what it says.
struct Screen<W> {
    out: W,
    bytes: Utf8,
    parts: Thinking,
    /// The last that was shown is a thought.
    thinking: bool,
    thoughts: String,
    answer: String,
}

impl<W: Write> Screen<W> {
    fn new(out: W, parts: Thinking) -> Screen<W> {
        Screen { out, bytes: Utf8::default(), parts, thinking: false, thoughts: String::new(), answer: String::new() }
    }

    fn show(&mut self, (thoughts, answer): (String, String)) -> Result<()> {
        if !thoughts.is_empty() {
            let title = if self.thinking { "" } else { "(thinking)\n" };
            write!(self.out, "{title}{thoughts}")?;
            self.thinking = true;
        }
        if !answer.is_empty() {
            let title = if self.thinking { "\n\n(the answer)\n" } else { "" };
            write!(self.out, "{title}{answer}")?;
            self.thinking = false;
        }
        self.thoughts += &thoughts;
        self.answer += &answer;
        Ok(self.out.flush()?)
    }

    /// Shows what was kept until more came: part of a character, or of what ends the thoughts.
    fn finish(&mut self) -> Result<()> {
        let parts = self.parts.feed(self.bytes.finish());
        self.show(parts)?;
        let parts = self.parts.finish();
        self.show(parts)
    }
}

impl<W: Write + Send> Sink for Screen<W> {
    fn accept(&mut self, prompt_tokens: usize, _held: usize) -> Result<()> {
        if prompt_tokens > LONG {
            eprintln!("(a conversation of {prompt_tokens} tokens: what is new is read first)");
        }
        Ok(())
    }
    fn piece(&mut self, bytes: &[u8]) -> Result<()> {
        let text = self.bytes.feed(bytes);
        let parts = self.parts.feed(&text);
        self.show(parts)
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
        let mut screen = Screen::new(std::io::stdout(), Thinking::after(&prompt, template.dialect()));
        println!();
        let sampling = Sampling { temperature, top_p: 0.9, ..Default::default() };
        let request = Request { prompt: &prompt, opening: 0, once: 0, max_tokens: usize::MAX, sampling, seed: None, guide: None };
        match engine.answer(&request, &mut screen) {
            Ok(r) => {
                screen.finish()?;
                let rate = r.made as f64 / r.time.as_secs_f64().max(1e-9);
                println!("\n\n({} tokens, {rate:.1} a second)", r.made);
                messages.push(json!({"role": "assistant", "content": screen.answer, "reasoning_content": screen.thoughts}));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reply::Dialect;

    /// What is on the screen after an answer that comes in pieces of `size` bytes.
    fn shown(dialect: Dialect, prompt: &str, answer: &str, size: usize) -> String {
        let mut screen = Screen::new(Vec::new(), Thinking::after(prompt, dialect));
        answer.as_bytes().chunks(size).for_each(|bytes| screen.piece(bytes).unwrap());
        screen.finish().unwrap();
        String::from_utf8(screen.out).unwrap()
    }

    #[test]
    fn thoughts_are_told_from_the_answer() {
        for size in [1, 5, 100] {
            let gemma = shown(Dialect::Gemma, "", "<|channel>thought\n2 más 2.<channel|>Son 4 ¡ya!", size);
            assert_eq!(gemma, "(thinking)\n2 más 2.\n\n(the answer)\nSon 4 ¡ya!");
            assert_eq!(shown(Dialect::Gemma, "", "Son 4 ¡ya!", size), "Son 4 ¡ya!");
            let qwen = shown(Dialect::Qwen, "<|im_start|>assistant\n<think>\n", "2 más 2.</think>\n\nSon 4 ¡ya!", size);
            assert_eq!(qwen, gemma);
        }
    }
}
