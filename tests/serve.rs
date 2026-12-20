//! The program as colibri starts it: its frames on stdout, the requests on stdin.
mod common;
use common::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Engine {
    child: Child,
    input: Option<ChildStdin>,
    out: BufReader<ChildStdout>,
}

#[derive(Debug, Default)]
struct Reply {
    text: Vec<u8>,
    /// The kinds of the lines, DATA once.
    order: Vec<String>,
    /// The last line: DONE or ERROR.
    end: String,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Engine {
    fn spawn(dir: &Path, env: &[(&str, &str)]) -> Engine {
        let mut c = Command::new(env!("CARGO_BIN_EXE_colibri-rs"));
        // as openai_server.py does: the cache size is the only argument
        c.arg("8").env("SNAP", dir).env("SERVE", "1").env("SERVE_BATCH", "1").env("RAM_GB", "1").env("Q36_MAXT", "600");
        c.envs(env.iter().copied()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = c.spawn().unwrap();
        let input = child.stdin.take();
        let out = BufReader::new(child.stdout.take().unwrap());
        Engine { child, input, out }
    }
    fn start(dir: &Path) -> Engine {
        let mut e = Engine::spawn(dir, &[]);
        while !e.line().starts_with("EMAP") {}
        e
    }
    fn line(&mut self) -> String {
        let mut b = Vec::new();
        self.out.read_until(b'\n', &mut b).unwrap();
        assert_eq!(b.pop(), Some(b'\n'), "the engine ended");
        String::from_utf8(b).unwrap()
    }
    fn send(&mut self, s: &str) {
        self.input.as_mut().unwrap().write_all(s.as_bytes()).unwrap();
    }
    fn submit(&mut self, id: u32, tokens: usize, text: &str) {
        self.send(&format!("SUBMIT {id} 0 {} {tokens} 0 1\n{text}\n", text.len()));
    }
    /// The frames up to the end of request `id`.
    fn reply(&mut self, id: u32) -> Reply {
        let mut r = Reply::default();
        loop {
            let line = self.line();
            let f: Vec<&str> = line.split(' ').collect();
            if f[0] == "DATA" {
                let mut b = vec![0; f[2].parse::<usize>().unwrap() + 1];
                self.out.read_exact(&mut b).unwrap();
                assert_eq!(b.pop(), Some(b'\n'));
                r.text.extend(b);
            }
            if f[0] != "DATA" || r.order.last().is_none_or(|l| l != "DATA") {
                r.order.push(f[0].into());
            }
            if (f[0] == "DONE" || f[0] == "ERROR") && f[1] == id.to_string() {
                r.end = line;
                return r;
            }
        }
    }
    fn ask(&mut self, id: u32, tokens: usize, text: &str) -> Reply {
        self.submit(id, tokens, text);
        self.reply(id)
    }
    /// No more requests: whatever is left to say, and whether it ended well.
    fn close(mut self) -> (String, bool) {
        self.input = None;
        let mut s = String::new();
        self.out.read_to_string(&mut s).unwrap();
        (s, self.child.wait().unwrap().success())
    }
}

#[test]
fn handshake_order() {
    let mut e = Engine::spawn(&fixture(), &[]);
    assert_eq!(e.line(), "\x01\x01READY\x01\x01");
    assert_eq!(e.line(), "CAPS vision=0 concurrent=1");
    assert!(e.line().starts_with("STAT 0 0.00 0.0 "));
    assert_eq!(e.line(), format!("EMAP 2 8 {}", "00".repeat(16)));
    assert_eq!(e.close(), (String::new(), true));
}

/// What colibri's C engine answers to the same two requests.
#[test]
fn data_matches_c_transcript() {
    let mut e = Engine::start(&fixture());
    let r = e.ask(1, 4, "Hi");
    assert_eq!(String::from_utf8(r.text).unwrap(), "<unused430>".repeat(4));
    assert_eq!(r.order, ["ACCEPT", "DATA", "HITS", "PROF", "DONE"]);
    let f: Vec<&str> = r.end.split(' ').collect();
    assert_eq!((f[1], f[2], f[3], f[7], f[8]), ("1", "STAT", "4", "2", "1"));
    assert!(e.line().starts_with("EMAP 2 8 "));
    let r = e.ask(2, 4, "Hello");
    assert_eq!(String::from_utf8(r.text).unwrap(), "<unused445><unused454>".repeat(2));
}

#[test]
fn hits_are_the_experts_of_the_turn() {
    let mut e = Engine::start(&fixture());
    e.submit(1, 4, "Hi");
    let hits = std::iter::repeat_with(|| e.line()).find(|l| l.starts_with("HITS")).unwrap();
    assert_eq!(hits, "HITS 2 8 f043");
}

#[test]
fn second_turn_reuses_prefix() {
    let long = "Hi there, this is a conversation. ".repeat(8);
    let next = format!("{long}And now it goes on");
    let fresh = Engine::start(&fixture()).ask(1, 12, &next);
    let mut e = Engine::start(&fixture());
    e.ask(1, 3, &long);
    let again = e.ask(2, 12, &next);
    assert_eq!(again.text, fresh.text);
    // a shorter one after it, and the same one twice
    let want = Engine::start(&fixture()).ask(1, 5, "Hi");
    assert_eq!(e.ask(3, 5, "Hi").text, want.text);
    assert_eq!(e.ask(4, 5, "Hi").text, want.text);
}

#[test]
fn context_exceeded_and_clamped() {
    let mut e = Engine::start(&fixture());
    let r = e.ask(1, 4, &"a b c d e f g h ".repeat(200));
    assert!(r.end.starts_with("ERROR 1 CONTEXT_EXCEEDED prompt_tokens="), "{}", r.end);
    assert_eq!(r.order, ["ERROR"]);
    // a ceiling above the context is not an error: the answer ends with it
    let r = e.ask(2, 100_000, "Hi");
    assert!(r.end.starts_with("DONE 2 STAT 598 "), "{}", r.end);
    assert!(r.end.ends_with(" 2 1"), "{}", r.end);
}

#[test]
fn bad_frames_then_valid_request() {
    let mut e = Engine::start(&fixture());
    for (frame, want) in [
        ("SUBMIT 1 0 x 4 0 1\n", "ERROR 1 BAD_REQUEST"),
        ("SUBMIT 1 0 2 0 0 1\nHi\n", "ERROR 1 BAD_REQUEST"),
        ("SUBMIT 1 0 2 4 nan 1\nHi\n", "ERROR 1 BAD_REQUEST"),
        ("SUBMIT 1 0 2 4 0 1 what=1\nHi\n", "ERROR 1 BAD_REQUEST"),
        ("SUBMIT 1 1 2 4 0 1\nHi\n", "ERROR 1 invalid cache slot"),
        ("SUBMIT 1 0 0 4 0 1\n\n", "ERROR 1 EMPTY_PROMPT"),
        ("SUBMIT 1 0 2 4 0 1 logprobs=5\nHi\n", "ERROR 1 NOT_SUPPORTED"),
        ("SUBMIT 1 0 2 4 0 1 3\nHigbn\n", "ERROR 1 NOT_SUPPORTED"),
        ("IMAGE 1 4 1 1\nabcd\n", "ERROR 1 NOT_SUPPORTED"),
        ("DECIDE 1 0 2\n{}\n", "ERROR 1 NOT_SUPPORTED"),
        ("CANCEL 7\n", "ERROR 7 NOT_FOUND"),
        ("SUBMIT\n", "ERROR 0 BAD_REQUEST"),
    ] {
        e.send(frame);
        let got = std::iter::repeat_with(|| e.line()).find(|l| !l.starts_with("EMAP")).unwrap();
        assert!(got.starts_with(want), "{frame:?}: {got}");
    }
    e.send(&format!("SUBMIT 1 {}\n", "9 ".repeat(5000)));
    assert_eq!(e.line(), "ERROR 1 BAD_REQUEST");
    let big = 5 << 20;
    e.send(&format!("SUBMIT 1 0 {big} 4 0 1\n{}\n", "a".repeat(big)));
    assert!(e.line().starts_with("ERROR 1 BAD_REQUEST"));
    e.send("WHATEVER 1 2 3\n\nSUBMIT 1 0 2 4 0 1 pin=1\nHi\n");
    assert!(e.reply(1).end.starts_with("DONE 1 STAT 4 "));
}

#[test]
fn not_utf8_is_refused() {
    let mut e = Engine::start(&fixture());
    e.input.as_mut().unwrap().write_all(b"SUBMIT 1 0 2 4 0 1\n\xff\xfe\n").unwrap();
    assert!(e.line().starts_with("ERROR 1 BAD_REQUEST"));
}

#[test]
fn cancel_and_stop() {
    let mut e = Engine::start(&fixture());
    let prompt = "Hi there, all of you. ".repeat(15);
    // written together: the cancel is there when the prompt starts
    e.send(&format!("SUBMIT 1 0 {} 50 0 1\n{prompt}\nCANCEL 1\n", prompt.len()));
    let r = e.reply(1);
    assert_eq!(r.end, "ERROR 1 CANCELLED");
    for (id, word) in [(2, "CANCEL"), (3, "STOP")] {
        e.submit(id, 590, "Hi");
        while !e.line().starts_with("DATA") {}
        e.line();
        e.send(&format!("{word} {id}\n"));
        let r = e.reply(id);
        if word == "STOP" {
            assert!(r.end.starts_with("DONE 3 STAT ") && r.end.ends_with(" 2 0"), "{}", r.end);
        } else {
            assert_eq!(r.end, "ERROR 2 CANCELLED");
        }
    }
    // and neither leaves anything behind
    assert_eq!(e.ask(4, 4, "Hi").text, "<unused430>".repeat(4).as_bytes());
}

#[test]
fn requests_wait_their_turn() {
    let mut e = Engine::start(&fixture());
    e.submit(1, 400, "Hi");
    e.submit(2, 4, "Hello");
    e.submit(3, 4, "Hi");
    e.send("CANCEL 2\n");
    let r = e.reply(1);
    assert!(r.end.starts_with("DONE 1 STAT 400 "));
    assert!(r.order.contains(&"ERROR".to_string()), "2 is answered at once");
    assert!(e.reply(3).end.starts_with("DONE 3 STAT 4 "));
}

#[test]
fn eof_finishes_in_flight() {
    let mut e = Engine::start(&fixture());
    e.submit(1, 100, "Hi");
    e.submit(2, 4, "Hello");
    let (rest, ok) = e.close();
    assert!(rest.contains("\nDONE 1 STAT 100 ") && rest.contains("\nDONE 2 STAT 4 ") && ok);
}

#[test]
fn oversized_token_id_is_an_error() {
    let dir = edited("serve-token", |_| ());
    let path = dir.0.join("tokenizer.json");
    let mut t: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut extra = t["added_tokens"][0].clone();
    (extra["id"], extra["content"]) = (600.into(), "<|far|>".into());
    t["added_tokens"].as_array_mut().unwrap().push(extra);
    t["model"]["vocab"]["<|far|>"] = 600.into();
    std::fs::write(&path, t.to_string()).unwrap();
    let mut e = Engine::start(&dir.0);
    let r = e.ask(1, 4, "Hi<|far|>");
    assert!(r.end.starts_with("ERROR 1 token 600"), "{}", r.end);
    assert!(e.ask(2, 4, "Hi").end.starts_with("DONE"));
}

#[test]
fn disk_error_fails_only_that_request() {
    let dir = edited("serve-disk", |_| ());
    let path = dir.0.join("model.colibri.gguf");
    let whole = std::fs::read(&path).unwrap();
    let mut e = Engine::start(&dir.0);
    // in place: the engine keeps the file open
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    file.set_len(0).unwrap();
    let r = e.ask(1, 4, "Hi");
    assert!(r.end.starts_with("ERROR 1 "), "{}", r.end);
    (&file).write_all(&whole).unwrap();
    assert_eq!(e.ask(2, 4, "Hi").text, "<unused430>".repeat(4).as_bytes());
}

#[test]
fn load_failure_prints_load_fail() {
    for (dir, ram, want) in [(Path::new("/nowhere").to_path_buf(), "1", "LOAD_FAIL kind=io "), (fixture(), "0.1", "LOAD_FAIL kind=nomem ")]
    {
        let (said, ok) = Engine::spawn(&dir, &[("RAM_GB", ram)]).close();
        assert!(said.starts_with(want) && said.lines().count() == 1, "{said}");
        assert!(!ok);
    }
}

#[test]
fn only_the_mux_protocol() {
    let (said, ok) = Engine::spawn(&fixture(), &[("SERVE_BATCH", "0")]).close();
    assert!(said.starts_with("LOAD_FAIL kind=unsupported ") && !ok, "{said}");
}

/// The text repeats itself, so it is written with guesses; what is kept of it must still be right.
#[test]
fn guesses_leave_the_conversation_right() {
    let mut e = Engine::start(&fixture());
    let first = e.ask(1, 120, "Hi");
    assert!(first.end.starts_with("DONE 1 STAT 120 "));
    let next = format!("Hi{} and more", String::from_utf8(first.text).unwrap());
    let fresh = Engine::start(&fixture()).ask(2, 60, &next);
    assert_eq!(e.ask(2, 60, &next).text, fresh.text);
    assert_eq!(e.ask(3, 60, &next).text, fresh.text);
}
