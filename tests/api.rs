//! The server, over the network as its clients use it.
mod common;
use common::*;
use phoenix::api::{Server, Settings, load};
use phoenix::key::Keys;
use phoenix::model::Options;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// ChatML, with the tools first and the calls to them written as the model writes them.
const TEMPLATE: &str = "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}\
{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }} {{ c.function.arguments | tojson }}</tool_call>{% endfor %}<|im_end|>\n\
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn settings() -> Settings {
    Settings { id: "tiny".into(), key: None, keys: None, hosts: vec!["my.lan".into()], origins: vec!["http://page.test".into()] }
}

fn start(name: &str, context: usize, settings: Settings) -> SocketAddr {
    start_with(name, context, settings, TEMPLATE)
}

fn start_with(name: &str, context: usize, settings: Settings, template: &str) -> SocketAddr {
    // one that never ends by itself: how long an answer takes is not left to chance
    start_as(name, context, settings, template, json!({}))
}

fn start_as(name: &str, context: usize, settings: Settings, template: &str, generation: Value) -> SocketAddr {
    start_in(edited(name, |_| ()), context, settings, template, generation)
}

fn start_in(dir: Edited, context: usize, settings: Settings, template: &str, generation: Value) -> SocketAddr {
    std::fs::write(dir.0.join("tokenizer_config.json"), json!({"chat_template": template}).to_string()).unwrap();
    std::fs::write(dir.0.join("generation_config.json"), generation.to_string()).unwrap();
    let (mut engine, template) = load(&dir.0, &Options { ram: 1 << 30, context, chunk: 64, threads: 2, readers: 2 }).unwrap();
    engine.shelve(dir.0.join("shelf"), 1 << 30);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = Arc::new(Server::new(engine, template, settings));
    std::thread::spawn(move || {
        let _dir = dir;
        server.run(listener)
    });
    address
}

fn send(to: SocketAddr, bytes: &[u8]) -> String {
    let mut s = TcpStream::connect(to).unwrap();
    s.write_all(bytes).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn raw(method: &str, path: &str, headers: &str, body: &str) -> Vec<u8> {
    let host = if headers.contains("Host:") { "" } else { "Host: localhost\r\n" };
    format!("{method} {path} HTTP/1.1\r\n{host}{headers}Content-Length: {}\r\n\r\n{body}", body.len()).into_bytes()
}

fn status(answer: &str) -> u16 {
    answer.split(' ').nth(1).unwrap().parse().unwrap()
}

fn body(answer: &str) -> Value {
    serde_json::from_str(answer.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn post(to: SocketAddr, path: &str, mut b: Value) -> (u16, Value) {
    if b.get("model").is_none() {
        b["model"] = "tiny".into();
    }
    let a = send(to, &raw("POST", path, "", &b.to_string()));
    (status(&a), body(&a))
}

/// The events of a stream, with their names if they have them.
fn stream(to: SocketAddr, path: &str, mut b: Value) -> Vec<(String, Value)> {
    b["model"] = "tiny".into();
    b["stream"] = true.into();
    let a = send(to, &raw("POST", path, "", &b.to_string()));
    let (head, events) = a.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200") && head.contains("text/event-stream"), "{a}");
    let one = |e: &str| {
        let (name, data) = e.strip_prefix("event: ").map_or(("", e), |e| e.split_once('\n').unwrap());
        let data = data.strip_prefix("data: ").unwrap();
        (name.to_string(), if data == "[DONE]" { Value::Null } else { serde_json::from_str(data).unwrap() })
    };
    events.trim_end().split("\n\n").map(one).collect()
}

fn hello() -> Value {
    json!([{"role": "user", "content": "Hi"}])
}

#[test]
fn the_same_answer_whole_and_in_pieces() {
    let to = start("api-same", 600, settings());
    let ask = json!({"messages": hello(), "max_tokens": 12, "temperature": 0});
    let (s, whole) = post(to, "/v1/chat/completions", ask.clone());
    let text = whole["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!((s, &whole["object"], &whole["choices"][0]["finish_reason"]), (200, &json!("chat.completion"), &json!("length")));
    assert_eq!(whole["usage"]["completion_tokens"], 12);
    assert_eq!(whole["usage"]["total_tokens"], whole["usage"]["prompt_tokens"].as_u64().unwrap() + 12);
    assert!(!text.is_empty());

    let mut ask = ask;
    ask["stream_options"] = json!({"include_usage": true});
    let events = stream(to, "/v1/chat/completions", ask);
    let choice = |e: &(String, Value)| e.1["choices"][0].clone();
    assert_eq!(choice(&events[0])["delta"], json!({"role": "assistant", "content": ""}));
    let joined: String = events.iter().filter_map(|e| choice(e)["delta"]["content"].as_str().map(str::to_string)).collect();
    assert_eq!(joined, text);
    let n = events.len();
    assert_eq!(events[n - 1].1, Value::Null);
    assert_eq!((&events[n - 2].1["usage"]["total_tokens"], &events[n - 2].1["choices"]), (&whole["usage"]["total_tokens"], &json!([])));
    assert_eq!(choice(&events[n - 3])["finish_reason"], "length");

    // Anthropic's, of the same conversation
    let ask = json!({"messages": hello(), "max_tokens": 12, "temperature": 0});
    let (s, a) = post(to, "/v1/messages", ask.clone());
    assert_eq!((s, &a["content"], &a["stop_reason"]), (200, &json!([{"type": "text", "text": text}]), &json!("max_tokens")));
    // what it had read before is told apart
    let read = |u: &Value| u["input_tokens"].as_u64().unwrap() + u["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!((read(&a["usage"]), &a["usage"]["output_tokens"]), (whole["usage"]["prompt_tokens"].as_u64().unwrap(), &json!(12)));
    let events = stream(to, "/v1/messages", ask.clone());
    let names: Vec<&str> = events.iter().map(|e| &e.0[..]).filter(|n| *n != "content_block_delta").collect();
    assert_eq!(names, ["message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"]);
    assert!(events.iter().all(|e| e.1["type"] == e.0));
    assert_eq!(events.iter().filter_map(|e| e.1["delta"]["text"].as_str()).collect::<String>(), text);
    let (_, n) = post(to, "/v1/messages/count_tokens", json!({"messages": hello()}));
    assert_eq!(n["input_tokens"], whole["usage"]["prompt_tokens"]);

    // and as plain text
    let prompt = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    let ask = json!({"prompt": prompt, "max_tokens": 12, "temperature": 0});
    let (_, t) = post(to, "/v1/completions", ask.clone());
    assert_eq!((&t["object"], t["choices"][0]["text"].as_str()), (&json!("text_completion"), Some(text)));
    let events = stream(to, "/v1/completions", ask);
    assert_eq!(events.iter().filter_map(|e| e.1["choices"][0]["text"].as_str()).collect::<String>(), text);
}

#[test]
fn stops_and_seeds() {
    let to = start("api-stops", 600, settings());
    let ask = |more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 40, "temperature": 0});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(to, "/v1/chat/completions", b).1["choices"][0].clone()
    };
    let text = ask(json!({}))["message"]["content"].as_str().unwrap().to_string();
    // cut inside of a token
    let stop = &text[text.len() / 2..][..4];
    let cut = ask(json!({"stop": [stop, "never"]}));
    assert_eq!((cut["message"]["content"].as_str().unwrap(), &cut["finish_reason"]), (text.split(stop).next().unwrap(), &json!("stop")));
    let (_, a) = post(to, "/v1/messages", json!({"messages": hello(), "max_tokens": 40, "temperature": 0, "stop_sequences": [stop]}));
    assert_eq!((&a["stop_reason"], &a["stop_sequence"]), (&json!("stop_sequence"), &json!(stop)));

    let hot = |seed: i64| ask(json!({"temperature": 2, "top_p": 1, "seed": seed}))["message"]["content"].clone();
    assert_eq!(hot(-5), hot(-5));
    assert_ne!(hot(1), hot(2));
}

#[test]
fn bad_requests_say_what_is_wrong() {
    let to = start("api-bad", 100, settings());
    let tool = json!({"type": "function", "function": {"name": "f"}});
    for (more, param) in [
        (json!({"messages": []}), "messages"),
        (json!({"messages": [{"role": "robot", "content": "x"}]}), "messages.0.role"),
        (json!({"messages": [{"role": "user", "content": 5}]}), "messages.0.content"),
        (json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}), "messages.0.content"),
        (json!({"messages": ["x"]}), "messages.0.role"),
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"max_completion_tokens": "9"}), "max_completion_tokens"),
        (json!({"temperature": 2.5}), "temperature"),
        (json!({"top_p": 0}), "top_p"),
        (json!({"n": 2}), "n"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"functions": [{"name": "f"}]}), "functions"),
        (json!({"web_search_options": {}}), "web_search_options"),
        (json!({"stop": ["a", ""]}), "stop"),
        (json!({"stop": 5}), "stop"),
        (json!({"stop": ["a", 5]}), "stop"),
        (json!({"stream": "yes"}), "stream"),
        (json!({"seed": 1.5}), "seed"),
        (json!({"tools": {}}), "tools"),
        (json!({"tools": [{"function": {}}]}), "tools.0"),
        (json!({"tools": [{"function": {"name": "f", "parameters": {"required": [1]}}}]}), "tools.0"),
        (json!({"tool_choice": "required"}), "tool_choice"),
        (json!({"tools": [tool], "tool_choice": {"function": {"name": "g"}}}), "tool_choice"),
        (json!({"response_format": {"type": "xml"}}), "response_format"),
        (json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/none"}}}}), "response_format"),
        (json!({"response_format": {"type": "json_schema", "json_schema": {"schema": 5}}}), "response_format"),
        (json!({"parallel_tool_calls": "no"}), "parallel_tool_calls"),
        (json!({"reasoning_budget": "a lot"}), "reasoning_budget"),
        (json!({"thinking_budget": -2}), "thinking_budget"),
        (json!({"messages": [{"role": "user", "content": "long ".repeat(200)}]}), "messages"),
    ] {
        let mut b = json!({"messages": hello()});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, e) = post(to, "/v1/chat/completions", b);
        assert_eq!((s, e["error"]["param"].as_str()), (400, Some(param)), "{more}: {e}");
        assert_eq!(e["error"]["type"], "invalid_request_error");
    }
    let function = json!({"type": "function", "name": "f"});
    for (more, param) in [
        (json!({"input": []}), "input"),
        (json!({"input": null}), "input"),
        (json!({"input": "long ".repeat(200)}), "input"),
        (json!({"input": [{"role": "robot", "content": "x"}]}), "input.0"),
        (json!({"input": [{"role": "user", "content": [{"type": "input_image"}]}]}), "input.0"),
        // what it does not keep, nor run
        (json!({"input": [{"type": "item_reference", "id": "msg_1"}]}), "input.0"),
        (json!({"input": [{"type": "web_search_call"}]}), "input.0"),
        (json!({"previous_response_id": "resp_1"}), "previous_response_id"),
        (json!({"conversation": "conv_1"}), "conversation"),
        (json!({"background": true}), "background"),
        (json!({"prompt": {"id": "p"}}), "prompt"),
        (json!({"tools": [{"type": "web_search"}]}), "tools"),
        (json!({"tools": [function], "tool_choice": {"type": "function", "name": "g"}}), "tool_choice"),
        (json!({"max_output_tokens": 0}), "max_output_tokens"),
        (json!({"text": {"format": {"type": "xml"}}}), "text.format"),
        (json!({"reasoning": {"effort": "lots"}}), "reasoning.effort"),
    ] {
        let mut b = json!({"input": "Hi"});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, e) = post(to, "/v1/responses", b);
        assert_eq!((s, e["error"]["param"].as_str()), (400, Some(param)), "{more}: {e}");
    }
    // the stream had not started, so this is an error like the others
    let long = json!({"messages": [{"role": "user", "content": "long ".repeat(200)}], "stream": true});
    let (s, e) = post(to, "/v1/chat/completions", long);
    assert_eq!((s, &e["error"]["code"]), (400, &json!("context_length_exceeded")));
    let (s, e) = post(to, "/v1/chat/completions", json!({"model": "gpt", "messages": hello()}));
    assert_eq!((s, &e["error"]["code"]), (404, &json!("model_not_found")));
    let (s, e) = post(to, "/v1/messages", json!({"messages": hello()}));
    assert_eq!((s, &e["type"], &e["error"]["type"]), (400, &json!("error"), &json!("invalid_request_error")));
    // its library sends only what is new, and all of it if it is told this way that nothing is kept
    let continued = json!({"max_tokens": 2, "thread": {"type": "continue", "previous_message_id": "msg_1"}, "messages": hello()});
    let (s, e) = post(to, "/v1/messages", continued);
    assert_eq!((s, &e["error"]["details"]["error_code"]), (400, &json!("thread_unsupported_request")), "{e}");
    let servers = json!({"max_tokens": 2, "mcp_servers": [{"type": "url", "name": "x", "url": "https://x.test"}], "messages": hello()});
    assert_eq!(post(to, "/v1/messages", servers).0, 400);
    assert_eq!(post(to, "/v1/nothing", json!({})).0, 404);
    // it still works
    assert_eq!(post(to, "/v1/chat/completions", json!({"messages": hello(), "max_tokens": 2})).0, 200);
}

#[test]
fn bad_http() {
    let to = start("api-http", 100, settings());
    for (bytes, want) in [
        (&b"nonsense\r\n\r\n"[..], 400),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}", 400),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n", 400),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999999999999999\r\n\r\n{}", 413),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n{\"a\"", 400),
        (b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n[]", 400),
        (b"PUT /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", 405),
    ] {
        assert_eq!(status(&send(to, bytes)), want, "{}", String::from_utf8_lossy(bytes));
    }
    let long = format!("GET / HTTP/1.1\r\nHost: localhost\r\nX: {}\r\n\r\n", "a".repeat(200_000));
    assert_eq!(status(&send(to, long.as_bytes())), 431);
    let deep = format!("{}1{}", "[".repeat(100_000), "]".repeat(100_000));
    assert_eq!(status(&send(to, &raw("POST", "/v1/completions", "", &deep))), 400);
    // a request in pieces, and one that hangs up in the middle
    drop(TcpStream::connect(to).unwrap().write_all(b"POST /v1/comp"));
    let mut s = TcpStream::connect(to).unwrap();
    for part in raw("GET", "/v1/models", "", "").chunks(7) {
        s.write_all(part).unwrap();
        s.flush().unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    assert_eq!(body(&out)["data"][0]["id"], "tiny");
}

#[test]
fn who_may_use_it() {
    let to = start("api-auth", 100, Settings { key: Some("secret".into()), ..settings() });
    let models = |headers: &str| send(to, &raw("GET", "/v1/models", headers, ""));
    assert_eq!(status(&models("")), 401);
    assert_eq!(status(&models("Authorization: Bearer secreT\r\n")), 401);
    assert_eq!(status(&models("Authorization: Bearer secret\r\n")), 200);
    assert_eq!(status(&models("x-api-key: secret\r\n")), 200);
    // whatever name it was called by: another machine's address for this one, or a tunnel's
    assert_eq!(status(&models("Host: tunnel.test\r\nx-api-key: secret\r\n")), 200);
    assert_eq!(status(&models("Host: tunnel.test\r\nx-api-key: secreT\r\n")), 401);
    let health = send(to, &raw("GET", "/health", "", ""));
    assert_eq!(body(&health), json!({"status": "ok"}));

    let ask = json!({"model": "tiny", "prompt": "Hi", "max_tokens": 1}).to_string();
    let from = |origin: &str| send(to, &raw("POST", "/v1/completions", &format!("x-api-key: secret\r\nOrigin: {origin}\r\n"), &ask));
    assert_eq!(status(&from("http://evil.test")), 403);
    assert_eq!(status(&from("http://localhost")), 200);
    let known = from("http://page.test");
    assert!(status(&known) == 200 && known.contains("Access-Control-Allow-Origin: http://page.test\r\n"));
    let ask = send(to, &raw("OPTIONS", "/v1/completions", "Origin: http://page.test\r\n", ""));
    assert!(status(&ask) == 204 && ask.contains("Access-Control-Allow-Headers"));
}

/// A page can make its own name point here, and its reader's browser then talks to this machine.
#[test]
fn without_keys_only_known_names() {
    let to = start("api-names", 100, settings());
    let called = |host: &str| status(&send(to, &raw("GET", "/v1/models", &format!("Host: {host}\r\n"), "")));
    assert_eq!(["evil.test", "evil.test:8000", "192.168.1.20:8000"].map(called), [403; 3]);
    assert_eq!(["localhost", "127.0.0.1:8000", "[::1]:8000", "my.lan:8000"].map(called), [200; 4]);
    // what a tunnel brings does not come from this machine, whatever name it says
    let brought = |host: &str| called(&format!("{host}\r\nX-Forwarded-For: 203.0.113.9"));
    assert_eq!(["localhost", "127.0.0.1:8000", "[::1]", "my.lan"].map(brought), [403, 403, 403, 200]);
}

#[test]
fn keys_are_made_and_revoked_while_it_serves() {
    let home = empty("api-keys-home");
    let file = home.0.join("keys");
    let keys = Keys::at(file.clone());
    let to = start("api-keys", 100, Settings { keys: Some(Keys::at(file.clone())), ..settings() });
    let models = |headers: &str| status(&send(to, &raw("GET", "/v1/models", headers, "")));
    assert_eq!((models(""), models("Host: tunnel.test\r\n")), (200, 403));

    let (phone, tablet) = (keys.make("phone").unwrap(), keys.make("tablet").unwrap());
    let with =
        |key: &str| [format!("Authorization: Bearer {key}\r\n"), format!("Host: tunnel.test\r\nx-api-key: {key}\r\n")].map(|h| models(&h));
    assert_eq!((with(&phone), with(&tablet), with("phone")), ([200; 2], [200; 2], [401; 2]));
    // a key is what is missing, and not leave for that name
    assert_eq!((models(""), models("Host: tunnel.test\r\n")), (401, 401));

    keys.revoke("phone").unwrap();
    assert_eq!((with(&phone), with(&tablet)), ([401; 2], [200; 2]));
    // with none left, or a list that cannot be read, nobody gets in
    let good = std::fs::read(&file).unwrap();
    keys.revoke("tablet").unwrap();
    assert_eq!((with(&tablet), models("")), ([401; 2], 401));
    std::fs::write(&file, [&good[..], b"damaged\n"].concat()).unwrap();
    assert_eq!((with(&tablet), models("")), ([401; 2], 401));
    // and a file that is lost does not open the server to everybody
    std::fs::remove_file(&file).unwrap();
    assert_eq!((with(&tablet), models("")), ([401; 2], 401));
}

#[test]
fn a_server_that_starts_with_keys_goes_on_asking_for_them() {
    let home = empty("api-lost-home");
    let file = home.0.join("keys");
    Keys::at(file.clone()).make("phone").unwrap();
    let to = start("api-lost", 100, Settings { keys: Some(Keys::at(file.clone())), ..settings() });
    std::fs::remove_file(&file).unwrap();
    assert_eq!(status(&send(to, &raw("GET", "/v1/models", "", ""))), 401);
}

#[test]
fn the_key_it_was_started_with_always_works() {
    let home = empty("api-both-home");
    let keys = Keys::at(home.0.join("keys"));
    let to = start("api-both", 100, Settings { key: Some("secret".into()), keys: Some(Keys::at(home.0.join("keys"))), ..settings() });
    let with = |key: &str| status(&send(to, &raw("GET", "/v1/models", &format!("x-api-key: {key}\r\n"), "")));
    assert_eq!((with("secret"), with("other")), (200, 401));
    let phone = keys.make("phone").unwrap();
    assert_eq!((with("secret"), with(&phone), with("other")), (200, 200, 401));
    keys.revoke("phone").unwrap();
    assert_eq!((with("secret"), with(&phone)), (200, 401));
}

/// What they send would be memory that anybody can make the server use.
#[test]
fn nothing_more_is_read_from_who_has_no_key() {
    let to = start("api-early", 100, Settings { key: Some("secret".into()), ..settings() });
    for (line, more, want) in [
        ("POST /v1/chat/completions", "", "401"),
        ("POST /v1/chat/completions", "Expect: 100-continue\r\n", "401"),
        ("GET /health", "", "200"),
        ("OPTIONS /v1/chat/completions", "", "204"),
    ] {
        let mut s = TcpStream::connect(to).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // and the body never comes
        s.write_all(format!("{line} HTTP/1.1\r\nHost: localhost\r\n{more}Content-Length: 1000\r\n\r\n").as_bytes()).unwrap();
        let mut answer = [0; 12];
        s.read_exact(&mut answer).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert_eq!(&answer[9..], want.as_bytes(), "{line}");
    }
}

#[test]
fn who_leaves_frees_the_engine() {
    let to = start("api-leave", 4096, settings());
    let long = json!({"model": "tiny", "prompt": "Hi", "max_tokens": 4000, "temperature": 2, "top_p": 1, "stream": true}).to_string();
    let mut s = TcpStream::connect(to).unwrap();
    s.write_all(&raw("POST", "/v1/completions", "", &long)).unwrap();
    s.read_exact(&mut [0; 600]).unwrap();
    // another waits, and gives up
    let mut waits = TcpStream::connect(to).unwrap();
    waits.write_all(&raw("POST", "/v1/completions", "", &long)).unwrap();
    let queued = |n: u64| {
        let start = Instant::now();
        while body(&send(to, &raw("GET", "/health", "", "")))["queued"] != n {
            assert!(start.elapsed().as_secs() < 10);
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    queued(1);
    drop(waits);
    queued(0);
    drop(s);
    let start = Instant::now();
    assert_eq!(post(to, "/v1/completions", json!({"prompt": "Hi", "max_tokens": 2})).0, 200);
    assert!(start.elapsed().as_secs_f64() < 2.0, "{:?}", start.elapsed());
}

#[test]
fn a_full_queue_says_so() {
    let to = start("api-queue", 4096, settings());
    let ask = |n: usize| json!({"model": "tiny", "prompt": "Hi", "max_tokens": n, "temperature": 2, "top_p": 1}).to_string();
    let open = |n: usize| {
        let mut s = TcpStream::connect(to).unwrap();
        s.write_all(&raw("POST", "/v1/completions", "", &ask(n))).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s
    };
    let _busy = open(4000);
    let waiting: Vec<TcpStream> = (0..8).map(|_| open(1)).collect();
    let full = send(to, &raw("POST", "/v1/completions", "", &ask(1)));
    assert!(status(&full) == 429 && full.contains("Retry-After"), "{full}");
    drop(_busy);
    for mut s in waiting {
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        assert_eq!(status(&out), 200);
    }
}

#[test]
fn conversations_reach_the_template() {
    let to = start("api-template", 4096, settings());
    let count = |path: &str, b: Value| post(to, path, b).1;
    let tools = json!([{"name": "f", "input_schema": {"type": "object", "properties": {}}}]);
    let anthropic = json!({"system": [{"type": "text", "text": "Be brief."}], "max_tokens": 1, "tools": tools, "messages": [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "text", "text": "Yes"},
                                          {"type": "tool_use", "id": "1", "name": "f", "input": {"a": 1}}]},
        {"role": "user", "content": [{"type": "text", "text": "and"}, {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "text", "text": "done"}]}]}]});
    let openai = json!({"max_tokens": 1, "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}], "messages": [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Go"}]},
        {"role": "assistant", "content": "Yes", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "done"},
        {"role": "user", "content": "and"}]});
    // OpenAI's newer API tells apart the thoughts, the text and the calls of a turn
    let responses = json!({"instructions": "Be brief.", "max_output_tokens": 1, "tools": [{"type": "function", "name": "f", "parameters": {"type": "object", "properties": {}}}], "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Go"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
        {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "Yes", "annotations": []}]},
        {"type": "function_call", "id": "fc_1", "call_id": "1", "name": "f", "arguments": "{\"a\": 1}"},
        {"type": "function_call_output", "call_id": "1", "output": "done"},
        {"type": "message", "role": "user", "content": "and"}]});
    let a = count("/v1/messages/count_tokens", anthropic)["input_tokens"].as_u64().unwrap();
    let o = count("/v1/chat/completions", openai.clone())["usage"]["prompt_tokens"].as_u64().unwrap();
    let r = count("/v1/responses", responses)["usage"].clone();
    assert_eq!((a, &r["input_tokens"]), (o, &json!(o)));
    // word for word: all but the last token of it had been read
    assert_eq!(r["input_tokens_details"]["cached_tokens"], o - 1);
    let usage = |b: &Value| {
        let u = count("/v1/chat/completions", b.clone())["usage"].clone();
        (u["prompt_tokens"].as_u64().unwrap(), u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap())
    };
    let with = |choice: Value| {
        let mut b = openai.clone();
        b["tool_choice"] = choice;
        usage(&b)
    };
    // what is asked of the calls does not change what the model reads, which it has read by then
    for choice in [json!("auto"), json!("required"), json!({"type": "function", "function": {"name": "f"}})] {
        assert_eq!(with(choice.clone()).0, o, "{choice}");
    }
    // unless there can be none: a model that wants to call has to be told, and is, at the end
    let (told, held) = with(json!("none"));
    let mut written = openai.clone();
    let note = json!({"role": "system", "content": "The tools cannot be used now: answer with what you know."});
    written["messages"].as_array_mut().unwrap().push(note);
    assert_eq!(usage(&written), (told, told - 1));
    assert!(held + 16 >= o, "{held} of {o}");
    // the same if it called tools that are not offered any more
    let few = |tools: &Value| usage(&json!({"max_tokens": 1, "messages": hello(), "tools": tools})).0;
    let offer = few(&openai["tools"]) - few(&json!([]));
    let mut gone = openai.clone();
    gone["tools"] = json!([]);
    assert_eq!(usage(&gone).0 + offer, told);
    // but not in the middle of an answer
    gone["messages"].as_array_mut().unwrap().push(json!({"role": "assistant", "content": "It"}));
    assert!(usage(&gone).0 + offer < told);
}

/// With half of the tokens as ends, a model often has nothing to say: in a chat it says something.
#[test]
fn a_chat_is_never_silent() {
    let to = start_as("api-silent", 600, settings(), TEMPLATE, json!({"eos_token_id": (0..300).collect::<Vec<u32>>()}));
    let silent = |path: &str, of: &dyn Fn(&Value) -> Value, b: Value| {
        let ask = |seed: i32| {
            let mut b = b.clone();
            b.as_object_mut()
                .unwrap()
                .extend(json!({"max_tokens": 9, "temperature": 2, "top_p": 1, "seed": seed}).as_object().unwrap().clone());
            of(&post(to, path, b).1).as_str().unwrap_or_else(|| panic!("no text")).trim().is_empty()
        };
        (0..20).filter(|&seed| ask(seed)).count()
    };
    let content = |a: &Value| a["choices"][0]["message"]["content"].clone();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
    assert_eq!(silent("/v1/chat/completions", &content, json!({"messages": hello()})), 0);
    assert_eq!(silent("/v1/chat/completions", &content, json!({"messages": hello(), "tools": tools, "tool_choice": "none"})), 0);
    // what is already begun may be whole, and so may a text
    let begun = json!([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]);
    assert!(silent("/v1/chat/completions", &content, json!({"messages": begun})) > 0);
    assert!(silent("/v1/completions", &|a| a["choices"][0]["text"].clone(), json!({"prompt": "Hi"})) > 0);
}

/// The tiny model repeats itself: a template that opens the thoughts makes all it says one.
#[test]
fn thoughts_go_apart() {
    let dir = edited("api-think", |_| ());
    let template = "{{ messages[0].content }}{% if enable_thinking %}<think>\n{% endif %}";
    std::fs::write(dir.0.join("tokenizer_config.json"), json!({"chat_template": template}).to_string()).unwrap();
    std::fs::write(dir.0.join("generation_config.json"), "{}").unwrap();
    let (engine, template) = load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk: 64, threads: 2, readers: 2 }).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let to = listener.local_addr().unwrap();
    std::thread::spawn(move || Arc::new(Server::new(engine, template, settings())).run(listener));
    let ask = |more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 6, "temperature": 0});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        b
    };
    let plain = post(to, "/v1/chat/completions", ask(json!({}))).1["choices"][0]["message"].clone();
    assert!(!plain["content"].as_str().unwrap().is_empty() && plain.get("reasoning_content").is_none());
    for how in
        [json!({"enable_thinking": true}), json!({"reasoning_effort": "high"}), json!({"chat_template_kwargs": {"enable_thinking": true}})]
    {
        let m = post(to, "/v1/chat/completions", ask(how)).1["choices"][0]["message"].clone();
        assert_eq!(m["content"], "");
        let thoughts = m["reasoning_content"].as_str().unwrap().to_string();
        assert!(!thoughts.is_empty());
        let events = stream(to, "/v1/chat/completions", ask(json!({"enable_thinking": true})));
        assert_eq!(events.iter().filter_map(|e| e.1["choices"][0]["delta"]["reasoning_content"].as_str()).collect::<String>(), thoughts);
    }
    let on = json!({"thinking": {"type": "enabled", "budget_tokens": 1024}});
    let a = post(to, "/v1/messages", ask(on.clone())).1;
    assert_eq!((&a["content"][0]["type"], a["content"].as_array().unwrap().len()), (&json!("thinking"), 1));
    let events = stream(to, "/v1/messages", ask(on));
    assert_eq!(
        events.iter().filter_map(|e| e.1["delta"]["thinking"].as_str()).collect::<String>(),
        a["content"][0]["thinking"].as_str().unwrap()
    );
    assert!(events.iter().any(|e| e.1["delta"]["type"] == "signature_delta"));
    let (s, e) = post(to, "/v1/chat/completions", ask(json!({"reasoning_effort": "lots"})));
    assert_eq!((s, &e["error"]["param"]), (400, &json!("reasoning_effort")));
}

/// The same with Gemma 4's thoughts, in a channel: its template says it is Gemma's.
#[test]
fn gemma_thoughts_go_apart() {
    let dir = family("gemma4", "api-think");
    let template =
        "{{ bos_token }}{{ messages[0].content }}{% if enable_thinking %}<|channel>thought\n{% endif %}{# '<|tool_call>call:' #}";
    std::fs::write(dir.0.join("tokenizer_config.json"), json!({"chat_template": template, "bos_token": "<bos>"}).to_string()).unwrap();
    std::fs::write(dir.0.join("generation_config.json"), "{}").unwrap();
    let (engine, template) = load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk: 64, threads: 2, readers: 2 }).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let to = listener.local_addr().unwrap();
    std::thread::spawn(move || Arc::new(Server::new(engine, template, settings())).run(listener));
    let ask = |think: bool| json!({"messages": hello(), "max_tokens": 6, "temperature": 0, "enable_thinking": think});
    let plain = post(to, "/v1/chat/completions", ask(false)).1["choices"][0]["message"].clone();
    assert!(!plain["content"].as_str().unwrap().is_empty() && plain.get("reasoning_content").is_none(), "{plain}");
    let m = post(to, "/v1/chat/completions", ask(true)).1["choices"][0]["message"].clone();
    assert_eq!(m["content"], "", "{m}");
    let thoughts = m["reasoning_content"].as_str().unwrap().to_string();
    assert!(!thoughts.is_empty());
    let events = stream(to, "/v1/chat/completions", ask(true));
    assert_eq!(events.iter().filter_map(|e| e.1["choices"][0]["delta"]["reasoning_content"].as_str()).collect::<String>(), thoughts);
}

/// Qwen3.5's template refuses a system message that is not the first, and Qwen3.6's leaves it out.
#[test]
fn system_messages_wherever_they_come() {
    let turn = "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n";
    let refuses = format!(
        "{{% for m in messages %}}{{% if m.role == 'system' and not loop.first %}}{{{{ raise_exception('System message must be at the beginning.') }}}}{{% endif %}}{turn}{{% endfor %}}"
    );
    let drops = format!("{{% for m in messages %}}{{% if m.role != 'system' or loop.first %}}{turn}{{% endif %}}{{% endfor %}}");
    let conversation = json!([{"role": "system", "content": "Be brief."}, {"role": "system", "content": "The web says: 42."},
        {"role": "user", "content": "Go"}, {"role": "assistant", "content": "Yes"}, {"role": "developer", "content": "Now in Spanish."}, {"role": "user", "content": "On"}]);
    let joined = json!([{"role": "system", "content": "Be brief.\n\nThe web says: 42.\n\nNow in Spanish."},
        {"role": "user", "content": "Go"}, {"role": "assistant", "content": "Yes"}, {"role": "user", "content": "On"}]);
    let ask = |to, messages: &Value| {
        let (s, a) = post(to, "/v1/chat/completions", json!({"messages": messages, "max_tokens": 8, "temperature": 0}));
        assert_eq!(s, 200, "{a}");
        (a["usage"]["prompt_tokens"].clone(), a["choices"][0]["message"]["content"].clone())
    };
    for (name, template) in [("api-refuses", refuses), ("api-drops", drops)] {
        let to = start_with(name, 600, settings(), &template);
        assert_eq!(ask(to, &conversation), ask(to, &joined), "{name}");
    }
    // one that writes them where they are is left to it
    let to = start("api-places", 600, settings());
    assert_ne!(ask(to, &conversation), ask(to, &joined));
}

#[test]
fn a_known_page_may_send_its_headers() {
    let to = start("api-headers", 100, settings());
    let ask = |origin: &str| {
        let headers = format!(
            "Origin: {origin}\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: authorization,content-type,x-stainless-os\r\n"
        );
        send(to, &raw("OPTIONS", "/v1/chat/completions", &headers, ""))
    };
    assert!(ask("http://page.test").contains("Access-Control-Allow-Headers: authorization,content-type,x-stainless-os\r\n"));
    assert!(!ask("http://evil.test").contains("Access-Control"));
}

#[test]
fn sampled_as_asked() {
    let to = start("api-sampling", 600, settings());
    let ask = |more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 30, "temperature": 0});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, a) = post(to, "/v1/chat/completions", b);
        assert_eq!(s, 200, "{more}: {a}");
        a["choices"][0]["message"]["content"].as_str().unwrap().to_string()
    };
    let best = ask(json!({}));
    assert_ne!(ask(json!({"temperature": 2, "top_p": 1, "seed": 3})), best);
    assert_eq!(ask(json!({"temperature": 2, "top_p": 1, "seed": 3, "top_k": 1})), best);
    assert_eq!(ask(json!({"temperature": 2, "top_p": 1, "seed": 3, "min_p": 1})), best);
    // it writes the same few tokens over and over, unless they cost more each time
    let kinds = |text: &str| text.split_inclusive('>').collect::<std::collections::HashSet<_>>().len();
    let (once, each) = (ask(json!({"presence_penalty": 2})), ask(json!({"frequency_penalty": 2})));
    assert!(kinds(&best) < kinds(&once) && kinds(&best) < kinds(&each), "{} {} {}", kinds(&best), kinds(&once), kinds(&each));
    // what they send when they want none
    assert_eq!(ask(json!({"top_k": -1, "min_p": 0, "presence_penalty": 0, "frequency_penalty": 0.0})), best);
    for (more, param) in [
        (json!({"top_k": "few"}), "top_k"),
        (json!({"min_p": 2}), "min_p"),
        (json!({"presence_penalty": 3}), "presence_penalty"),
        (json!({"frequency_penalty": "a lot"}), "frequency_penalty"),
    ] {
        let mut b = json!({"messages": hello()});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, e) = post(to, "/v1/chat/completions", b);
        assert_eq!((s, e["error"]["param"].as_str()), (400, Some(param)), "{e}");
    }
}

#[test]
fn what_was_read_before_is_told() {
    let to = start("api-cached", 600, settings());
    let ask = json!({"messages": [{"role": "user", "content": "Hi there, this goes on for a while. ".repeat(6)}], "max_tokens": 4, "temperature": 0});
    let first = post(to, "/v1/chat/completions", ask.clone()).1["usage"].clone();
    assert_eq!(first["prompt_tokens_details"]["cached_tokens"], 0);
    let (all, again) = (first["prompt_tokens"].as_u64().unwrap(), post(to, "/v1/chat/completions", ask.clone()).1["usage"].clone());
    // all but the last, which says what follows
    assert_eq!((again["prompt_tokens"].as_u64(), again["prompt_tokens_details"]["cached_tokens"].as_u64()), (Some(all), Some(all - 1)));
    let a = post(to, "/v1/messages", ask.clone()).1["usage"].clone();
    assert_eq!((&a["input_tokens"], a["cache_read_input_tokens"].as_u64()), (&json!(1), Some(all - 1)));
    let events = stream(to, "/v1/messages", ask);
    assert_eq!(events[0].1["message"]["usage"]["cache_read_input_tokens"].as_u64(), Some(all - 1));
}

#[test]
fn what_else_anthropic_clients_send() {
    let to = start("api-anthropic", 600, settings());
    let count = |b: Value| post(to, "/v1/messages/count_tokens", b);
    // a system message in the middle, as its newest clients write them
    let middle = |role: &str| {
        json!({"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "Yes"},
        {"role": role, "content": [{"type": "text", "text": "Now in Spanish."}]}, {"role": "user", "content": "On"}]})
    };
    let (s, a) = count(middle("system"));
    assert_eq!(s, 200, "{a}");
    assert_eq!(count(middle("robot")).0, 400);
    // the tools that run at Anthropic, or that its models know by name, are not here
    let (s, e) = count(json!({"messages": hello(), "tools": [{"type": "web_search_20260101", "name": "web_search"}]}));
    assert!(s == 400 && e["error"]["message"].as_str().unwrap().contains("web_search"), "{e}");
    assert_eq!(count(json!({"messages": hello(), "tools": [{"type": "custom", "name": "f", "input_schema": {"type": "object"}}]})).0, 200);
}

/// The tiny model says anything at all: what it is made to write is what was asked for.
#[test]
fn json_that_follows_a_schema() {
    let to = start("api-json", 4096, settings());
    let schema = json!({"type": "object", "required": ["ok", "n", "kind"], "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"},
        "kind": {"enum": ["a", "b"]}, "tags": {"type": "array", "items": {"type": "string", "maxLength": 3}, "maxItems": 2}}});
    let good = |text: &str| {
        let v: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!(v["ok"].is_boolean() && v["n"].is_i64() && ["a", "b"].contains(&v["kind"].as_str().unwrap()), "{text}");
    };
    let ask = |seed: i32, more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 900, "temperature": 2, "top_p": 1, "seed": seed});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        b
    };
    let format = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": schema}}});
    for seed in 0..12 {
        let c = post(to, "/v1/chat/completions", ask(seed, format.clone())).1["choices"][0].clone();
        assert_eq!(c["finish_reason"], "stop", "{c}");
        good(c["message"]["content"].as_str().unwrap());
        let a = post(to, "/v1/messages", ask(seed, json!({"output_config": {"format": {"type": "json_schema", "schema": schema}}}))).1;
        assert_eq!((&a["content"][0]["text"], &a["stop_reason"]), (&c["message"]["content"], &json!("end_turn")));
        // at temperature 0 too, where it would say the same few things for ever
        let events = stream(to, "/v1/chat/completions", {
            let mut b = ask(seed, format.clone());
            b["temperature"] = 0.into();
            b["frequency_penalty"] = 1.into();
            b
        });
        good(&events.iter().filter_map(|e| e.1["choices"][0]["delta"]["content"].as_str()).collect::<String>());
        // any object, which is as long as it wants: it is one if it ends
        let c = post(to, "/v1/chat/completions", ask(seed, json!({"response_format": {"type": "json_object"}}))).1["choices"][0].clone();
        let text = c["message"]["content"].as_str().unwrap();
        assert!(
            text.starts_with('{') && (c["finish_reason"] == "length" || serde_json::from_str::<Value>(text).unwrap().is_object()),
            "{text}"
        );
    }
    // the model is told, or it would find itself writing what it does not mean
    let read = |more: Value| post(to, "/v1/chat/completions", ask(1, more)).1["usage"]["prompt_tokens"].as_u64().unwrap();
    let (none, any, all) = (read(json!({})), read(json!({"response_format": {"type": "json_object"}})), read(format));
    assert!(none < any && any < all);
    assert_eq!(read(json!({"response_format": {"type": "text"}})), none);
}

#[test]
fn calls_that_can_be_made() {
    let to = start("api-calls", 4096, settings());
    let tools = json!([
        {"type": "function", "function": {"name": "light", "parameters": {"type": "object", "required": ["on"], "properties": {"on": {"type": "boolean"}, "level": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}]);
    let ask = |seed: i32, choice: Value, more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 1200, "temperature": 2, "top_p": 1, "seed": seed, "tools": tools, "tool_choice": choice});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, a) = post(to, "/v1/chat/completions", b);
        assert_eq!(s, 200, "{a}");
        a["choices"][0].clone()
    };
    let one = json!({"parallel_tool_calls": false});
    let mut names = std::collections::HashSet::new();
    for seed in 0..20 {
        let c = ask(seed, "required".into(), one.clone());
        let calls = c["message"]["tool_calls"].as_array().unwrap_or_else(|| panic!("{c}"));
        assert_eq!((calls.len(), &c["finish_reason"], &c["message"]["content"]), (1, &json!("tool_calls"), &Value::Null));
        let f = &calls[0]["function"];
        let arguments: Value = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
        assert!(f["name"] == "now" && arguments == json!({}) || f["name"] == "light" && arguments["on"].is_boolean(), "{f}");
        names.insert(f["name"].as_str().unwrap().to_string());
        // the one it is told to
        let c = ask(seed, json!({"type": "function", "function": {"name": "light"}}), one.clone());
        assert_eq!(c["message"]["tool_calls"][0]["function"]["name"], "light");
        // none, whatever it says
        let c = ask(seed, "none".into(), json!({"max_tokens": 60}));
        assert!(c["message"].get("tool_calls").is_none() && !c["message"]["content"].as_str().unwrap().contains("<tool_call>"));
    }
    assert_eq!(names.len(), 2);
    let anthropic = json!({"messages": hello(), "max_tokens": 1200, "temperature": 2, "top_p": 1, "seed": 4,
        "tools": [{"name": "light", "input_schema": tools[0]["function"]["parameters"]}], "tool_choice": {"type": "any", "disable_parallel_tool_use": true}});
    let a = post(to, "/v1/messages", anthropic).1;
    assert_eq!(
        (a["content"].as_array().unwrap().len(), &a["stop_reason"], &a["content"][0]["name"]),
        (1, &json!("tool_use"), &json!("light"))
    );
    assert!(a["content"][0]["input"]["on"].is_boolean());
    // a call, or what the answer has to be
    for seed in 0..6 {
        let c = ask(
            seed,
            "auto".into(),
            json!({"parallel_tool_calls": false, "response_format": {"type": "json_schema", "json_schema": {"schema": {"enum": [{"done": true}]}}}}),
        );
        assert!(c["message"]["tool_calls"].is_array() || c["message"]["content"] == "{\"done\": true}", "{c}");
    }
}

/// How the thoughts end is up to the model, up to what it is given.
#[test]
fn thoughts_with_a_limit() {
    let template = "{{ messages[0].content }}{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}";
    let to = start_with("api-budget", 600, settings(), template);
    let ask = |more: Value| {
        let mut b = json!({"messages": hello(), "max_tokens": 60, "temperature": 0});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (s, a) = post(to, "/v1/chat/completions", b);
        assert_eq!(s, 200, "{a}");
        let m = a["choices"][0]["message"].clone();
        let text = |k: &str| m[k].as_str().unwrap_or_default().to_string();
        (text("reasoning_content"), text("content"), a["usage"].clone())
    };
    let free = ask(json!({"enable_thinking": true}));
    assert!(free.0.len() > 40 && free.1.is_empty(), "{free:?}");
    assert_eq!(ask(json!({"enable_thinking": true, "reasoning_budget": -1})), ask(json!({"enable_thinking": true})));
    // to say how long is to ask for it
    for more in [json!({"reasoning_budget": 5}), json!({"thinking_budget": 5, "enable_thinking": true})] {
        let (thoughts, text, usage) = ask(more);
        assert!(
            free.0.starts_with(thoughts.trim_end()) && thoughts.len() < free.0.len() / 2 && !text.trim().is_empty(),
            "{thoughts:?} {text:?}"
        );
        assert_eq!(usage["completion_tokens"], 60);
    }
    for more in
        [json!({"reasoning_budget": 0, "enable_thinking": true}), json!({"reasoning_budget": 5, "enable_thinking": false}), json!({})]
    {
        let (thoughts, text, _) = ask(more);
        assert!(thoughts.is_empty() && !text.is_empty());
    }
    let a = post(
        to,
        "/v1/messages",
        json!({"messages": hello(), "max_tokens": 60, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 5}}),
    )
    .1;
    assert_eq!((&a["content"][0]["type"], &a["content"][1]["type"]), (&json!("thinking"), &json!("text")), "{a}");
    // and what follows them is held to its form as well
    let (thoughts, text, _) =
        ask(json!({"reasoning_budget": 5, "response_format": {"type": "json_schema", "json_schema": {"schema": {"enum": ["yes"]}}}}));
    assert_eq!((thoughts.is_empty(), text.as_str()), (false, "\"yes\""));
}

/// Two people, or two agents, that take turns: what each one said is read once.
#[test]
fn conversations_take_turns() {
    let to = start("api-turns", 4096, settings());
    let mut talks = ["Tell me of the sea. ", "What is a hill? "].map(|q| vec![json!({"role": "user", "content": q.repeat(40)})]);
    for turn in 0..4 {
        for talk in &mut talks {
            let (s, a) = post(to, "/v1/chat/completions", json!({"messages": talk, "max_tokens": 8, "temperature": 0}));
            assert_eq!(s, 200, "{a}");
            let count = |v: &Value| v.as_u64().unwrap();
            let (all, held) = (count(&a["usage"]["prompt_tokens"]), count(&a["usage"]["prompt_tokens_details"]["cached_tokens"]));
            // nobody knew that the first one would come back
            assert!(turn < 2 || all - held < 150, "turn {turn}: {held} of {all}");
            talk.extend([a["choices"][0]["message"].clone(), json!({"role": "user", "content": "Go on."})]);
        }
    }
}

/// The instructions and the tools of an agent are read for its first task only, also by the models
/// that cannot go back to them, and whatever comes in between.
#[test]
fn instructions_are_read_once() {
    for arch in ["qwen35", "gemma4"] {
        let to = start_in(family(arch, "api-instructions"), 4096, settings(), TEMPLATE, json!({}));
        let look = json!({"name": "look", "description": "Looks at the sea. ".repeat(40), "parameters": {"type": "object"}});
        let ask = |system: &str, question: &str, tools: Value| {
            let talk = json!([{"role": "system", "content": system}, {"role": "user", "content": question}]);
            let (s, a) = post(to, "/v1/chat/completions", json!({"messages": talk, "tools": tools, "max_tokens": 4, "temperature": 0}));
            assert_eq!(s, 200, "{a}");
            let count = |v: &Value| v.as_u64().unwrap();
            count(&a["usage"]["prompt_tokens"]) - count(&a["usage"]["prompt_tokens_details"]["cached_tokens"])
        };
        let tools = json!([{"type": "function", "function": look}]);
        assert!(ask("You help. ", "What is a hill?", tools.clone()) > 400);
        ask("Name this. ", &"The sea and a hill. ".repeat(60), json!([]));
        let new = ask("You help. ", "And the sea, is it big?", tools);
        assert!(new < 100, "{arch}: {new} tokens were read");
    }
}

/// What the events of a response add up to, each of them checked against those before it.
fn added_up(events: &[(String, Value)]) -> Value {
    let mut items: Vec<Value> = Vec::new();
    for (i, (name, e)) in events.iter().enumerate() {
        assert_eq!((&e["type"], &e["sequence_number"]), (&json!(name), &json!(i)));
        let at = e["output_index"].as_u64().unwrap_or(0) as usize;
        assert!(e.get("item_id").is_none_or(|id| *id == items[at]["id"]), "{e}");
        let add = |to: &mut Value| *to = (to.as_str().unwrap().to_string() + e["delta"].as_str().unwrap()).into();
        match &name[..] {
            "response.created" | "response.in_progress" => {
                assert_eq!((&e["response"]["status"], &e["response"]["output"]), (&json!("in_progress"), &json!([])))
            }
            "response.output_item.added" => {
                assert_eq!((at, &e["item"]["status"]), (items.len(), &json!("in_progress")));
                items.push(e["item"].clone());
            }
            "response.content_part.added" => items[at]["content"] = json!([e["part"]]),
            "response.output_text.delta" | "response.reasoning_text.delta" => add(&mut items[at]["content"][0]["text"]),
            "response.output_text.done" | "response.reasoning_text.done" => assert_eq!(items[at]["content"][0]["text"], e["text"]),
            "response.content_part.done" => assert_eq!(items[at]["content"][0], e["part"]),
            "response.function_call_arguments.delta" => add(&mut items[at]["arguments"]),
            "response.function_call_arguments.done" => assert_eq!(items[at]["arguments"], e["arguments"]),
            "response.output_item.done" => {
                items[at]["status"] = e["item"]["status"].clone();
                assert_eq!(items[at], e["item"]);
            }
            _ => {
                assert_eq!((name[..].strip_prefix("response."), i), (e["response"]["status"].as_str(), events.len() - 1));
                assert_eq!(e["response"]["output"], json!(items));
                return e["response"].clone();
            }
        }
    }
    panic!("it does not end");
}

/// OpenAI's newer API says the same another way.
#[test]
fn responses() {
    let to = start("api-responses", 4096, settings());
    let text = |r: &Value| r["output"][0]["content"][0]["text"].as_str().unwrap().to_string();
    let (_, chat) = post(to, "/v1/chat/completions", json!({"messages": hello(), "max_tokens": 12, "temperature": 0}));
    let ask = json!({"input": "Hi", "max_output_tokens": 12, "temperature": 0, "store": true, "metadata": {"a": "b"}});
    let (s, r) = post(to, "/v1/responses", ask.clone());
    assert_eq!((s, &r["object"], &r["status"]), (200, &json!("response"), &json!("incomplete")), "{r}");
    assert_eq!(r["incomplete_details"], json!({"reason": "max_output_tokens"}));
    assert_eq!(text(&r), chat["choices"][0]["message"]["content"]);
    assert_eq!((&r["output"][0]["type"], &r["output"][0]["role"]), (&json!("message"), &json!("assistant")));
    let usage = &chat["usage"];
    assert_eq!((&r["usage"]["input_tokens"], &r["usage"]["output_tokens"]), (&usage["prompt_tokens"], &json!(12)));
    assert_eq!(r["usage"]["total_tokens"], usage["total_tokens"]);
    // what it was asked, but it keeps nothing
    assert_eq!((&r["temperature"], &r["max_output_tokens"], &r["metadata"]["a"]), (&json!(0), &json!(12), &json!("b")));
    assert_eq!((&r["store"], &r["tools"], &r["instructions"], &r["error"]), (&json!(false), &json!([]), &Value::Null, &Value::Null));
    let events = stream(to, "/v1/responses", ask);
    let whole = added_up(&events);
    assert_eq!((text(&whole), &whole["usage"]["total_tokens"]), (text(&r), &r["usage"]["total_tokens"]));
    assert!(events.iter().filter(|e| e.0 == "response.output_text.delta").count() > 1);

    let schema = json!({"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}});
    let format = json!({"input": "Hi", "text": {"format": {"type": "json_schema", "name": "x", "schema": schema, "strict": true}}});
    let r = post(to, "/v1/responses", format).1;
    assert_eq!((&r["status"], &r["incomplete_details"]), (&json!("completed"), &Value::Null));
    assert!(serde_json::from_str::<Value>(&text(&r)).unwrap()["ok"].is_boolean(), "{r}");

    // calls, and what is said after they are answered
    let tools = json!([{"type": "function", "name": "light", "strict": true,
                        "parameters": {"type": "object", "required": ["on"], "properties": {"on": {"type": "boolean"}}}}]);
    let ask = json!({"input": "Hi", "tools": tools, "tool_choice": "required", "parallel_tool_calls": false, "seed": 3, "max_output_tokens": 900});
    let r = post(to, "/v1/responses", ask.clone()).1;
    let whole = added_up(&stream(to, "/v1/responses", ask.clone()));
    for r in [&r, &whole] {
        let call = &r["output"][0];
        assert_eq!(
            (&call["type"], &call["name"], r["output"].as_array().unwrap().len()),
            (&json!("function_call"), &json!("light"), 1),
            "{r}"
        );
        assert!(call["call_id"].as_str().unwrap().starts_with("call_") && call["id"] != call["call_id"]);
        assert!(serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap()["on"].is_boolean());
        assert_eq!((&r["status"], &r["tools"], &r["tool_choice"]), (&json!("completed"), &tools, &json!("required")));
    }
    assert_eq!(r["output"][0]["arguments"], whole["output"][0]["arguments"]);
    let answered = json!([{"role": "user", "content": "Hi"}, r["output"][0], {"type": "function_call_output", "call_id": r["output"][0]["call_id"], "output": [{"type": "input_text", "text": "done"}]}]);
    let (s, r) = post(
        to,
        "/v1/responses",
        json!({"input": answered, "tools": tools, "tool_choice": {"type": "function", "name": "light"}, "parallel_tool_calls": false, "max_output_tokens": 900}),
    );
    assert_eq!((s, &r["output"][0]["name"]), (200, &json!("light")), "{r}");
}

/// The thoughts are an item of their own, and their tokens are counted.
#[test]
fn responses_with_thoughts() {
    let template = "{{ messages[0].content }}{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}";
    let to = start_with("api-responses-think", 600, settings(), template);
    let ask = json!({"input": "Hi", "max_output_tokens": 40, "temperature": 0, "reasoning": {"effort": "low"}, "reasoning_budget": 5});
    let r = post(to, "/v1/responses", ask.clone()).1;
    let whole = added_up(&stream(to, "/v1/responses", ask.clone()));
    for r in [&r, &whole] {
        let kinds: Vec<&Value> = r["output"].as_array().unwrap().iter().map(|i| &i["type"]).collect();
        assert_eq!(kinds, ["reasoning", "message"], "{r}");
        assert_eq!(r["output"][0]["content"][0]["type"], "reasoning_text");
        let thought = r["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap();
        // with those that end them, which this tokenizer has no token for
        assert!((5..20).contains(&thought), "{r}");
        assert_eq!(r["reasoning"]["effort"], "low");
    }
    assert_eq!(r["output"][0]["content"], whole["output"][0]["content"]);
    let chat = json!({"messages": hello(), "max_tokens": 40, "temperature": 0, "reasoning_budget": 5});
    let usage = post(to, "/v1/chat/completions", chat).1["usage"].clone();
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], r["usage"]["output_tokens_details"]["reasoning_tokens"]);
    let quiet = post(to, "/v1/responses", json!({"input": "Hi", "max_output_tokens": 5, "reasoning": {"effort": "none"}})).1;
    assert_eq!((&quiet["output"][0]["type"], &quiet["usage"]["output_tokens_details"]["reasoning_tokens"]), (&json!("message"), &json!(0)));
}
