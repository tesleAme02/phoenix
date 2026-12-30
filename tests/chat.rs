use phoenix::prompt::Template;
use phoenix::reply::{Call, Dialect, Stops, Thinking, ToolText, Utf8, calls, gemma_calls};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!("golden/chat.json")).unwrap()
}

/// The official template of Qwen3-Coder against colibri's rendering, which its tests compare with
/// jinja2's byte for byte.
#[test]
fn prompts_match_colibri() {
    let t = Template::new(include_str!("golden/qwen3_coder_chat_template.jinja").into()).unwrap();
    for case in golden()["prompts"].as_array().unwrap() {
        let tools = Some(&case["tools"]).filter(|t| !t.is_null());
        assert_eq!(t.render(case["messages"].as_array().unwrap(), tools, false, false).unwrap(), case["prompt"], "{}", case["name"]);
    }
}

fn plain(calls: &[Call]) -> Value {
    calls.iter().map(|c| json!([c.name, c.arguments])).collect()
}

#[test]
fn tool_calls_match_colibri() {
    let g = golden();
    let tools = g["tools"].as_array().unwrap();
    for case in g["replies"].as_array().unwrap() {
        let reply = case["reply"].as_str().unwrap();
        // a value without an end, that phoenix takes up to the next one: see the test that follows
        if reply.contains("<parameter=maybnction=f>\n</function>") {
            continue;
        }
        for (key, tools) in [("whole", &tools[..]), ("no_tools", &[])] {
            let (text, found) = calls(reply, tools);
            assert_eq!(json!([text.trim(), plain(&found)]), case[key], "{key}: {reply:?}");
        }
        // however it is cut
        for size in [1, 3, 1000] {
            let mut t = ToolText::default();
            let mut shown = String::new();
            for part in reply.chars().collect::<Vec<_>>().chunks(size) {
                shown += &t.feed(&part.iter().collect::<String>());
            }
            let (rest, found) = t.finish(tools);
            assert_eq!(json!([shown + &rest, plain(&found)]), case["stream"], "in {size}: {reply:?}");
        }
    }
}

/// An agent may write about agents.
#[test]
fn a_call_may_say_how_calls_end() {
    let tools = [json!({"function": {"name": "f", "parameters": {"properties": {"text": {"type": "string"}, "n": {"type": "integer"}}}}})];
    for said in ["a</function>\n</tool_call> b", "<tool_call>\n<function=f>\n</function>\n</tool_call>"] {
        let qwen = format!(
            "Now: <tool_call>\n<function=f>\n<parameter=text>\n{said}\n</parameter>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
        );
        let json = format!("Now: <tool_call>\n{{\"name\": \"f\", \"arguments\": {}}}\n</tool_call>", json!({"text": said, "n": 1}));
        for reply in [qwen, json] {
            let (text, found) = calls(&reply, &tools);
            assert_eq!((text.as_str(), plain(&found)), ("Now: ", json!([["f", {"text": said, "n": 1}]])), "{reply}");
        }
    }
}

#[test]
fn text_before_a_call_is_shown_at_once() {
    let mut t = ToolText::default();
    assert_eq!(t.feed("I will look <"), "I will look ");
    assert_eq!(t.feed("b> and <tool"), "<b> and ");
    assert_eq!(t.feed("_call>\n<function=f>"), "");
    assert_eq!(t.feed("\n</function>\n</tool_call>"), "");
    assert_eq!(t.finish(&[]), (String::new(), vec![Call { name: "f".into(), arguments: Default::default() }]));
}

#[test]
fn characters_split_between_tokens() {
    let mut u = Utf8::default();
    let bytes = "a🦜é".as_bytes();
    let parts: Vec<String> = bytes.iter().map(|b| u.feed(&[*b])).collect();
    assert_eq!(parts, ["a", "", "", "", "🦜", "", "é"]);
    assert_eq!(u.feed(b"\xff\xf0\x9f"), "\u{FFFD}");
    assert_eq!(u.finish(), "\u{FFFD}");
    assert_eq!(u.finish(), "");
}

#[test]
fn stops_are_never_shown() {
    let mut s = Stops::new(vec!["END".into(), "ÑU".into()]);
    assert_eq!(s.feed("one EN"), "one ");
    assert_eq!(s.feed("tail Ñ"), "ENtail ");
    assert_eq!(s.feed("Ux END"), "");
    assert_eq!((s.feed("more"), s.finish(), s.matched.as_deref()), (String::new(), String::new(), Some("ÑU")));
    let mut s = Stops::new(vec!["END".into()]);
    assert_eq!(s.feed("the EN"), "the ");
    assert_eq!((s.finish(), s.matched), ("EN".into(), None));
}

#[test]
fn an_open_answer_is_gone_on_with() {
    let t = Template::new(include_str!("golden/qwen3_coder_chat_template.jinja").into()).unwrap();
    let messages = [json!({"role": "user", "content": "Count"}), json!({"role": "assistant", "content": "1, 2, "})];
    assert_eq!(t.render(&messages, None, true, false).unwrap(), "<|im_start|>user\nCount<|im_end|>\n<|im_start|>assistant\n1, 2, ");
}

/// Where the template takes no system message but the first, it goes at the foot of the last one that
/// is not the model's.
#[test]
fn a_note_at_the_end() {
    let write = "{% for m in messages %}[{{ m.role }}: {{ m.content }}]{% endfor %}";
    let first = "{% for m in messages %}{% if m.role != 'system' or loop.first %}[{{ m.role }}: {{ m.content }}]{% endif %}{% endfor %}";
    let talk = |roles: &[&str]| roles.iter().map(|r| json!({"role": r, "content": "Hi"})).collect::<Vec<_>>();
    let noted = |template: &str, roles: &[&str]| {
        let (t, mut messages) = (Template::new(template.into()).unwrap(), talk(roles));
        t.note(&mut messages, "Now.");
        t.render(&messages, None, false, false).unwrap()
    };
    assert_eq!(noted(write, &["user", "tool"]), "[user: Hi][tool: Hi][system: Now.]");
    assert_eq!(noted(first, &["system", "user", "tool"]), "[system: Hi][user: Hi][tool: Hi\n\nNow.]");
    assert_eq!(noted(first, &["user", "assistant"]), "[user: Hi\n\nNow.][assistant: Hi]");
}

/// Gemma's template writes what a message says after its calls and what the tools answered. Gemma said
/// it before, and when it reads it last it calls again.
#[test]
fn what_is_said_before_a_call_stays_before_it() {
    let write = "{% for m in messages %}[{{ m.role }}: {{ m.reasoning_content }}\
                 {% for c in m.tool_calls or [] %}CALL{{ c.function.name }} {% endfor %}{{ m.content }}]{% endfor %}";
    let talk = [
        json!({"role": "user", "content": "Fix it"}),
        json!({"role": "assistant", "content": "I will.", "reasoning_content": "How? ", "tool_calls": [{"function": {"name": "edit"}}]}),
        json!({"role": "tool", "content": "Done"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "test"}}]}),
    ];
    let read = |call: &str| Template::new(write.replace("CALL", call)).unwrap().render(&talk, None, false, false).unwrap();
    assert_eq!(
        read("<|tool_call>call:"),
        "[user: Fix it][assistant: How? I will.][assistant: <|tool_call>call:edit ][tool: Done][assistant: <|tool_call>call:test ]"
    );
    assert_eq!(read("<function="), "[user: Fix it][assistant: How? <function=edit I will.][tool: Done][assistant: <function=test ]");
}

#[test]
fn python_in_templates() {
    let t = |s: &str| Template::new(s.into()).unwrap().render(&[json!({"a": [true, null, "it's", 1.5, {"k": "<v>"}]})], None, false, false);
    assert_eq!(t("{{ messages[0].a | string }}").unwrap(), r#"[True, None, "it's", 1.5, {'k': '<v>'}]"#);
    assert_eq!(t("{{ messages[0].a | tojson }}").unwrap(), r#"[true, null, "it's", 1.5, {"k": "<v>"}]"#);
    assert_eq!(t("{{ ' ab '.strip().upper() }}").unwrap(), "AB");
    assert!(t("{{ raise_exception('no such role') }}").unwrap_err().to_string().contains("no such role"));
    assert!(Template::new("{% if %}".into()).is_err());
}

#[test]
fn what_a_tool_leaves_out() {
    let t = |s: &str| Template::new(s.into()).unwrap().render(&[json!({"role": "user"})], None, false, false);
    assert_eq!(t("[{{ messages[0].description | trim }}]{{ messages[0].description is defined }}").unwrap(), "[]False");
}

#[test]
fn thoughts_and_answer() {
    let split = |prompt: &str, reply: &str, size: usize| {
        let mut t = Thinking::after(prompt, Dialect::Qwen);
        let (mut a, mut b) = (String::new(), String::new());
        for part in reply.chars().collect::<Vec<_>>().chunks(size) {
            let (x, y) = t.feed(&part.iter().collect::<String>());
            (a, b) = (a + &x, b + &y);
        }
        let (x, y) = t.finish();
        (a + &x, b + &y)
    };
    for size in [1, 2, 5, 100] {
        for (prompt, reply, want) in [
            ("a\n<think>\n", "It is 4.\n</think>\n\nFour. <think> is a mark", ("It is 4.\n", "Four. <think> is a mark")),
            ("a\n", "\n<think>\nIt is 4.</think>Four", ("\nIt is 4.", "Four")),
            ("a\n", "Four </think> is a mark, and <think> too", ("", "Four </think> is a mark, and <think> too")),
            ("a<think>", "cut in the mid", ("cut in the mid", "")),
            ("a<think>\n\n</think>\n\n", " x < y", ("", " x < y")),
            ("a", "<thin", ("", "<thin")),
        ] {
            assert_eq!(split(prompt, reply, size), (want.0.into(), want.1.into()), "{reply:?} in {size}");
        }
    }
}

#[test]
fn calls_as_json() {
    let tools = [json!({"type": "function", "function": {"name": "f"}})];
    let ok =
        "Now:\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": [1, \"}\"]}}\n</tool_call>\n<tool_call>{\"name\": \"f\"}</tool_call>";
    let (text, found) = calls(ok, &tools);
    assert_eq!((text.trim(), plain(&found)), ("Now:", json!([["f", {"a": [1, "}"]}], ["f", {}]])));
    for bad in [
        "<tool_call>{\"name\": \"g\"}</tool_call>",
        "<tool_call>{\"name\": </tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": 5}</tool_call>",
        "<tool_call>{\"name\"",
    ] {
        assert_eq!(calls(bad, &tools), (bad.into(), Vec::new()));
    }
}

/// Gemma 4's calls, as llama.cpp reads them (common/parsers/gemma4.cpp): strings between <|"|>, keys
/// bare or quoted, and JSON's numbers, booleans, null, lists and objects.
#[test]
fn gemma_call_arguments() {
    let f = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}});
    let tools = [f, json!({"type": "function", "function": {"name": "get_weather"}})];
    let reply = "Miro.\n<|tool_call>call:f{a:<|\"|>x, {y}: \"z\"\nü<|\"|>,b:-1.5e3,c:[1, {d:true}],e:null}<tool_call|>\
                 <|tool_call>call:get_weather{<|\"|>city<|\"|>:<|\"|>Lima<|\"|>,\"days\": 2,'u':{}}<tool_call|>";
    let (text, found) = gemma_calls(reply, &tools);
    assert_eq!(text, "Miro.\n");
    let want = json!([["f", {"a": "x, {y}: \"z\"\nü", "b": -1.5e3, "c": [1, {"d": true}], "e": null}], ["get_weather", {"city": "Lima", "days": 2, "u": {}}]]);
    assert_eq!(plain(&found), want);
    for bad in [
        // not declared, without what is required, a string or a call that does not end, a value that is none, no call:
        "<|tool_call>call:g{}<tool_call|>",
        "<|tool_call>call:f{b:1}<tool_call|>",
        "<|tool_call>call:f{a:<|\"|>x}<tool_call|>",
        "<|tool_call>call:f{a:<|\"|>x<|\"|>}",
        "<|tool_call>call:f{a:x}<tool_call|>",
        "<|tool_call>f{a:<|\"|>x<|\"|>}<tool_call|>",
    ] {
        assert_eq!(gemma_calls(bad, &tools), (bad.into(), Vec::new()), "{bad}");
    }
    // however it is cut while it is written
    for size in [1, 3, 1000] {
        let mut t = ToolText::new(Dialect::Gemma);
        let mut shown = String::new();
        for part in reply.chars().collect::<Vec<_>>().chunks(size) {
            shown += &t.feed(&part.iter().collect::<String>());
        }
        let (rest, calls) = t.finish(&tools);
        assert_eq!((shown + &rest, plain(&calls)), (text.clone(), want.clone()), "in {size}");
    }
}

/// Gemma 4 thinks in a channel, which a call to a tool may close too.
#[test]
fn gemma_thinking_splits_channel() {
    let split = |prompt: &str, reply: &str, size: usize| {
        let mut t = Thinking::after(prompt, Dialect::Gemma);
        let (mut a, mut b) = (String::new(), String::new());
        for part in reply.chars().collect::<Vec<_>>().chunks(size) {
            let (x, y) = t.feed(&part.iter().collect::<String>());
            (a, b) = (a + &x, b + &y);
        }
        let (x, y) = t.finish();
        (a + &x, b + &y)
    };
    let call = "<|tool_call>call:f{}<tool_call|>";
    for size in [1, 2, 5, 100] {
        for (prompt, reply, want) in [
            ("<|turn>model\n", "<|channel>thought\nA<channel|>B", ("A", "B")),
            // thoughts after the answer has begun, an empty channel at its end and a stray end, as
            // llama.cpp's parser takes them: the marks are control tokens, never text
            ("<|turn>model\n", "B<|channel>thought\nA<channel|>C", ("A", "BC")),
            ("<|turn>model\n", "Answer.<|channel>thought\n<channel|>", ("", "Answer.")),
            ("<|turn>model\n", "Answer.<channel|>", ("", "Answer.")),
            ("<|tool_response><|channel>thought\n", "A\n<channel|>\nB", ("A\n", "B")),
            ("<|turn>model\n", &format!("<|channel>thought\nA{call}"), ("A", call)),
            ("<|turn>model\n", "<think>x</think>y", ("", "<think>x</think>y")),
        ] {
            assert_eq!(split(prompt, reply, size), (want.0.into(), want.1.into()), "{reply:?} in {size}");
        }
    }
    assert_eq!(Dialect::of("{{- '<|tool_call>call:' + function['name'] -}}"), Dialect::Gemma);
    assert_eq!(Dialect::of(include_str!("golden/qwen3_coder_chat_template.jinja")), Dialect::Qwen);
}
