use phoenix::prompt::Template;
use phoenix::reply::{Call, Stops, ToolText, Utf8, calls};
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
        assert_eq!(t.render(case["messages"].as_array().unwrap(), tools, false).unwrap(), case["prompt"], "{}", case["name"]);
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
    assert_eq!(t.render(&messages, None, true).unwrap(), "<|im_start|>user\nCount<|im_end|>\n<|im_start|>assistant\n1, 2, ");
}

#[test]
fn python_in_templates() {
    let t = |s: &str| Template::new(s.into()).unwrap().render(&[json!({"a": [true, null, "it's", 1.5, {"k": "<v>"}]})], None, false);
    assert_eq!(t("{{ messages[0].a | string }}").unwrap(), r#"[True, None, "it's", 1.5, {'k': '<v>'}]"#);
    assert_eq!(t("{{ messages[0].a | tojson }}").unwrap(), r#"[true, null, "it's", 1.5, {"k": "<v>"}]"#);
    assert_eq!(t("{{ ' ab '.strip().upper() }}").unwrap(), "AB");
    assert!(t("{{ raise_exception('no such role') }}").unwrap_err().to_string().contains("no such role"));
    assert!(Template::new("{% if %}".into()).is_err());
}

#[test]
fn what_a_tool_leaves_out() {
    let t = |s: &str| Template::new(s.into()).unwrap().render(&[json!({"role": "user"})], None, false);
    assert_eq!(t("[{{ messages[0].description | trim }}]{{ messages[0].description is defined }}").unwrap(), "[]False");
}
