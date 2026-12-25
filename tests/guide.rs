//! What a guided answer may be, and that whatever is written under a guide is that.
use phoenix::guide::{Answer, Calls, Guide};
use phoenix::reply::{Dialect, Thinking, ToolText};
use phoenix::sample::Sampler;
use serde_json::{Value, json};

/// How a model writes its calls. Qwen3's are JSON, and those of Qwen3-Coder and later are not.
const JSON: Dialect = Dialect::QwenJson;
const QWEN: Dialect = Dialect::Qwen;
const GEMMA: Dialect = Dialect::Gemma;

fn schema(s: &Value) -> Guide {
    Guide::new(QWEN, "", false, None, Answer::Json(s)).unwrap()
}

/// Whether the whole of `text` may be an answer. However it is cut into tokens, it is the same.
fn is(guide: &Guide, text: &str) -> bool {
    let fits = |size: usize| {
        let mut g = guide.clone();
        for part in text.as_bytes().chunks(size) {
            if !g.allows(part) {
                return false;
            }
            g.feed(part);
        }
        g.may_end()
    };
    let whole = fits(1);
    assert!(whole == fits(3) && whole == fits(1000), "{text:?}");
    whole
}

fn check(guide: &Guide, good: &[&str], bad: &[&str]) {
    for t in good {
        assert!(is(guide, t), "refused: {t}");
    }
    for t in bad {
        assert!(!is(guide, t), "allowed: {t}");
    }
}

#[test]
fn values_of_each_type() {
    let of = |s: Value| schema(&s);
    check(&of(json!({"type": "integer"})), &["0", "-7", "120"], &["", "-", "01", "1.5", "1e3", "\"1\"", "1 2", "-0"]);
    check(
        &of(json!({"type": "number"})),
        &["0", "-7", "1.5", "0.25", "1e3", "2.5E-7", "-0.0"],
        &["", ".5", "1.", "1e", "+1", "00", "1.5.2", "NaN", "0x1"],
    );
    check(&of(json!({"type": "boolean"})), &["true", "false"], &["True", "tru", "1", "truefalse"]);
    check(&of(json!({"type": "null"})), &["null"], &["None", "nul", ""]);
    check(
        &of(json!({"type": "string"})),
        &[r#""""#, r#""a b""#, r#""ñ 🦜 \n \" \\ \/ \u00e9 \ud83e\udd9c""#, "\"</tool_call> <|im_end|>\""],
        &["", "\"", "a", "\"a\nb\"", r#""\x""#, r#""\u00g0""#, r#""\ud83e""#, r#""\ud83e\u0041""#, r#""\udd9c""#, "\"a\" b", "\"a\t\""],
    );
    check(&of(json!({"type": ["string", "null"]})), &["\"a\"", "null"], &["5", "nulls"]);
    check(&of(json!({"enum": ["a", "ab", 5, null, [1, "x"]]})), &["\"a\"", "\"ab\"", "5", "null", "[1, \"x\"]"], &["\"b\"", "a", "55"]);
    check(&of(json!({"const": "only \"this\""})), &[r#""only \"this\"""#], &["\"other\""]);
    let any = of(json!({}));
    check(
        &any,
        &["5", "\"a\"", "null", r#"{"a": [1, {"b": true}], "c": {}}"#, "[]", "[\n  1,\n  2\n]"],
        &["{", "[1,]", "{a: 1}", "{\"a\"}"],
    );
}

#[test]
fn bytes_that_are_no_text() {
    let g = schema(&json!({"type": "string"}));
    let may = |bytes: &[u8]| g.allows(&[b"\"", bytes, b"\""].concat());
    for good in ["é", "\u{7ff}", "\u{800}", "\u{d7ff}", "\u{e000}", "\u{ffff}", "\u{10000}", "\u{10ffff}"] {
        assert!(may(good.as_bytes()), "{good:?}");
    }
    // cut, too long for what it says, a surrogate, and beyond the last one
    for bad in [
        &[0xc3][..],
        &[0x80],
        &[0xc0, 0x80],
        &[0xe0, 0x80, 0x80],
        &[0xed, 0xa0, 0x80],
        &[0xf0, 0x80, 0x80, 0x80],
        &[0xf4, 0x90, 0x80, 0x80],
    ] {
        assert!(!may(bad), "{bad:x?}");
    }
    // a character may be split between two tokens
    let mut half = g.clone();
    half.feed(b"\"\xf0\x9f");
    assert!(half.allows(b"\xa6\x9c\"") && !half.allows(b"\"") && !half.allows(b"a"));
}

#[test]
fn how_long_and_how_many() {
    let of = |s: Value| schema(&s);
    check(&of(json!({"type": "string", "minLength": 2, "maxLength": 3})), &["\"ab\"", "\"ñ\\n🦜\""], &["\"a\"", "\"abcd\""]);
    let list = of(json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}));
    check(&list, &["[1]", "[1, 2, 3]", "[1,2]", "[ 1 , 2 ]"], &["[]", "[1, 2, 3, 4]", "[\"1\"]", "[1 2]", "[1,, 2]"]);
    check(&of(json!({"type": "array", "maxItems": 0})), &["[]"], &["[1]"]);
    check(&of(json!({"items": {"type": "boolean"}})), &["[]", "[true, false]"], &["[1]", "{}"]);
}

#[test]
fn objects() {
    let g = schema(&json!({"type": "object", "required": ["city", "days"],
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"enum": ["C", "F"]}}}));
    check(
        &g,
        &[
            r#"{"city": "Lima", "days": 3}"#,
            r#"{"city":"Lima","days":3,"unit":"C"}"#,
            // in any order, and written over lines
            "{\n  \"unit\": \"F\",\n  \"days\": 3,\n  \"city\": \"Lima\"\n}",
        ],
        &[
            "{}",
            r#"{"city": "Lima"}"#,
            r#"{"city": "Lima", "days": "3"}"#,
            r#"{"city": "Lima", "days": 3, "unit": "K"}"#,
            r#"{"city": "Lima", "days": 3, "city": "Cusco"}"#,
            r#"{"city": "Lima", "days": 3, "other": 1}"#,
            r#"{"city": "Lima", "days": 3,}"#,
            r#"{"city": "Lima" "days": 3}"#,
            r#"{"city": "Lima", "days": 3} and more"#,
        ],
    );
    // it is known to be whole as soon as it is, so that no more is asked of the model
    let mut whole = g.clone();
    whole.feed(br#"{"city": "Lima", "days": 3"#);
    assert!(!whole.over() && !whole.may_end());
    whole.feed(b"}");
    assert!(whole.over() && whole.may_end());
    // nothing required
    check(&schema(&json!({"properties": {"a": {}, "ab": {}}})), &["{}", "{ }", r#"{"ab": 1}"#, r#"{"ab": 1, "a": 2}"#], &[r#"{"abc": 1}"#]);
    // others may be there if it says so, or if it names none
    let open = schema(&json!({"properties": {"a": {"type": "integer"}}, "additionalProperties": {"type": "string"}, "required": ["a"]}));
    check(&open, &[r#"{"a": 1}"#, r#"{"b": "x", "a": 1, "ab": "y"}"#], &[r#"{"a": "x"}"#, r#"{"b": 1, "a": 1}"#, r#"{"b": "x"}"#]);
    check(&schema(&json!({"type": "object"})), &["{}", r#"{"ñ 1": 1, "b": {"c": []}}"#], &["[]", "5"]);
    check(&schema(&json!({"type": "object", "additionalProperties": false})), &["{}"], &[r#"{"a": 1}"#]);
    // which is what json_object asks for
    check(&schema(&json!({"type": "object"})), &["{}", r#"{"a": [1, null]}"#], &["[]", "\"a\"", "```json\n{}\n```", ""]);
}

#[test]
fn schemas_made_of_others() {
    // as Pydantic writes them
    let g = schema(&json!({"$defs": {"Step": {"type": "object", "required": ["say"], "properties": {"say": {"type": "string"}}},
                                     "Kind": {"enum": ["a", "b"]}},
        "type": "object", "required": ["steps", "kind"],
        "properties": {"steps": {"type": "array", "items": {"$ref": "#/$defs/Step"}}, "kind": {"allOf": [{"$ref": "#/$defs/Kind"}]},
                       "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}));
    check(
        &g,
        &[r#"{"steps": [{"say": "x"}, {"say": "y"}], "kind": "b"}"#, r#"{"steps": [], "kind": "a", "note": null}"#],
        &[r#"{"steps": [{}], "kind": "b"}"#, r#"{"steps": [], "kind": "c"}"#, r#"{"steps": [], "kind": "a", "note": 1}"#],
    );
    // one that holds others of itself
    let tree = schema(&json!({"$ref": "#/definitions/node", "definitions": {"node": {"type": "object", "required": ["v"],
        "properties": {"v": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/definitions/node"}, {"type": "null"}]}}}}}));
    check(&tree, &[r#"{"v": 1}"#, r#"{"v": 1, "next": {"v": 2, "next": null}}"#], &[r#"{"v": 1, "next": {}}"#]);
    // two of one start: which one it is shows later
    let either = schema(
        &json!({"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}, "n": {"type": "integer"}}, "required": ["kind", "n"]},
        {"type": "object", "properties": {"kind": {"const": "b"}, "s": {"type": "string"}}, "required": ["kind", "s"]}]}),
    );
    check(&either, &[r#"{"kind": "a", "n": 1}"#, r#"{"kind": "b", "s": "x"}"#], &[r#"{"kind": "a", "s": "x"}"#, r#"{"kind": "b"}"#]);
    // parts that add up
    let both = schema(
        &json!({"allOf": [{"properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"properties": {"b": {"type": "null"}}, "required": ["b"]}]}),
    );
    check(&both, &[r#"{"a": 1, "b": null}"#], &[r#"{"a": 1}"#, r#"{"b": null}"#]);
}

#[test]
fn schemas_that_cannot_be_kept() {
    let why = |s: Value| Guide::new(QWEN, "", false, None, Answer::Json(&s)).err().unwrap_or_else(|| panic!("{s}"));
    assert!(why(json!({"$ref": "#/$defs/none"})).contains("#/$defs/none"));
    assert!(why(json!({"$ref": "https://example.com/schema"})).contains("example.com"));
    // it never says anything of its own
    assert!(why(json!({"$ref": "#"})).contains("itself"));
    assert!(why(json!({"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/b"}]}, "b": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}]}}, "$ref": "#/$defs/a"})).contains("itself"));
    assert!(why(json!({"type": "date"})).contains("date"));
    assert!(why(json!({"enum": []})).contains("enum"));
    assert!(why(json!({"type": "array", "minItems": 3, "maxItems": 2})).contains("minItems"));
    assert!(why(json!({"type": "object", "properties": {}, "additionalProperties": false, "required": ["a"]})).contains("`a`"));
    let many: serde_json::Map<String, Value> = (0..65).map(|i| (format!("p{i}"), json!({}))).collect();
    assert!(why(json!({"properties": many})).contains("64"));
}

/// Written without an end: it is refused some day, and does not take all the memory.
#[test]
fn nothing_goes_on_for_ever() {
    let any = schema(&json!({}));
    let mut g = any.clone();
    let deep = (0..100_000)
        .take_while(|_| {
            g.allows(b"[") && {
                g.feed(b"[");
                true
            }
        })
        .count();
    // and what is left is what serde_json reads
    assert!((30..128).contains(&deep), "{deep}");
    let closed = "[".repeat(deep) + &"]".repeat(deep);
    assert!(is(&any, &closed) && serde_json::from_str::<Value>(&closed).is_ok());
    let blank = |start: &str, with: &str| {
        let mut g = any.clone();
        g.feed(start.as_bytes());
        (0..100_000)
            .take_while(|_| {
                g.allows(with.as_bytes()) && {
                    g.feed(with.as_bytes());
                    true
                }
            })
            .count()
    };
    assert!(blank("[", " ") < 100 && blank("[", "\n") < 100 && blank("0.", "3") < 100 && blank("", "9") < 100);
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "required": ["city"], "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["C", "F"]}, "detail": {"type": "boolean"}}}}},
        {"type": "function", "function": {"name": "get", "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "object", "properties": {"text": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["text"]}}}}},
        {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}},
    ])
}

/// A guide for the answer to a prompt that opens no thoughts.
fn calls(dialect: Dialect, calls: Calls, many: bool) -> Guide {
    let tools = tools();
    Guide::new(dialect, "", false, None, Answer::Text { tools: tools.as_array().unwrap(), calls, many }).unwrap()
}

/// The calls that the server would give of `text`, by their names.
fn read(dialect: Dialect, text: &str) -> (String, Vec<(String, Value)>) {
    let mut t = ToolText::new(dialect);
    let shown = t.feed(text);
    let (rest, found) = t.finish(tools().as_array().unwrap());
    (shown + &rest, found.into_iter().map(|c| (c.name, Value::Object(c.arguments))).collect())
}

#[test]
fn calls_as_qwen3_coder_writes_them() {
    let one = "<tool_call>\n<function=get_weather>\n<parameter=city>\nSan José </\n\"x\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    let nested =
        "<tool_call>\n<function=get>\n<parameter=query>\n{\"text\": \"a\", \"tags\": [\"b\"]}\n</parameter>\n</function>\n</tool_call>";
    let bare = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    let must = calls(QWEN, Calls::Must(None), true);
    let two = format!("{one}\n{bare}");
    check(
        &must,
        &[one, nested, bare, &two],
        &[
            "",
            "Let me look.",
            &one.replace("get_weather", "get_whether"),
            &one.replace("=city", "=town"),
            &one.replace("3", "three"),
            "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n<parameter=unit>\nK\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get>\n<parameter=query>\n{\"tags\": []}\n</parameter>\n</function>\n</tool_call>",
            &format!("{one}\nDone."),
        ],
    );
    assert_eq!(read(QWEN, &two).1, [("get_weather".into(), json!({"city": "San José </\n\"x\"", "days": 3})), ("now".into(), json!({}))]);
    // Python's words, which is how its template writes them
    let python = "<tool_call>\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n<parameter=detail>\nTrue\n</parameter>\n</function>\n</tool_call>";
    assert!(is(&must, python));
    assert_eq!(read(QWEN, python).1, [("get_weather".into(), json!({"city": "", "detail": true}))]);

    // only the one asked for, and only one
    check(&calls(QWEN, Calls::Must(Some("now")), true), &[bare], &[one]);
    check(&calls(QWEN, Calls::Must(None), false), &[one, bare], &[&two]);
    // free to call: what is not a call is as it was, and what is one is whole
    let may = calls(QWEN, Calls::May, true);
    let said = format!("I'll look: a <b> <tool <function=x>.\n\n{one}");
    check(
        &may,
        &["", "Hello <", "Use `<function=f>` for that.", &said, &two, &format!("{one}\nand then {bare} done")],
        &["<tool_call>\n<function=get_weather>", "<tool_call>\n<function=other>\n</function>\n</tool_call>", "The mark is <tool_call>."],
    );
    check(&calls(QWEN, Calls::May, false), &["Hello", &said], &[&two]);
    // never: the mark cannot be written
    check(&calls(QWEN, Calls::Never, true), &["Hello <tool", "<tool_ call>"], &[bare, "<tool_call>"]);
}

/// Some quantized models leave the outer mark out, and write its end.
#[test]
fn calls_without_their_mark() {
    let may = calls(QWEN, Calls::May, true);
    let bare = "<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>";
    let ended = format!("{bare}\n</tool_call>");
    check(&may, &[bare, &ended], &["<function=get_whether>", "<function=get_weather>\n</function>", &format!("{bare} and more")]);
    for text in [bare, &ended[..]] {
        assert_eq!(read(QWEN, text), (String::new(), vec![("get_weather".into(), json!({"city": "Lima"}))]), "{text}");
    }
}

#[test]
fn calls_as_qwen3_writes_them() {
    let one = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Lima\", \"days\": 3}}\n</tool_call>";
    let now = "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>";
    let must = calls(JSON, Calls::Must(None), true);
    let two = format!("{one}\n{now}");
    check(
        &must,
        &[one, now, &two],
        &[
            "Hello",
            &one.replace("Lima\"", "Lima"),
            &one.replace("get_weather", "weather"),
            &one.replace("city", "town"),
            "<tool_call>\n<function=now>\n</function>\n</tool_call>",
        ],
    );
    assert_eq!(read(JSON, &two).1, [("get_weather".into(), json!({"city": "Lima", "days": 3})), ("now".into(), json!({}))]);
    check(&calls(JSON, Calls::May, true), &["Hello", &format!("Sure.\n{one}")], &["<tool_call>\n{}\n</tool_call>"]);
}

#[test]
fn calls_as_gemma_writes_them() {
    let one = "<|tool_call>call:get_weather{city:<|\"|>San José, {\"x\"}<|\"|>,days:3,detail:true}<tool_call|>";
    let nested = "<|tool_call>call:get{query:{text:<|\"|>a<|\"|>,tags:[<|\"|>b<|\"|>,<|\"|>c<|\"|>]}}<tool_call|>";
    let now = "<|tool_call>call:now{}<tool_call|>";
    let must = calls(GEMMA, Calls::Must(None), true);
    let two = format!("{one}{now}");
    check(
        &must,
        &[one, nested, now, &two],
        &[
            "Hello",
            &one.replace("days:3", "days:<|\"|>3<|\"|>"),
            &one.replace("city:", "town:"),
            &one.replace("get_weather", "weather"),
            "<|tool_call>call:get_weather{days:3}<tool_call|>",
            "<|tool_call>call:get_weather{city:<|\"|>a<|\"|>,unit:<|\"|>K<|\"|>}<tool_call|>",
        ],
    );
    assert_eq!(
        read(GEMMA, &two).1,
        [("get_weather".into(), json!({"city": "San José, {\"x\"}", "days": 3, "detail": true})), ("now".into(), json!({}))]
    );
    assert_eq!(read(GEMMA, nested).1, [("get".into(), json!({"query": {"text": "a", "tags": ["b", "c"]}}))]);
    let may = calls(GEMMA, Calls::May, true);
    check(&may, &["Hello", &format!("Sure.{one}")], &["<|tool_call>call:other{}<tool_call|>"]);
    check(&calls(GEMMA, Calls::Never, true), &["Hello"], &[now]);
}

/// A tool that declares nothing, or what cannot be kept, may be called as before.
#[test]
fn tools_whose_schema_says_little() {
    for parameters in [Value::Null, json!({"type": "object"}), json!({"type": "object", "properties": {"a": {"$ref": "#/nowhere"}}})] {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": parameters}}]);
        for (dialect, text) in [
            (QWEN, "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"),
            (JSON, "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>"),
            (GEMMA, "<|tool_call>call:f{a:1}<tool_call|>"),
        ] {
            let answer = Answer::Text { tools: tools.as_array().unwrap(), calls: Calls::Must(None), many: true };
            let g = Guide::new(dialect, "", false, None, answer).unwrap();
            assert!(is(&g, text) && !is(&g, &text.replacen('f', "g", 1)), "{parameters} {text}");
        }
    }
}

#[test]
fn an_answer_or_a_call() {
    let (s, tools) = (json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}), tools());
    let g = Guide::new(QWEN, "", false, None, Answer::JsonOrCalls { schema: &s, tools: tools.as_array().unwrap(), many: true }).unwrap();
    let now = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    check(&g, &[r#"{"ok": true}"#, now], &["Hello", "{}", &format!("{{\"ok\": true}}{now}")]);
}

#[test]
fn thoughts_are_free_and_what_follows_is_not() {
    let s = json!({"type": "integer"});
    let of = |dialect, prompt: &str, think| Guide::new(dialect, prompt, think, None, Answer::Json(&s)).unwrap();
    // the prompt opened them, as Qwen3.5's
    check(&of(QWEN, "Hi<think>\n", true), &["Is it 4? {\n</think>\n\n4", "</think>4"], &["4", "hm</think>\n\nfour", "hm</think>"]);
    // the model opens them if it wants, as Qwen3's
    check(&of(JSON, "Hi", true), &["4", "<think>\nhm\n</think>\n\n4"], &["<think>4", "hm</think>4"]);
    // and they were not asked for
    check(&of(QWEN, "Hi<think>\n\n</think>\n\n", false), &["4"], &["<think>\nhm\n</think>\n\n4"]);
    check(&of(GEMMA, "Hi", true), &["4", "<|channel>thought\nhm<channel|>4"], &["<|channel>thought\n4"]);
    // a call that is only thought about is none
    let (tools, must) = (tools(), Calls::Must(None));
    let answer = Answer::Text { tools: tools.as_array().unwrap(), calls: must, many: true };
    let g = Guide::new(QWEN, "Hi<think>\n", true, None, answer).unwrap();
    let now = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    check(&g, &[&format!("I'd use <tool_call>x\n</think>\n\n{now}")], &[now, &format!("hm</think>{now}{now} so")]);
    // Gemma may call without closing them
    let answer = Answer::Text { tools: tools.as_array().unwrap(), calls: must, many: true };
    let g = Guide::new(GEMMA, "Hi", true, None, answer).unwrap();
    check(&g, &["<|channel>thought\nhm<|tool_call>call:now{}<tool_call|>"], &["<|channel>thought\nhm"]);
    // and it may not think by itself, as it does at times once a tool has answered
    for (think, calls) in [(true, Calls::May), (false, Calls::May), (false, Calls::Never)] {
        let g = Guide::new(GEMMA, "Hi", think, None, Answer::Text { tools: tools.as_array().unwrap(), calls, many: true }).unwrap();
        assert!(is(&g, "4 <| 5 <|chan") && is(&g, "<|channel>thought\nhm<channel|>4") == think, "{think}");
    }
}

#[test]
fn thoughts_take_no_more_than_they_may() {
    let spent = |dialect, prompt: &str, budget, words: &[&str]| {
        let mut g = Guide::new(dialect, prompt, true, Some(budget), Answer::Free).unwrap();
        let mut n = 0;
        for w in words {
            if g.due().is_some() {
                break;
            }
            g.feed(w.as_bytes());
            n += 1;
        }
        (n, g.due())
    };
    // each word a token
    let end = Some("\n</think>\n\n");
    assert_eq!(spent(QWEN, "Hi<think>\n", 2, &["a", "b", "c", "d"]), (2, end));
    assert_eq!(spent(QWEN, "Hi<think>\n", 0, &["a"]), (0, end));
    assert_eq!(spent(QWEN, "Hi<think>\n", 5, &["a", "</think>", "c", "d", "e", "f", "g", "h"]), (8, None));
    // one that the model opens counts from there
    assert_eq!(spent(JSON, "Hi", 2, &["<think>", "a", "b", "c"]), (3, end));
    assert_eq!(spent(JSON, "Hi", 2, &["a", "b", "c", "d"]), (4, None));
    assert_eq!(spent(GEMMA, "Hi", 2, &["<|channel>", "thought", "\n", "a", "b"]), (4, Some("<channel|>")));

    // what closes them leads to the answer
    let s = json!({"type": "integer"});
    for (dialect, prompt) in [(QWEN, "Hi<think>\n"), (JSON, "<think>"), (GEMMA, "<|channel>thought")] {
        let mut g = Guide::new(dialect, prompt, true, Some(1), Answer::Json(&s)).unwrap();
        g.feed(b"a");
        let end = g.due().unwrap();
        g.feed(end.as_bytes());
        assert!(g.due().is_none() && g.allows(b"4") && !g.allows(b"a") && !g.may_end());
        // and a reader of the answer agrees
        let mut t = Thinking::after(prompt, dialect);
        assert_eq!(t.feed(&format!("a{end}4")).1 + &t.finish().1, "4");
    }
}

/// Whatever is written, out of what is allowed, can be read, and is what was asked for.
#[test]
fn anything_allowed_can_be_read() {
    // pieces as those of a vocabulary, enough of them to get to an end
    let words = [
        "\"",
        "{",
        "}",
        "[",
        "]",
        ",",
        ":",
        " ",
        "\n",
        "1",
        "0",
        "-",
        ".",
        "e",
        "a",
        "ñ",
        "\\",
        "u",
        "d8",
        "\":",
        "\": ",
        ", ",
        "true",
        "null",
        "None",
        "True",
        "<",
        ">",
        "</",
        "=",
        "\n</parameter>\n",
        "</function>\n",
        "</tool_call>",
        "<tool_call>",
        "<function=",
        "<parameter=",
        "city",
        "days",
        "unit",
        "detail",
        "query",
        "text",
        "tags",
        "get",
        "get_weather",
        "now",
        "C",
        "F",
        "<|\"|>",
        "<|tool_call>",
        "<tool_call|>",
        "call:",
        "\u{1f99c}",
        "\n\n",
        "\"city\"",
        "\"text\"",
        "\"name\"",
        "\"arguments\"",
        "<think>",
        "</think>",
        "false",
        "name",
        "arguments",
        "}\n",
    ];
    let mut rng = Sampler::new(7);
    let mut pick = |n: usize| rng.pick(&vec![0.0; n], &phoenix::sample::Sampling { temperature: 1.0, ..Default::default() }) as usize;
    let mut write = |g: &Guide| {
        let (mut g, mut text) = (g.clone(), String::new());
        for step in 0..3000 {
            if g.over() || g.may_end() && (step > 60 || pick(4) == 0) {
                return Some(text);
            }
            let may: Vec<&str> = words.iter().copied().filter(|w| g.allows(w.as_bytes())).collect();
            // a byte alone is always a way out
            if may.is_empty() {
                let b = (0..=127u8).filter(|b| g.allows(&[*b])).collect::<Vec<_>>();
                assert!(!b.is_empty(), "nothing can follow {text:?}");
                let b = b[pick(b.len())];
                g.feed(&[b]);
                text.push(b as char);
                continue;
            }
            // what ends something, more often
            let w = if step > 40 {
                may.iter().find(|w| w.contains("\n</") || w.contains("</")).copied().filter(|_| pick(3) == 0)
            } else {
                None
            };
            let w = w.unwrap_or(may[pick(may.len())]);
            g.feed(w.as_bytes());
            text += w;
        }
        None
    };
    let mut ended = 0;
    for dialect in [QWEN, JSON, GEMMA] {
        let g = calls(dialect, Calls::Must(None), true);
        for _ in 0..150 {
            let Some(text) = write(&g) else { continue };
            let (rest, found) = read(dialect, &text);
            assert!(rest.trim().is_empty() && !found.is_empty(), "{rest:?} is left of {text:?}");
            for (name, arguments) in found {
                assert!(name != "get_weather" || arguments["city"].is_string(), "{text}");
                assert!(name != "get" || arguments["query"]["text"].is_string(), "{text}");
            }
            ended += 1;
        }
    }
    let s = json!({"type": "object", "required": ["a", "text"], "properties": {"a": {"type": ["number", "null"]}, "text": {"type": "string", "maxLength": 9},
        "tags": {"type": "array", "items": {"anyOf": [{"type": "integer"}, {"$ref": "#"}]}, "maxItems": 2}}});
    for (g, any) in [(schema(&s), false), (schema(&json!({"type": "object"})), true)] {
        for _ in 0..300 {
            let Some(text) = write(&g) else { continue };
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text:?}"));
            assert!(
                v.is_object() && (any || (v["a"].is_number() || v["a"].is_null()) && v["text"].as_str().unwrap().chars().count() <= 9),
                "{text}"
            );
            ended += 1;
        }
    }
    assert!(ended > 700, "{ended}");
}

/// Who asks in a chat has to read something: the end waits for it, and neither blanks nor thoughts do.
#[test]
fn an_answer_that_is_never_empty() {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
    let may_end = |guide: Guide, written: &str| {
        let ends = |size: usize| {
            let mut g = guide.clone().never_empty();
            written.as_bytes().chunks(size).for_each(|part| g.feed(part));
            assert!(!g.is_free() || g.may_end());
            g.may_end()
        };
        assert!(ends(1) == ends(1000), "{written:?}");
        ends(1)
    };
    for (prompt, written, want) in [
        ("Hi", "", false),
        ("Hi", " \n", false),
        ("Hi", "\n4", true),
        ("Hi", "🦜", true),
        ("Hi<think>\n", "It is 4.", false),
        ("Hi<think>\n", "It is 4.</think>\n\n", false),
        ("Hi<think>\n", "It is 4.</think>\n\n4", true),
    ] {
        let free = || Guide::new(QWEN, prompt, true, None, Answer::Free).unwrap();
        assert!(free().is_free() && free().may_end());
        assert_eq!(may_end(free(), written), want, "{prompt} {written:?}");
    }
    let text =
        || Guide::new(QWEN, "", false, None, Answer::Text { tools: tools.as_array().unwrap(), calls: Calls::May, many: true }).unwrap();
    assert!(!may_end(text(), "\n") && may_end(text(), "4") && !may_end(text(), "<tool_call>\n<function="));
    assert!(may_end(text(), "<tool_call>\n<function=f>\n</function>\n</tool_call>"));
}
