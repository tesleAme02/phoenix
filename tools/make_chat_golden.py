#!/usr/bin/env python3
"""Writes tests/golden/chat.json: prompts and tool calls as colibri's server makes them.

    python3 tools/make_chat_golden.py <colibri checkout>
"""
import json, os, random, shutil, sys
colibri = sys.argv[1]; here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "golden")
sys.path[:0] = [colibri + "/c", colibri + "/c/tests"]
import openai_server as s
import test_qwen3_coder_chat_template as t
shutil.copy(colibri + "/c/tests/fixtures/qwen3_coder_chat_template.jinja", here)

cases = getattr(t, "CASES")
cases = cases.items() if isinstance(cases, dict) else enumerate(cases)
prompts = []
for name, case in cases:
    messages, tools = (case["messages"], case.get("tools")) if isinstance(case, dict) else case[-2:]
    prompts.append({"name": str(name), "messages": messages, "tools": tools, "prompt": s.render_chat_qwen3_coder(messages, tools)})

prop = {"city": {"type": "string"}, "days": {"type": "integer"}, "ratio": {"type": "number"}, "metric": {"type": "boolean"},
        "tags": {"type": "array"}, "where": {"type": "object"}, "note": {"type": ["string", "null"]}, "any": {},
        "maybe": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "ref": {"$ref": "#/$defs/N"}}
tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": prop, "$defs": {"N": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "closed", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}}},
         {"type": "function", "function": {"name": "strict", "strict": True, "parameters": {"type": "object", "properties":
             {"a": {"type": "string"}, "b": {"type": ["string", "null"]}}, "required": ["a", "b"]}}},
         {"type": "function", "function": {"name": "none"}}]
call = lambda n, *p: "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (n, "".join("<parameter=%s>\n%s\n</parameter>\n" % x for x in p))
replies = ["", "plain text", "Let me look.\n\n" + call("f", ("city", "Lima")), call("f", ("city", "Lima")) + "\n" + call("f", ("days", "3")),
    call("f", ("days", "3"), ("ratio", "0.5"), ("metric", "True"), ("tags", '["a", 1]'), ("where", '{"x": {"y": 2}}'), ("note", "None"), ("any", "12")),
    call("f", ("metric", "false"), ("maybe", "null"), ("ref", "7"), ("city", "two\nlines\n\nand more")), call("f", ("maybe", "4"), ("days", "3.0")),
    call("f", ("days", "three")), call("f", ("days", "3.5")), call("f", ("tags", "{}")), call("f", ("metric", "yes")), call("unknown", ("a", "1")),
    call("f", ("city", "a"), ("city", "b")), call("closed", ("a", "1")), call("closed", ("b", "1")), call("strict", ("a", "1")), call("strict", ("b", "1")),
    call("none"), call("f"), call("f", ("city", "")), "a" + call("f", ("days", "x")) + "b" + call("f", ("days", "1")) + "c",
    "<tool_call>\n<function=f>\n<parameter=city>\nLi", "<tool_call>\n<function=f>\n<parameter=city>\nLima\n</parameter>\n</function>",
    "<function=f>\n<parameter=city>\nLima\n</parameter>\n</function>", "Text <function=f>\n</function>", "<function=f>\n</function>\n<function=unknown>\n</function>",
    "<tool_call><function=f><parameter=city>\nLima\n</parameter></function></tool_call> after", "<tool_call>\n<function=f>\nstray\n</function>\n</tool_call>",
    "Use <tool_call> like this", "<tool_call>\n" + call("f", ("city", "x")), call("f", ("city", "ñandú 🦙 </parameter> x")), call("f", ("city", "<b>&amp;</b>"))]
r = random.Random(5)
whole = "".join(replies)
for _ in range(300):   # the same pieces, broken and joined at random
    parts = []
    for _ in range(r.randrange(1, 4)):
        a = r.randrange(len(whole)); parts.append(whole[a:a + r.randrange(1, 160)])
    replies.append("".join(parts))
out = []
sys.stderr = open(os.devnull, "w")
for reply in replies:
    row = {"reply": reply}
    for key, strip, ts in (("whole", True, tools), ("stream", False, tools), ("no_tools", True, None)):
        text, calls = s.parse_qwen_tool_calls(reply, ts, strip_text=strip)
        row[key] = [text, [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in calls]]
    out.append(row)
json.dump({"tools": tools, "prompts": prompts, "replies": out}, open(here + "/chat.json", "w"), ensure_ascii=False)
