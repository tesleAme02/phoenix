# Agents and chatbots

A program that talks with a model through OpenAI's API or Anthropic's can talk with yours: it only has to
be told another address. The examples on this page are whole programs, and have been run as they are, with
version 3.76.1 of OpenAI's library.

[Serve the model](#serve-the-model) ·
[A chatbot](#a-chatbot) ·
[An agent](#an-agent) ·
[Answers for a program](#answers-for-a-program) ·
[Thoughts](#thoughts) ·
[A program that exists already](#a-program-that-exists-already) ·
[What makes it wait](#what-makes-it-wait)

## Serve the model

```sh
phoenix serve model --name local --ctx 16384
```

`--ctx` is how many tokens a conversation may have, with its instructions, its tools and all that was
said: 8192 if you do not say. An agent for code may start with 5000 before you ask it anything. The memory
for the whole conversation is set aside from the start, so a longer one leaves less for the experts, or
does not fit. `phoenix doctor model --ram 3.5 --ctx 16384` says it without loading the model.

| Model | `--ram` | Longest `--ctx` that fits | Good for |
|---|---|---|---|
| Qwen3.6-35B-A3B, Q3_K_M | 3.5 | some 45,200 | agents, with tools and long tasks |
| Qwen3-Coder-30B-A3B, Q2_K | 2.8 | some 22,500 | code |
| Gemma 4 E4B, Q4_K_M | 3.8 | some 23,700; 18,600 with its drafter | chatbots: the first to answer |
| Gemma 4 E4B, [mobile](../README.md#gemma-4-in-29-gb) | 2.9 | some 33,700; 23,500 with its drafter | the same, faster, and longer conversations |

The examples take the address and [your key](api-keys.md) from the environment, as both libraries do:

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-phoenix-...
```

Without keys any text will do for the second, but the library wants one.

With [the drafter that Google makes for it](../README.md#a-drafter-for-gemma-4), Gemma 4 writes the same
text 1.5 to 2.4 times as fast.

## A chatbot

The program keeps the conversation and sends all of it each time, as with those companies; phoenix reads
only what is new.

```python
from openai import OpenAI

client = OpenAI()
talk = [{"role": "system", "content": "You are the assistant of a bakery. Answer in two sentences at most."}]
while question := input("> "):
    talk.append({"role": "user", "content": question})
    answer = ""
    for chunk in client.chat.completions.create(model="local", messages=talk, stream=True):
        if chunk.choices and (text := chunk.choices[0].delta.content):
            print(text, end="", flush=True)
            answer += text
    print()
    talk.append({"role": "assistant", "content": answer})
```

## An agent

An agent is the same loop with tools: the model asks for one, the program runs it and says what came out,
until the model answers with text. phoenix does not run the tools, but it sees that each call can be made:
to one of them, with the arguments that it requires, of their type.

```python
import json
from openai import OpenAI

client = OpenAI()

def stock(product):
    return {"bread": 12, "cake": 0}[product]

tools = [{"type": "function", "function": {
    "name": "stock", "description": "How many of a product are left today.",
    "parameters": {"type": "object", "required": ["product"],
                   "properties": {"product": {"type": "string", "enum": ["bread", "cake"]}}}}}]
talk = [{"role": "user", "content": "How much bread is left?"}]
for _ in range(8):  # the turns that you let it take
    turn = client.chat.completions.create(model="local", messages=talk, tools=tools).choices[0].message
    talk.append(turn)
    if not turn.tool_calls:
        print(turn.content)
        break
    for call in turn.tool_calls:
        result = stock(**json.loads(call.function.arguments))
        talk.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
```

- `tool_choice="required"` makes it call one, `{"type": "function", "function": {"name": "stock"}}` this
  one, and `"none"` none: phoenix tells the model so, or it would write its call as text.
  `parallel_tool_calls=False` makes it call one at a time.
- **It always says something.** When a tool answers with a whole sentence, Gemma 4 would end there, and
  whoever asked would get an empty answer: phoenix does not let a chat end before it has a text or a call.
- **Gemma 4 reads its turns as it wrote them.** Its own template puts what it said before a call after what
  the tool answered. With "I will edit it now" as the last thing it read, it made the same call again [more
  than half of the times](benchmark.md#what-gemma-said-before-a-call): phoenix puts the text back in its place.
- **With `client.responses.create`** it is the same, sending all the items each time: phoenix keeps no
  responses, so there is no `previous_response_id`.
- **With Anthropic's library**, use its `tools`, or its tool runner, which does the loop for you.
- **The smallest models** often answer without looking at the tools. Those of the table above use them.

## Answers for a program

With a schema the answer is always JSON that follows it, unless `max_tokens` cuts it before its end: there
is no need to ask again. It can still be wrong in what it says, and there are [a few things of a
schema](../README.md#the-server) that phoenix does not keep.

```python
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel

class Order(BaseModel):
    product: Literal["bread", "cake"]
    amount: int
    for_today: bool

answer = OpenAI().chat.completions.parse(
    model="local",
    messages=[{"role": "user", "content": "Two cakes for tomorrow, please."}],
    response_format=Order,
)
print(answer.choices[0].message.parsed)
```

## Thoughts

Qwen3, Qwen3.5, Qwen3.6 and Gemma 4 can think before they answer. It is off, as it takes time: any
`reasoning_effort` but `"none"` turns it on, and all of them the same. What limits it is
`reasoning_budget`, in tokens, a parameter that NVIDIA's API has and OpenAI's has not:

```python
from openai import OpenAI

answer = OpenAI().chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "A train leaves at 15:10 and takes 2 h 55 min. When does it arrive?"}],
    extra_body={"reasoning_budget": 300},
)
print(answer.choices[0].message.reasoning_content)
print(answer.choices[0].message.content)
```

Anthropic's library says the same with `thinking={"type": "enabled", "budget_tokens": 1024}`. When the
budget is spent, phoenix closes the thoughts and the model answers with what it has.

## A program that exists already

Look in its settings for "OpenAI compatible" or "custom provider": it will ask for the address, the key and
the name of the model. [For opencode](../README.md#use-it-in-opencode-or-another-agent), an agent for code, it is a
file `opencode.json`, in `~/.config/opencode` for all your projects or in the folder of one.

`limit.context` is the number given to `--ctx`: with it, the program shortens the conversation before it is
too long. phoenix answers with an error, `context_length_exceeded`, to one that is.

## What makes it wait

Reading. On a Mac M1, the 5000 tokens with which an agent for code starts take Gemma 4 some 20 seconds, and
Qwen3.6 and Qwen3-Coder a little over a minute; on a hot or busy Mac, half as long again. What was read before
is not read again: the questions that follow take seconds, and so does the first one of another session, as
it has the same instructions and tools. For that:

- **What changes goes last.** Everything after the first change is read again. The time or the user's name
  in the first line of the instructions costs all of them each time: put them at the end, or in the last
  message.
- **The tools stay the same** from beginning to end of a conversation, and in the same order. To ask for an
  answer without calls, leave them there and say `tool_choice: "none"`.
- **Conversations may take turns.** Those that wait are kept on disk and come back in one to three
  seconds. But one is answered at a time: eight more wait, and the next ones get a 429 and have to come
  back.
- **Patience in the client.** Some give up if there is no text in 30 seconds. While it reads, phoenix sends
  a comment every ten seconds to keep the connection open; but if a program counts the time to the first
  word, give it two or three minutes.
