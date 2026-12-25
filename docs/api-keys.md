# API keys

A key is what a program, another machine or another person shows to use the model that phoenix
serves, as they would with OpenAI's API or Anthropic's. Make as many as you want: each can be revoked
without touching the others.

[In three steps](#in-three-steps) ·
[Make, list and revoke](#make-list-and-revoke) ·
[Use it in a program](#use-it-in-a-program) ·
[From another machine](#from-another-machine) ·
[From the internet](#from-the-internet) ·
[When it is refused](#when-it-is-refused) ·
[How they are kept](#how-they-are-kept)

## In three steps

1. Make a key, with a name that says who will use it. It is shown only this once: copy it.

   ```sh
   phoenix key new phone
   ```

2. Serve the model. `--name` is what programs will call it; without it the model keeps its own name,
   which phoenix says when it starts.

   ```sh
   phoenix serve model --name local
   ```

3. Ask, from another terminal, with your key in the place of `sk-phoenix-...`:

   ```sh
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H "Authorization: Bearer sk-phoenix-..." \
     -H "Content-Type: application/json" \
     -d '{"model": "local", "messages": [{"role": "user", "content": "Say hello."}]}'
   ```

   The text of the answer is in `choices[0].message.content`.

## Make, list and revoke

```console
$ phoenix key new phone
sk-phoenix-...
Keep it now: it is not shown again. From now on, phoenix serve asks everybody for a key.

$ phoenix key list
laptop  3 days ago
phone   less than a day ago

$ phoenix key revoke phone
phone can no longer be used.
```

- **One for each program or person**, so that revoking one leaves the rest as they are. A name is one
  word.
- **It works at once.** The server reads the list at each request: there is no need to restart it after
  making a key or revoking one.
- **A lost key cannot be shown again.** Revoke it and make another.
- **To change one without a pause**, make the new one with another name, put it in the program, and
  then revoke the old one.
- **It can go straight to its place**, as only the key is written to the standard output:
  `phoenix key new phone | pbcopy` copies it on a Mac, `| clip` on Windows, and
  `KEY=$(phoenix key new phone)` keeps it in a script.

## Use it in a program

A program asks for three things. In an application's settings they are usually under "OpenAI
compatible" or "custom provider".

| | With OpenAI's API | With Anthropic's API |
|---|---|---|
| Address, or base URL | `http://127.0.0.1:8000/v1` | `http://127.0.0.1:8000` |
| Key | `sk-phoenix-...` | `sk-phoenix-...` |
| Model | the name it is served with, `local` above | the same |

**In the environment**, where the libraries of both companies look for them, and many programs too:

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-phoenix-...

export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_API_KEY=sk-phoenix-...
```

**In Python**, with OpenAI's library:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-phoenix-...")
answer = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(answer.choices[0].message.content)
```

or with Anthropic's:

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8000", api_key="sk-phoenix-...")
answer = client.messages.create(
    model="local",
    max_tokens=500,
    messages=[{"role": "user", "content": "Say hello."}],
)
print(answer.content[0].text)
```

**With any HTTP client**, the key goes in `Authorization: Bearer` or in `x-api-key`: both APIs take
either. With `"stream": true` the answer comes as it is written:

```sh
curl -N http://127.0.0.1:8000/v1/messages \
  -H "x-api-key: sk-phoenix-..." \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "max_tokens": 500, "stream": true,
       "messages": [{"role": "user", "content": "Say hello."}]}'
```

This says which model it serves:

```sh
curl http://127.0.0.1:8000/v1/models -H "Authorization: Bearer sk-phoenix-..."
```

The examples on this page have been run as they are, with version 3.76.1 of OpenAI's library and 2.25.0
of Anthropic's. [Agents and chatbots](agents.md) has longer ones: a chatbot, an agent with tools and
answers that follow a schema.

Do not leave a key in code that you publish: without `api_key`, both libraries take it from the
environment.

## From another machine

phoenix listens to this machine only. This lets in the others on its network:

```sh
phoenix serve model --name local --host 0.0.0.0
```

They put this machine's address where it says `127.0.0.1`, as in `http://192.168.1.20:8000/v1`. A Mac
shows its own with `ipconfig getifaddr en0`, Linux with `hostname -I` and Windows with `ipconfig`.

**phoenix does not encrypt**: keys and conversations cross that network as they are. Do it only on a
network that you trust, and do not open the port in the router: for the internet, use a tunnel.

## From the internet

Leave phoenix on this machine and put before it a tunnel that encrypts. With
[Tailscale](https://tailscale.com/docs/features/tailscale-funnel):

1. Install it and sign in. On a Mac, the app from Tailscale's site installs the `tailscale` command from
   its settings.
2. Make a key, if there is none: without keys, phoenix refuses what the tunnel brings.
3. Serve the model as always, `phoenix serve model --name local`, and in another terminal:

   ```sh
   tailscale funnel 8000
   ```

The first time, it opens a page that asks you to allow it. Then it gives a public address, like
`https://machine.network.ts.net`, which programs put where it said `http://127.0.0.1:8000`; it can take
some minutes to work. Ctrl+C closes it.

If only your own devices will use it, `tailscale serve 8000` gives the address to them and to nobody
else.

- Tailscale decrypts on your machine, so it sees neither keys nor conversations. Cloudflare's tunnels
  decrypt on theirs, and the quick ones, without an account, hold streamed answers back.
- What comes through a tunnel of bare TCP, as `ssh -R`, looks to phoenix like this machine's own
  programs: with one of those, nothing but a key keeps others out.
- It has been tried behind a stand-in that treats requests as Tailscale does, and not yet behind
  Tailscale itself.

**A web page** that calls phoenix from the browser also needs its address to be allowed, with
`phoenix serve model --origin https://its.address`. Whoever opens the page can read the key in it.

## When it is refused

| Answer | Why | What to do |
|---|---|---|
| 401, `invalid_api_key` | the request brings no key, or a mistyped or revoked one | look for its name in `phoenix key list`, or make another |
| 403, `Host ... is only allowed with a key` | there are no keys, and it comes from another machine or through a tunnel | make one and send it |
| 403, `Origin ... is not allowed` | a web page is asking | serve with the `--origin` that the message says |
| 404, `model_not_found` | it asks for another model | use the name that the message says |
| 429, `queue_full` or `queue_timeout` | it answers one request at a time, and eight more wait, up to five minutes | ask again later |

`curl http://127.0.0.1:8000/health` answers without a key, and says only whether the server works.

## How they are kept

- `~/.phoenix/keys`, in your user's folder, has a line for each: its name, when it was made and its
  SHA-256. The key itself is nowhere, and it cannot be worked out from there. On macOS and Linux only
  your user can read the file.
- From the first key on, everybody needs one, this machine's programs too. With all of them revoked,
  nobody gets in. To serve without keys again, delete the file and restart the server.
- `PHOENIX_API_KEY` in the server's environment adds one of your choice, for a service or a container.
  `--api-key KEY` does the same, but others can see it in the machine's list of processes.
- Who has a key can use the model, and nothing else: neither read your files nor make keys. There are
  no limits, expiry or count of use for each key yet.
