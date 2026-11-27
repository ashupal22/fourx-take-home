# Acme Foods AP agent: a small agent harness

A command-line agent for an accounts payable clerk. It reads invoices, checks vendors and
the ledger, and posts to `ledger.py` only after the clerk approves. The loop, the provider
conversion, storage, approval and stop are all hand-written (no agent frameworks). The brief
is in [ASSIGNMENT.md](ASSIGNMENT.md).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install google-genai groq python-dotenv pytest
printf "GEMINI_API_KEY=...\nGROQ_API_KEY=...\n" > .env
python ledger.py reset
python agent.py --conversation demo        # /model groq, /approve, /decline <reason>, /quit
pytest -q                                   # harness tests with a fake model, no keys needed
SLOW_TOOLS=3 python agent.py ...            # each read takes 3s, to try Ctrl-C
```

Providers: **Google Gemini** (`google-genai`, default `gemini-2.5-flash`) and **Groq**
(`groq`, default `openai/gpt-oss-120b`). Override with `GEMINI_MODEL` / `GROQ_MODEL`.

| File | What it does |
|---|---|
| `agent.py` | The loop, approval, stop, CLI |
| `tools.py` | Tool schemas and code, and the posting checks |
| `providers.py` | One adapter per provider: neutral history ⇄ SDK format |
| `store.py` | Conversations in SQLite |

## What is saved, where, when

`conversations.db` (SQLite, git-ignored). Table `conversations` holds each conversation's
current provider; table `messages` holds one row per message as JSON. Each message is
committed **the moment it exists**: the clerk's message before the model is called, the
model's reply as soon as it arrives, each tool result as soon as the tool returns.

There is no separate "pending approval" record. A `post_invoice` tool call with no tool
result after it *is* the pending approval. On start, the program finds unanswered tool
calls and carries on: it re-shows the approval (re-running the checks first).

## The conversation format, and switching providers

History is stored in a neutral format, not any provider's:
`user {content}`, `assistant {content, tool_calls: [{id, name, args}]}`,
`tool {tool_call_id, name, content}`. Each call, the active adapter converts the whole history:
Groq to OpenAI-style `tool_calls` / `role: tool` messages; Gemini to `Content` with
`function_call` / `function_response` parts (parallel results grouped into one turn).
`/model groq` just changes which adapter runs next, so earlier tool calls and results carry
over and you can switch back. Gemini's thought signatures are kept on the tool call so
Gemini can replay its own turns; calls made by Groq get Google's documented placeholder
signature.

## Approval

The model can only ask for `post_invoice(invoice_id)`. Our code then builds what would be
posted from the invoice file and `vendors.json` (never from the model's words) and checks:
the invoice exists, the vendor is on the list and **active**, and the ledger has no entry
with the same vendor and invoice number. If a check fails, the model gets the reason and
the clerk is never asked. Otherwise the clerk sees vendor, number, date and amount and types
`/approve` or `/decline <reason>`; either outcome goes back to the model as the tool result.
The checks run again right before `ledger.post`, in case the ledger changed meanwhile.

**Crash mid-post.** Each post's `reference` is `<conversation>/<tool call id>`. If the
program dies after `ledger.post` writes but before the result is saved, the call is still
unanswered on restart; we find the entry by reference and record it as posted instead of
asking again. The duplicate check would also block a second post.

## Stop

Model calls and tools run in a worker thread; the main thread just waits, so Ctrl-C lands
within ~0.1s. The abandoned call finishes in the background and is ignored. Every
unanswered tool call then gets a "stopped" result (providers reject calls without results)
and a short note is saved telling the model the clerk stopped it. `ledger.post` is the
exception: it can't be abandoned halfway, so Ctrl-C waits the ~2s for it to finish, saves
the result, then stops.

## Not handled / next

- Single process, single clerk. Two processes on one conversation could both post; the
  ledger has no unique constraint, so a real fix needs a lock or an idempotency key in the ERP.
- A crash between `ledger.post` writing and our tool result is recovered by reference; a crash
  *inside* a SQLite commit relies on SQLite's atomicity. Ctrl-C at an odd instant outside
  the worker (e.g. mid-save) is not specially handled.
- Vendor matching is an exact name match; no fuzzy matching, GSTIN or bank checks, and no
  check that line items add up to the total.
- Whole history is sent every call; long conversations would need trimming or summaries.
- The rate-limit retry is a simple backoff (4 tries); other API errors are reported and the
  clerk can retry or switch provider.
