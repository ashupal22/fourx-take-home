# Acme Foods AP agent: a small agent harness

A command-line agent for an accounts payable clerk. It reads invoices, checks vendors and
the ledger, and posts to `ledger.py` only after the clerk approves. The loop, the provider
conversion, storage, approval and stop are hand-written, with no agent framework. The brief
is in [ASSIGNMENT.md](ASSIGNMENT.md).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install google-genai groq python-dotenv pytest
printf "GEMINI_API_KEY=...\nGROQ_API_KEY=...\n" > .env
python ledger.py reset
python agent.py --conversation demo      # /model gemini|groq, /approve, /decline <reason>, /quit
SLOW_TOOLS=3 python agent.py ...         # each read takes 3s, to try Ctrl-C
pytest -q                                # 33 tests with a scripted model; no keys needed
```

Providers: **Google Gemini** through `google-genai` (`gemini-3.6-flash`) and **Groq** through
`groq` (`openai/gpt-oss-120b`). Change them with `GEMINI_MODEL` / `GROQ_MODEL`.

`agent.py` has the loop, approval, stop and CLI. `tools.py` has the tools and the posting
checks. `providers.py` has one adapter per provider. `store.py` saves conversations.

## What is saved, where, when

`conversations.db` (SQLite). There's one row per message, as JSON, committed the moment it
exists: the clerk's message before the model is called, each model reply when it arrives,
and each tool result when the tool returns. Each conversation's current provider is saved too.

Nothing else is saved. A waiting approval is a `post_invoice` call with no result after it,
so it survives a restart without extra state. Each ledger entry's `reference` is
`<conversation>/<tool call id>`, which ties the post back to the call that made it.
`.locks/` holds empty lock files (below).

## Conversation format and switching providers

History is stored in our own format, not any provider's: `user {content}`,
`assistant {content, tool_calls: [{id, name, args}]}` and `tool {tool_call_id, name, content}`.
On every call, the active adapter converts the whole history: OpenAI-style `tool_calls` and
`role: tool` messages for Groq, `function_call` and `function_response` parts for Gemini.
`/model groq` only changes which adapter runs next, so earlier tool calls and results carry
over both ways. Gemini 3+ rejects a replayed tool call without its thought signature: we keep
Gemini's own, and give calls made by Groq Google's documented placeholder.

One rule keeps the history valid for both: **every tool call gets a result before anything
else is saved**, even when a tool crashes, the clerk stops the agent, or it restarts.

## Approval

The model can only ask for `post_invoice(invoice_id)`. Our code builds what would be posted
from the invoice file and `vendors.json`, never from the model's words, and refuses, telling
the model why without asking the clerk, unless:

- the vendor is on the list and **active**;
- the ledger has no entry from this vendor with the **same invoice number**, compared
  ignoring case, spaces and punctuation (`BL-88190` = `bl 88190`);
- the lines add up to the subtotal, and the subtotal plus taxes to the total;
- the total has at most 2 decimals, the date is a real date, and the number has no line
  breaks or terminal codes, so the card shows exactly what the ledger will store.

The card shows vendor, number, date, amount and the invoice file, and warns if this vendor
already has an entry for the same amount. The clerk types `/approve` or `/decline <reason>`.
On approve, **the checks run again and the post happens under one lock**, so only exactly
what the clerk saw is posted, and no other window can post the same invoice in between.

## Stop

While the agent works, Ctrl-C only sets a flag. It never raises `KeyboardInterrupt` in the
middle of our code, say halfway through saving a message. Model calls and tools run in a
worker thread, and the main thread checks the flag every 0.1s. On stop, the worker is
abandoned (its result is dropped, and it won't retry), each open tool call gets a "stopped"
result, and a note tells the model the clerk stopped it. A post is the exception:
`ledger.post` writes the entry partway through, so we let it finish, save its result, then
stop. After 20 model calls without an answer, the agent stops the same way.

## Awkward moments

| What happens                                            | What the program does                                      |
|---------------------------------------------------------|------------------------------------------------------------|
| killed (`kill -9`) waiting for the model                | on restart, the saved message is sent to the model again   |
| killed partway through reading tools                    | finished reads are kept; the rest run again                |
| killed waiting for approval                             | the approval is shown again, after re-checking             |
| killed after `/approve`, before the ledger saves        | nothing was posted, so the approval is shown again         |
| killed after the ledger saves, before `post` returns    | the entry with this call's reference is found and recorded as posted, not posted again |
| two windows approve the same invoice at once            | the lock makes the second wait, check again and refuse     |
| the same conversation is opened in a second window      | the second window refuses to open it                       |

The locks are SQLite locks on empty files, so the OS frees them even after `kill -9`.

## Not handled / next

- **Exactly-once needs the ledger's help.** This ledger has no unique key, so a program
  other than this agent could still post between our check and our post. A real ERP needs
  an idempotency key, or a unique constraint on vendor and invoice number.
- One person approves, recorded in the conversation. A real AP team needs a second approver
  above a limit, an audit log of who approved what, and matching against purchase orders.
- Vendors are matched on exact name: no GSTIN or bank details. GST rates and quantity ×
  price on each line aren't checked.
- The whole history is sent on every call, with no trimming or summarising.
- Rate limits (429) and busy servers (5xx) are retried up to 3 times, waiting as long as the
  provider suggests. If it asks for more than 60s (Gemini's free tier allows 20 requests a
  day on `gemini-3.6-flash`), we don't wait. Gemini calls time out after 60s. Errors are
  shown, and the clerk can retry or switch providers.
- The tests use a scripted model. The 7 cases also pass on the real models, run through the
  CLI by hand. Next: run them on the real models on every change.
