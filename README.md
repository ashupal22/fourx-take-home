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
pytest -q                                # 14 tests with a scripted model; no keys needed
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

## Conversation format and switching providers

History is stored in our own format, not any provider's: `user {content}`,
`assistant {content, tool_calls: [{id, name, args}]}` and `tool {tool_call_id, name, content}`.
On every call, the active adapter converts the whole history. For Groq that means
OpenAI-style `tool_calls` and `role: tool` messages. For Gemini it means `function_call` and
`function_response` parts, with results for parallel calls grouped into one turn.
`/model groq` only changes which adapter runs next, so earlier tool calls and results carry
over both ways. Gemini 3+ rejects a replayed tool call without its thought signature. We keep
Gemini's own signatures on its calls, and give calls made by Groq Google's documented
placeholder signature.

One rule keeps the history valid for both providers: **every tool call gets a result before
anything else is saved**. That holds when a tool crashes, when the clerk stops the agent,
and after a restart.

## Approval

The model can only ask for `post_invoice(invoice_id)`. Our code builds what would be posted
from the invoice file and `vendors.json`, never from the model's words. It then checks that
the invoice exists, the vendor is on the list, the ledger has no entry with the same vendor
and invoice number, and the vendor is **active**. If any check fails, the model gets the
reason and the clerk is never asked. Otherwise the clerk sees the vendor, number, date and
amount, and types `/approve` or `/decline <reason>`. The decision goes back through the same
code, so **the checks run again right before posting**, and only exactly what the clerk saw
is posted.

## Stop

While the agent works, Ctrl-C only sets a flag. It never raises `KeyboardInterrupt` in the
middle of our code, for example halfway through saving a message. Model calls and tools run
in a worker thread, and the main thread checks the flag every 0.1s. On stop, the worker is
abandoned (its result is dropped), each open tool call gets a "stopped" result, and a note
tells the model the clerk stopped it. A post is the exception: `ledger.post` writes the entry
partway through, so we let it finish, save its result, and then stop.

## Killed at an awkward moment (`kill -9`)

| It dies…                                       | On restart                                          |
|------------------------------------------------|-----------------------------------------------------|
| waiting for the model                          | the saved message is sent to the model again        |
| partway through reading tools                  | finished reads are kept; the rest run again         |
| waiting for approval                           | the approval is shown again, after re-checking      |
| after `/approve`, before the ledger saves      | nothing was posted, so the approval is shown again  |
| after the ledger saves, before `post` returns  | the entry with this call's reference is found and recorded as posted, not posted again |

## Not handled / next

- **One process per conversation and ledger.** Two processes approving at the same moment
  could both pass the duplicate check, because the ledger has no unique constraint. A real
  ERP needs an idempotency key, or a lock around check-and-post.
- Vendors are matched on exact name only. There's no GSTIN, bank or PO matching, and no check
  that lines and taxes add up to the total.
- The whole history is sent on every call, with no trimming or summarising.
- Rate limits (429) and busy servers (5xx) are retried up to 3 times, waiting as long as the provider suggests (at
  most 60s each). Other API errors are shown, and the clerk can retry or switch providers.
- The tests use a scripted model. How well a real model words its answers is up to the model.
