# Acme Foods AP agent

A command-line agent for an accounts payable clerk, with a hand-written loop and no agent
framework. It reads invoices, checks vendors and the ledger, and posts to `ledger.py` only
after the clerk approves. The brief is in [ASSIGNMENT.md](ASSIGNMENT.md).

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

Providers: **Gemini** through `google-genai` (`gemini-3.6-flash`) and **Groq** through `groq`
(`openai/gpt-oss-120b`). Change the models with `GEMINI_MODEL` / `GROQ_MODEL`.

## What is saved, where, when

`conversations.db` (SQLite): one row per message, as JSON, committed the moment it exists (the
clerk's message before the model is called, each reply when it arrives, each tool result when
the tool returns), and each conversation's provider. There's no other state: a waiting approval
is a `post_invoice` call with no result yet, so a restart after a quit or `kill -9` picks up
where it stopped (it calls the model again, re-runs unfinished reads, or shows the approval
again). Each ledger entry's `reference` is `<conversation>/<tool call id>`: if killed after the
ledger saved but before `post` returned, the restart finds that entry instead of posting again.
`.locks/` holds empty lock files: one window per conversation, and one post at a time.

## Conversation format and switching providers

History is stored in our own format: `user {content}`, `assistant {content, tool_calls}` (each
call `{id, name, args}`) and `tool {tool_call_id, name, content}`. On every call the active
adapter converts all of it (`tool_calls` and `role: tool` for Groq, `function_call` and
`function_response` for Gemini), so `/model` only changes which adapter runs next, and earlier
tool calls and results carry over both ways. Gemini 3+ rejects a replayed tool call without its
thought signature: we keep Gemini's own, and give Groq's calls Google's documented placeholder.
One rule keeps it valid: **every tool call gets a result before anything else is saved**.

## Approval and stop

The model can only ask for `post_invoice(invoice_id)`. Our code builds the entry from the
invoice file and `vendors.json`, never from the model's words, and refuses without asking the
clerk (telling the model why) unless the vendor is listed and **active**, it has no entry with
the **same invoice number** (ignoring case, spaces and punctuation), the lines and taxes add up
to the total, and the total, date and number can be shown exactly as the ledger stores them.
The card shows vendor, number, date, amount and file, and warns if this vendor has an entry for
the same amount. On `/approve`, **the checks run again and the post happens under the lock**,
so only what the clerk saw is posted, and no other window can post it in between.

Ctrl-C only sets a flag; it never raises in the middle of our code. Model calls and tools run
in a worker thread, and the main thread checks the flag every 0.1s. On stop, the worker is
abandoned (it won't retry), each open tool call gets a "stopped" result, and a note tells the
model. A post can't be stopped: `ledger.post` saves partway, so we let it finish, save its
result, then stop. After 20 model calls without an answer, the agent stops the same way.

## Not handled / next

- **Exactly-once needs the ledger's help:** it has no unique key, so another program could post
  between our check and our post. A real ERP needs an idempotency key or a unique constraint.
- One approver, no audit log, no purchase-order matching. Vendors match on exact name (no GSTIN
  or bank checks); GST rates and quantity times price on each line aren't checked.
- The whole history is sent on every call. 429s and 5xx are retried up to 3 times, waiting as
  long as the provider suggests, but not if it asks for over 60s (Gemini's free tier allows 20
  requests a day on `gemini-3.6-flash`). Gemini calls time out after 60s. Errors are shown.
- The tests use a scripted model. The 7 cases also pass on the real models, typed into the CLI
  by a script. Next: run that on every change.
