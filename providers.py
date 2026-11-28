"""One adapter per model provider, each on its own official SDK.

An adapter does three things: convert our neutral history (see store.py) and tool
schemas into the provider's format, make one call, and convert the reply back into a
neutral assistant message. Nothing provider-specific is stored except what a provider
needs to replay its own turns (Gemini's thought signatures).
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import uuid

SYSTEM_PROMPT = """You are an accounts payable assistant for the clerk at Acme Foods.
Invoices are in the inbox with ids like invoice-01. Use the tools to answer: don't guess
amounts, vendors or ledger status. Money is in the currency on the invoice; quote it exactly.
To post an invoice, call post_invoice: the program checks the vendor and the ledger and asks
the clerk to approve. Only say something was posted if the tool result has an entry_id. If a
post is declined or refused, say so plainly with the reason, and don't retry it unless asked.
Keep answers short."""

# Gemini 3 and later reject a replayed function call without its thought signature. Calls
# made by another provider have none; this is Google's documented placeholder for them.
GEMINI_PLACEHOLDER_SIGNATURE = b"skip_thought_signature_validator"


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def with_retry(call, retry_after, stop: threading.Event | None = None, attempts: int = 4):
    """Make the call; on a rate limit (HTTP 429) or a busy server (5xx) wait and try again.

    `retry_after(error)` returns None if the error isn't worth retrying, otherwise the
    provider's suggested wait in seconds (0 if it gave none). If that's over a minute (a
    daily quota, say), we don't wait: the error is shown and the clerk can switch providers.
    `stop` is set when the clerk presses Ctrl-C: nobody is waiting for the answer any more,
    so don't try again.
    """
    stop = stop or threading.Event()
    for attempt in range(attempts):
        try:
            return call()
        except Exception as e:
            wait = retry_after(e)
            if wait is None or wait > 60 or attempt == attempts - 1 or stop.is_set():
                raise
            wait = max(wait, 2 ** (attempt + 1))
            print(f"  (provider busy or rate limited: retrying in {wait:.0f}s, Ctrl-C to stop)")
            if stop.wait(wait):
                raise


class Gemini:
    name = "gemini"

    def __init__(self):
        from google import genai
        from google.genai import errors, types

        self.types, self.errors = types, errors
        # The SDK waits forever by default; a busy server can hold a request open for minutes.
        self.client = genai.Client(
            api_key=os.environ.get("GEMINI_API_KEY"), http_options=types.HttpOptions(timeout=60_000)
        )
        self.model = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

    def to_contents(self, messages: list[dict]) -> list:
        t = self.types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(t.Content(role="user", parts=[t.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                parts = [t.Part(text=m["content"])] if m.get("content") else []
                for i, call in enumerate(m.get("tool_calls", [])):
                    sig = call.get("gemini_signature")
                    # Gemini signs only the first call of a step; parallel calls after it have none.
                    if sig:
                        sig = base64.b64decode(sig)
                    elif i == 0:
                        sig = GEMINI_PLACEHOLDER_SIGNATURE
                    parts.append(
                        t.Part(
                            function_call=t.FunctionCall(id=call["id"], name=call["name"], args=call["args"]),
                            thought_signature=sig,
                        )
                    )
                if parts:  # an empty reply can't be sent back as a turn with no parts
                    contents.append(t.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = t.Part(
                    function_response=t.FunctionResponse(id=m["tool_call_id"], name=m["name"], response=m["content"])
                )
                # Results for parallel calls go back together, in one turn, after all the calls.
                prev = contents[-1] if contents else None
                if prev is not None and prev.role == "user" and prev.parts[0].function_response:
                    prev.parts.append(part)
                else:
                    contents.append(t.Content(role="user", parts=[part]))
        return contents

    def _retry_after(self, e: Exception) -> float | None:
        if not (isinstance(e, self.errors.APIError) and (e.code == 429 or e.code >= 500)):
            return None
        match = re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", str(e.details))
        return float(match.group(1)) if match else 0

    def complete(self, messages: list[dict], schemas: list[dict], stop: threading.Event | None = None) -> dict:
        t = self.types
        config = t.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[
                t.Tool(
                    function_declarations=[
                        t.FunctionDeclaration(
                            name=s["name"],
                            description=s["description"],
                            parameters_json_schema=s["parameters"] if s["parameters"]["properties"] else None,
                        )
                        for s in schemas
                    ]
                )
            ],
        )
        response = with_retry(
            lambda: self.client.models.generate_content(
                model=self.model, contents=self.to_contents(messages), config=config
            ),
            self._retry_after,
            stop,
        )
        candidate = response.candidates[0] if response.candidates else None
        parts = candidate.content.parts if candidate and candidate.content and candidate.content.parts else []
        text, calls = [], []
        for part in parts:
            if part.function_call:
                fc = part.function_call
                call = {"id": fc.id or new_call_id(), "name": fc.name, "args": dict(fc.args or {})}
                if part.thought_signature:
                    call["gemini_signature"] = base64.b64encode(part.thought_signature).decode()
                calls.append(call)
            elif part.text and not part.thought:
                text.append(part.text)
        return {"role": "assistant", "content": "".join(text), "tool_calls": calls, "provider": self.name}


class Groq:
    name = "groq"

    def __init__(self):
        import groq

        self.groq = groq
        # max_retries=0: the SDK would retry twice on its own; with_retry is our one policy.
        self.client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"), max_retries=0)
        self.model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

    def to_messages(self, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                out.append({
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                        for c in m["tool_calls"]
                    ],
                })
            elif m["role"] == "assistant" and m.get("content"):
                out.append({"role": "assistant", "content": m["content"]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": json.dumps(m["content"])})
        return out

    def _retry_after(self, e: Exception) -> float | None:
        if not isinstance(e, (self.groq.RateLimitError, self.groq.InternalServerError)):
            return None
        try:
            return float(e.response.headers.get("retry-after", 0))
        except ValueError:
            return 0

    def complete(self, messages: list[dict], schemas: list[dict], stop: threading.Event | None = None) -> dict:
        response = with_retry(
            lambda: self.client.chat.completions.create(
                model=self.model,
                messages=self.to_messages(messages),
                tools=[{"type": "function", "function": s} for s in schemas],
            ),
            self._retry_after,
            stop,
        )
        msg = response.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            # Bad JSON becomes no arguments; the tool then tells the model what's missing.
            calls.append({"id": tc.id or new_call_id(), "name": tc.function.name, "args": args if isinstance(args, dict) else {}})
        return {"role": "assistant", "content": msg.content or "", "tool_calls": calls, "provider": self.name}


PROVIDERS = {"gemini": Gemini, "groq": Groq}
