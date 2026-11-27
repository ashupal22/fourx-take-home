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
import time
import uuid

SYSTEM_PROMPT = """You are an accounts payable assistant for the clerk at Acme Foods.
Invoices are in the inbox with ids like invoice-01. Use the tools to answer: don't guess
amounts, vendors or ledger status. Money is in the currency on the invoice; quote it exactly.
To post an invoice, call post_invoice: the program checks the vendor and the ledger and asks
the clerk to approve. Only say something was posted if the tool result has an entry_id. If a
post is declined or refused, say so plainly with the reason, and don't retry it unless asked.
Keep answers short."""

# Gemini 3 wants a thought signature on replayed function calls. Calls made by another
# provider have none; this is Google's documented placeholder for that case.
GEMINI_PLACEHOLDER_SIGNATURE = b"skip_thought_signature_validator"


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def with_retry(call, is_rate_limit, attempts: int = 4):
    """Retry on HTTP 429 with a short, growing wait (free tiers rate-limit often)."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as e:
            if not is_rate_limit(e) or attempt == attempts - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  (rate limited, retrying in {wait}s)")
            time.sleep(wait)


class Gemini:
    name = "gemini"

    def __init__(self):
        from google import genai
        from google.genai import errors, types

        self.types, self.errors = types, errors
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def to_contents(self, messages: list[dict]) -> list:
        t = self.types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(t.Content(role="user", parts=[t.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                parts = [t.Part(text=m["content"])] if m.get("content") else []
                for call in m.get("tool_calls", []):
                    sig = call.get("gemini_signature")
                    parts.append(
                        t.Part(
                            function_call=t.FunctionCall(id=call["id"], name=call["name"], args=call["args"]),
                            thought_signature=base64.b64decode(sig) if sig else GEMINI_PLACEHOLDER_SIGNATURE,
                        )
                    )
                contents.append(t.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = t.Part(
                    function_response=t.FunctionResponse(id=m["tool_call_id"], name=m["name"], response=m["content"])
                )
                # Results for parallel calls go back together in one turn.
                prev = contents[-1] if contents else None
                if prev is not None and prev.role == "user" and prev.parts[0].function_response:
                    prev.parts.append(part)
                else:
                    contents.append(t.Content(role="user", parts=[part]))
        return contents

    def complete(self, messages: list[dict], schemas: list[dict]) -> dict:
        t = self.types
        config = t.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[
                t.Tool(
                    function_declarations=[
                        t.FunctionDeclaration(
                            name=s["name"], description=s["description"], parameters_json_schema=s["parameters"]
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
            lambda e: isinstance(e, self.errors.APIError) and e.code == 429,
        )
        parts = (response.candidates[0].content.parts or []) if response.candidates and response.candidates[0].content else []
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
        self.client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"))
        self.model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

    def to_messages(self, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                        for c in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": json.dumps(m["content"])})
        return out

    def complete(self, messages: list[dict], schemas: list[dict]) -> dict:
        response = with_retry(
            lambda: self.client.chat.completions.create(
                model=self.model,
                messages=self.to_messages(messages),
                tools=[{"type": "function", "function": s} for s in schemas],
            ),
            lambda e: isinstance(e, self.groq.RateLimitError),
        )
        msg = response.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}  # the tool will report the missing arguments back to the model
            calls.append({"id": tc.id or new_call_id(), "name": tc.function.name, "args": args})
        return {"role": "assistant", "content": msg.content or "", "tool_calls": calls, "provider": self.name}


PROVIDERS = {"gemini": Gemini, "groq": Groq}
