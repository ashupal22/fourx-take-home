"""Accounts payable agent for Acme Foods: a small, hand-written agent harness.

    python agent.py --conversation demo [--model gemini|groq]
"""

from __future__ import annotations

import argparse
import threading

from dotenv import load_dotenv

import tools
from providers import PROVIDERS
from store import Conversation

MAX_STEPS = 20  # model calls per user message, so a confused model can't loop forever

HELP = (
    "Commands: /model gemini|groq, /approve, /decline <reason>, /quit.\n"
    "Press Ctrl-C while the agent is working to stop it."
)


def run_stoppable(fn):
    """Run fn in a worker thread so Ctrl-C can stop us waiting on it.

    The main thread only waits, so KeyboardInterrupt lands here within 0.1s and is
    passed up. The abandoned worker (a model call or a read-only tool) finishes in the
    background and its result is thrown away.
    """
    box, done = {}, threading.Event()

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=target, daemon=True).start()
    while not done.wait(0.1):
        pass
    if "error" in box:
        raise box["error"]
    return box["value"]


def run_unstoppable(fn):
    """Run fn to completion even if Ctrl-C is pressed. Returns (value, was_interrupted).

    Used for ledger.post: it writes the entry partway through, so abandoning it would
    leave us not knowing whether it posted.
    """
    box, done, interrupted = {}, threading.Event(), False

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=target).start()
    while True:
        try:
            if done.wait(0.1):
                break
        except KeyboardInterrupt:
            interrupted = True
            print("  (a post can't be stopped halfway; finishing it, then stopping)")
    if "error" in box:
        raise box["error"]
    return box["value"], interrupted


def tool_result(call: dict, content: dict) -> dict:
    return {"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": content}


def say(text: str) -> None:
    print("agent> " + text.strip().replace("\n", "\n       "))


class Agent:
    def __init__(self, conv: Conversation, provider_name: str):
        self.conv = conv
        self.provider = None
        self.pending: tuple[dict, dict] | None = None  # (tool call, what would be posted)
        self.switch(provider_name)

    def switch(self, name: str) -> None:
        if name not in PROVIDERS:
            raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(PROVIDERS)}")
        self.provider = PROVIDERS[name]()
        self.conv.set_provider(name)

    # The loop -------------------------------------------------------------------------

    def run(self) -> None:
        """Run tools and model calls until the model answers or a post needs approval."""
        try:
            self._loop()
        except KeyboardInterrupt:
            self._stop()
        except Exception as e:  # a provider error: keep the conversation, report, carry on
            print(f"  Error from {self.conv.provider}: {e}")
            print("  Your conversation is saved. Try again, or switch with /model.")

    def _loop(self) -> None:
        for _ in range(MAX_STEPS):
            for call in self.conv.unanswered_tool_calls():
                if call["name"] == tools.POST_TOOL:
                    if not self._offer_post(call):
                        return  # waiting for /approve or /decline
                else:
                    print(f"  · {call['name']}({', '.join(f'{k}={v}' for k, v in call['args'].items())})")
                    result = run_stoppable(lambda: tools.run_read_tool(call["name"], call["args"]))
                    self.conv.append(tool_result(call, result))

            last = self.conv.messages[-1]
            if last["role"] == "assistant" and not last.get("tool_calls"):
                return  # the model has answered

            reply = run_stoppable(lambda: self.provider.complete(self.conv.messages, tools.SCHEMAS))
            self.conv.append(reply)
            if reply["content"]:
                say(reply["content"])
            elif not reply["tool_calls"]:
                say("(no reply)")
        print(f"  Stopped after {MAX_STEPS} steps without an answer.")

    def _stop(self) -> None:
        """Ctrl-C: close every open tool call so the history stays valid for any provider."""
        for call in self.conv.unanswered_tool_calls():
            self.conv.append(tool_result(call, {"error": "Stopped by the clerk before this ran. Nothing was posted."}))
        self.pending = None
        self.conv.append({"role": "user", "content": "[The clerk pressed stop. Don't continue that task unless asked.]"})
        print("  Stopped.")

    # Approval ---------------------------------------------------------------------------

    def _reference(self, call: dict) -> str:
        return f"{self.conv.name}/{call['id']}"

    def _offer_post(self, call: dict) -> bool:
        """Check a requested post. Returns False if it's now waiting for the clerk."""
        entry_id = tools.find_post_by_reference(self._reference(call))
        if entry_id:  # approved and posted, but we died before saving the result
            print(f"  Found this post already in the ledger as {entry_id} (recovered after a restart).")
            self.conv.append(tool_result(call, {"posted": True, "entry_id": entry_id}))
            return True
        try:
            details = tools.prepare_post(str(call["args"].get("invoice_id", "")))
        except tools.ToolError as e:
            print(f"  {e}")
            self.conv.append(tool_result(call, {"posted": False, "error": str(e)}))
            return True
        self.pending = (call, details)
        self.show_pending()
        return False

    def show_pending(self) -> None:
        _, d = self.pending
        print(
            "\n  Approval needed: post to the ledger\n"
            f"    vendor    {d['vendor_id']}  {d['vendor_name']}\n"
            f"    invoice   {d['invoice_number']}  dated {d['invoice_date']}\n"
            f"    amount    {d['currency']} {d['amount']}\n"
            "  Type /approve or /decline <reason>\n"
        )

    def approve(self) -> None:
        call, details = self.pending
        self.pending = None
        try:
            entry_id, interrupted = run_unstoppable(lambda: tools.post(details, self._reference(call)))
            result = {"posted": True, "entry_id": entry_id, "approved_by": "clerk"}
            print(f"  Posted as {entry_id}.")
        except (tools.ToolError, ValueError) as e:
            interrupted = False
            result = {"posted": False, "error": str(e)}
            print(f"  {e}")
        self.conv.append(tool_result(call, result))
        if interrupted:
            self._stop()
        else:
            self.run()

    def decline(self, reason: str) -> None:
        call, _ = self.pending
        self.pending = None
        self.conv.append(
            tool_result(call, {"posted": False, "declined_by_clerk": True, "reason": reason or "no reason given"})
        )
        self.run()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversation", default="default")
    parser.add_argument("--model", choices=list(PROVIDERS), help="provider for a new conversation")
    args = parser.parse_args()

    conv = Conversation(args.conversation)
    try:
        agent = Agent(conv, conv.provider or args.model or "gemini")
    except Exception as e:  # usually a missing API key
        raise SystemExit(f"Can't start the model: {e}")
    state = "new" if conv.is_new else f"resumed, {len(conv.messages)} messages"
    print(f'Conversation "{conv.name}" ({state}). Model: {conv.provider} ({agent.provider.model}).\n{HELP}\n')

    if conv.unanswered_tool_calls():  # we quit or died mid-turn: pick it up
        agent.run()

    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print("\n  (nothing is running; /quit to leave)")
            continue
        if not line:
            continue
        command, _, rest = line.partition(" ")
        if command == "/quit":
            break
        elif command == "/help":
            print(HELP)
        elif command == "/model":
            try:
                agent.switch(rest.strip())
                print(f"  Switched to {conv.provider} ({agent.provider.model}).")
            except Exception as e:
                print(f"  {e}")
        elif command in ("/approve", "/decline"):
            if not agent.pending:
                print("  Nothing is waiting for approval.")
            elif command == "/approve":
                agent.approve()
            else:
                agent.decline(rest.strip())
        elif line.startswith("/"):
            print(f"  Unknown command. {HELP}")
        elif agent.pending:
            print("  A post is waiting for you first:")
            agent.show_pending()
        else:
            conv.append({"role": "user", "content": line})
            agent.run()


if __name__ == "__main__":
    main()
