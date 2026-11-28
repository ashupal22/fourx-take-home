"""Accounts payable agent for Acme Foods: a small, hand-written agent harness.

    python agent.py --conversation demo [--model gemini|groq]
"""

from __future__ import annotations

import argparse
import re
import signal
import threading

from dotenv import load_dotenv

import tools
from providers import PROVIDERS
from store import Conversation, InUse

MAX_STEPS = 20  # model calls per request, so a confused model can't loop forever

HELP = (
    "Commands: /model gemini|groq, /approve, /decline <reason>, /quit.\n"
    "Press Ctrl-C while the agent is working to stop it."
)

STOP_NOTE = "[The clerk pressed stop. Don't carry on with that task unless asked.]"
LIMIT_NOTE = "[Stopped after too many steps without an answer. Don't carry on with that task unless asked.]"


class Stopped(Exception):
    """The clerk pressed Ctrl-C while the agent was working."""


def tool_result(call: dict, content: dict) -> dict:
    return {"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": content}


def clean(text: str) -> str:
    """Drop terminal control codes (from the model, or a vendor's text) before printing,
    so nothing printed can redraw or hide the approval card."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def say(text: str) -> None:
    print("agent> " + clean(text).strip().replace("\n", "\n       "))


class Agent:
    def __init__(self, conv: Conversation, provider_name: str):
        self.conv = conv
        self.provider = None
        self.stop = threading.Event()  # set by Ctrl-C while we're working
        self.waiting: tuple[dict, dict] | None = None  # (post call, details shown to the clerk)
        self.decision: dict | None = None  # the clerk's answer to `waiting`
        self.switch(provider_name)

    def switch(self, name: str) -> None:
        if name not in PROVIDERS:
            raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(PROVIDERS)}")
        self.provider = PROVIDERS[name]()
        self.conv.set_provider(name)

    # What the clerk can do --------------------------------------------------------------

    def send(self, text: str) -> None:
        self.run({"role": "user", "content": text})

    def approve(self) -> None:
        self.decision = {"approve": True}
        self.run()

    def decline(self, reason: str) -> None:
        self.decision = {"approve": False, "reason": reason or "no reason given"}
        self.run()

    def unfinished(self) -> bool:
        """True if we quit or died mid-turn: open tool calls, or a message with no reply yet."""
        last = self.conv.messages[-1] if self.conv.messages else {}
        return bool(self.conv.unanswered_tool_calls()) or (
            last.get("role") in ("user", "tool") and last.get("content") not in (STOP_NOTE, LIMIT_NOTE)
        )

    # The loop -------------------------------------------------------------------------

    def run(self, message: dict | None = None) -> None:
        """Save the clerk's message, if any, then run tools and model calls until the model
        answers or a post needs the clerk.

        While this runs, Ctrl-C only sets self.stop. It never raises in the middle of our
        code (say, halfway through saving a message); the loop checks it at safe points.
        """
        self.stop = threading.Event()  # a new one: a worker abandoned by an earlier stop keeps its own
        previous = signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        try:
            if message:
                # Normally a no-op: every provider needs a call's result right after the call.
                self._close_open_calls("Not run: the conversation moved on.")
                self.conv.append(message)
            self._loop()
        except Stopped:
            self._close_open_calls("Stopped by the clerk before this ran. Nothing was posted.")
            self.conv.append({"role": "user", "content": STOP_NOTE})
            print("  Stopped.")
        except Exception as e:  # a provider error: everything so far is saved, so carry on
            # The SDKs' errors have a short .message; str(e) can be the whole response.
            print(f"  Error from {self.conv.provider}: {getattr(e, 'message', None) or e}")
            print("  Your conversation is saved. Send another message, or switch with /model.")
        finally:
            signal.signal(signal.SIGINT, previous)

    def _loop(self) -> None:
        for step in range(MAX_STEPS + 1):
            for call in self.conv.unanswered_tool_calls():
                self._check_stop()
                try:
                    result = self._run_tool(call)
                except Stopped:
                    raise
                except Exception as e:  # a bug or I/O error in a tool: tell the model, carry on
                    result = {"error": f"{type(e).__name__}: {e}"}
                if result is None:
                    return  # a post is waiting for /approve or /decline
                self.conv.append(tool_result(call, result))

            if self.conv.messages[-1]["role"] == "assistant":
                return  # the model answered without calling tools: done
            if step == MAX_STEPS:
                # Like a stop: every call has its result, and the note keeps a restart from carrying on.
                self.conv.append({"role": "user", "content": LIMIT_NOTE})
                print(f"  Stopped after {MAX_STEPS} steps without an answer.")
                return

            self._check_stop()
            stop = self.stop
            reply = self._wait(lambda: self.provider.complete(self.conv.messages, tools.SCHEMAS, stop))
            self.conv.append(reply)
            if reply["content"]:
                say(reply["content"])
            elif not reply["tool_calls"]:
                say("(no reply)")

    def _check_stop(self) -> None:
        if self.stop.is_set():
            raise Stopped

    def _wait(self, fn, stoppable: bool = True):
        """Run fn in a worker thread and wait for it, checking for Ctrl-C every 0.1s.

        If stopped, we stop waiting: the worker (a model call or a read-only tool) finishes
        in the background and its result is dropped. A post is not stoppable: ledger.post
        saves the entry partway through, so we always wait for it to say what happened.
        """
        box, done = {}, threading.Event()

        def work():
            try:
                box["value"] = fn()
            except Exception as e:
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=work, daemon=True).start()
        told = False
        while not done.wait(0.1):
            if self.stop.is_set():
                if stoppable:
                    raise Stopped
                if not told:
                    print("  (finishing the post first: it can't be stopped halfway)")
                    told = True
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _run_tool(self, call: dict) -> dict | None:
        if call["name"] == tools.POST_TOOL:
            return self._post(call)
        print(clean(f"  · {call['name']}({', '.join(f'{k}={v}' for k, v in call['args'].items())})"))
        return self._wait(lambda: tools.run_read_tool(call["name"], call["args"]))

    def _close_open_calls(self, reason: str) -> None:
        """Give every unanswered tool call a result, so the history stays valid for any provider."""
        for call in self.conv.unanswered_tool_calls():
            self.conv.append(tool_result(call, {"error": reason}))
        self.waiting = self.decision = None

    # Approval ---------------------------------------------------------------------------

    def _post(self, call: dict) -> dict | None:
        """Handle a post the model asked for. Returns its result, or None while it waits
        for the clerk. Runs once when asked, and again once the clerk decides, so the
        checks are repeated right before posting.
        """
        shown, decision = self.waiting, self.decision
        self.waiting = self.decision = None  # cleared first, so an error below can't leave them stale
        invoice_id = call["args"].get("invoice_id", "")
        reference = f"{self.conv.name}/{call['id']}"
        decided = bool(decision and shown and shown[0]["id"] == call["id"])
        try:
            if decided and not decision["approve"]:
                print("  Declined: not posted.")
                return {"posted": False, "declined_by_clerk": True, "reason": decision["reason"]}
            if decided:
                # Checked again and posted under one lock: only exactly what the clerk saw.
                entry_id = self._wait(
                    lambda: tools.post_if_unchanged(invoice_id, shown[1], reference), stoppable=False
                )
                print(f"  Posted as {entry_id}.")
                return {"posted": True, "entry_id": entry_id, "approved_by_clerk": True}
            details = tools.check_post(invoice_id)
        except tools.Changed as e:
            print("  The invoice changed since you saw it. Check it again:")
            details = e.details
        except tools.AlreadyPosted as e:
            mine = [entry for entry in e.entries if entry["reference"] == reference]
            if mine:  # we posted it, then died before saving this
                print(f"  Already posted as {mine[0]['entry_id']} before the program stopped.")
                return {"posted": True, "entry_id": mine[0]["entry_id"]}
            print(f"  {clean(str(e))}")
            return {"posted": False, "error": str(e)}
        except tools.ToolError as e:
            print(f"  {clean(str(e))}")
            return {"posted": False, "error": str(e)}
        self.waiting = (call, details)
        self.show_waiting()
        return None

    def show_waiting(self) -> None:
        _, d = self.waiting
        print(
            "\n  Approval needed: post to the ledger\n"
            f"    vendor    {d['vendor_id']}  {d['vendor_name']}\n"
            f"    invoice   {d['invoice_number']}  dated {d['invoice_date']}  ({d['invoice_id']})\n"
            f"    amount    {d['currency']} {d['amount']}\n"
            "    checked   vendor active, not posted before, lines and taxes add up to the total\n"
            + "".join(f"    WARNING   {w}\n" for w in d["warnings"])
            + "  Type /approve or /decline <reason>\n"
        )


def handle(agent: Agent, line: str) -> bool:
    """Act on one line from the clerk. Returns False to quit."""
    command, _, rest = line.partition(" ")
    if not line:
        pass
    elif command == "/quit":
        return False
    elif command == "/help":
        print(HELP)
    elif command == "/model":
        try:
            agent.switch(rest.strip())
            print(f"  Switched to {agent.conv.provider} ({agent.provider.model}).")
        except Exception as e:
            print(f"  {e}")
    elif command in ("/approve", "/decline"):
        if not agent.waiting:
            print("  Nothing is waiting for approval.")
        elif command == "/approve":
            agent.approve()
        else:
            agent.decline(rest.strip())
    elif line.startswith("/"):
        print(f"  Unknown command. {HELP}")
    elif agent.waiting:
        print("  A post is waiting for you first:")
        agent.show_waiting()
    else:
        agent.send(line)
    return True


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversation", default="default")
    parser.add_argument("--model", choices=list(PROVIDERS), help="provider to use (default: the conversation's last, or gemini)")
    args = parser.parse_args()

    try:
        conv = Conversation(args.conversation)
    except InUse as e:
        raise SystemExit(str(e))
    try:
        agent = Agent(conv, args.model or conv.provider or "gemini")
    except Exception as e:  # usually a missing API key
        raise SystemExit(f"Can't start the model: {e}")
    state = "new" if conv.is_new else f"resumed, {len(conv.messages)} messages"
    print(f'Conversation "{conv.name}" ({state}). Model: {conv.provider} ({agent.provider.model}).\n{HELP}\n')

    if agent.unfinished():
        print("  Picking up where we left off.")
        agent.run()

    while True:
        try:
            if not handle(agent, input("you> ").strip()):
                break
        except EOFError:
            break
        except KeyboardInterrupt:  # at the prompt, or between commands: nothing to stop
            print("\n  (nothing is running; /quit to leave)")


if __name__ == "__main__":
    main()
