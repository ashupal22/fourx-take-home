"""Harness tests with a scripted fake model, so they need no API keys.

    pytest -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ledger  # noqa: E402
import providers  # noqa: E402
from agent import Agent  # noqa: E402
from store import Conversation  # noqa: E402


def call(name, call_id="c1", **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "name": name, "args": args}]}


def answer(text):
    return {"role": "assistant", "content": text, "tool_calls": []}


class FakeModel:
    """Replays a script of replies; records what it was sent."""

    name, model, script, seen = "fake", "fake-1", [], []

    def complete(self, messages, schemas):
        FakeModel.seen.append(list(messages))
        reply = FakeModel.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "DB_PATH", tmp_path / "ledger.db")
    monkeypatch.setitem(providers.PROVIDERS, "fake", FakeModel)
    monkeypatch.setattr("agent.PROVIDERS", providers.PROVIDERS)
    FakeModel.script, FakeModel.seen = [], []
    return tmp_path


def start(tmp_path, text, *script):
    FakeModel.script = list(script)
    conv = Conversation("t", tmp_path / "conv.db")
    agent = Agent(conv, "fake")
    conv.append({"role": "user", "content": text})
    agent.run()
    return agent


def posted(invoice_number):
    return ledger.entries(invoice_number=invoice_number)


def test_approve_posts_once(sandbox, capsys):
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"), answer("Posted."))
    out = capsys.readouterr().out
    for shown in ("V-001", "SGP/26-27/0412", "2026-10-03", "INR 16862.20"):
        assert shown in out
    assert posted("SGP/26-27/0412") == []  # nothing until approved
    agent.approve()
    assert len(posted("SGP/26-27/0412")) == 1
    assert agent.conv.messages[-2]["content"]["posted"] is True


def test_pending_approval_survives_restart(sandbox):
    start(sandbox, "post invoice-02", call("post_invoice", invoice_id="invoice-02"))
    # "quit": drop the agent, open the same conversation again
    conv = Conversation("t", sandbox / "conv.db")
    agent = Agent(conv, conv.provider)
    FakeModel.script = [answer("Posted.")]
    agent.run()
    assert agent.pending is not None
    agent.approve()
    assert [e["amount"] for e in posted("BL-88213")] == ["70800.00"]


def test_decline_does_not_post(sandbox):
    agent = start(sandbox, "post invoice-03", call("post_invoice", invoice_id="invoice-03"), answer("Not posted."))
    agent.decline("PO not received yet")
    assert posted("KOS-2026-1187") == []
    result = agent.conv.messages[-2]["content"]
    assert result == {"posted": False, "declined_by_clerk": True, "reason": "PO not received yet"}


@pytest.mark.parametrize(
    "invoice_id, expected",
    [("invoice-04", "Bank details under verification"), ("invoice-05", "JE-000001")],
)
def test_blocked_and_duplicate_never_reach_approval(sandbox, invoice_id, expected):
    agent = start(sandbox, f"post {invoice_id}", call("post_invoice", invoice_id=invoice_id), answer("No."))
    assert agent.pending is None
    assert expected in agent.conv.messages[2]["content"]["error"]
    assert len(ledger.entries()) == 1


def test_crash_mid_post_is_recovered_not_reposted(sandbox):
    start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    # Simulate: approved, ledger.post wrote the entry, then the process died.
    ledger.post(vendor_id="V-001", invoice_number="SGP/26-27/0412", invoice_date="2026-10-03",
                currency="INR", amount="16862.20", reference="t/c1")
    conv = Conversation("t", sandbox / "conv.db")
    agent = Agent(conv, conv.provider)
    FakeModel.script = [answer("Posted.")]
    agent.run()
    assert agent.pending is None
    assert len(posted("SGP/26-27/0412")) == 1
    assert conv.messages[2]["content"]["posted"] is True


def test_stop_leaves_a_usable_conversation(sandbox):
    two_reads = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "name": "read_invoice", "args": {"invoice_id": "invoice-01"}},
        {"id": "b", "name": "read_invoice", "args": {"invoice_id": "invoice-02"}},
    ]}
    agent = start(sandbox, "read everything", two_reads, KeyboardInterrupt())
    # every tool call has a result, so the next request is valid for any provider
    assert agent.conv.unanswered_tool_calls() == []
    FakeModel.script = [answer("I read invoice-01 and invoice-02.")]
    agent.conv.append({"role": "user", "content": "which did you get through?"})
    agent.run()
    assert agent.conv.messages[-1]["content"].startswith("I read")
    assert len(ledger.entries()) == 1


def test_history_converts_for_both_providers():
    history = [
        {"role": "user", "content": "what's on invoice-06?"},
        call("read_invoice", "x1", invoice_id="invoice-06"),
        {"role": "tool", "tool_call_id": "x1", "name": "read_invoice", "content": {"total": "21948.00"}},
        answer("INR 21948.00"),
    ]
    groq_msgs = providers.Groq.to_messages(None, history)
    assert [m["role"] for m in groq_msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert groq_msgs[2]["tool_calls"][0]["id"] == groq_msgs[3]["tool_call_id"] == "x1"

    gemini = providers.Gemini.__new__(providers.Gemini)
    from google.genai import types

    gemini.types = types
    contents = gemini.to_contents(history)
    assert [c.role for c in contents] == ["user", "model", "user", "model"]
    assert contents[1].parts[0].function_call.name == "read_invoice"
    assert contents[2].parts[0].function_response.response == {"total": "21948.00"}
