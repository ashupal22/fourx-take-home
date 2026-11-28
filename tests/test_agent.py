"""Harness tests with a scripted fake model, so they need no API keys. Stop is tested by
sending the process a real SIGINT, the same signal Ctrl-C sends.

    pytest -q
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent as harness  # noqa: E402
import ledger  # noqa: E402
import providers  # noqa: E402
import tools  # noqa: E402
from agent import STOP_NOTE, Agent  # noqa: E402
from store import Conversation, InUse  # noqa: E402


def call(name, call_id="c1", **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "name": name, "args": args}]}


def answer(text):
    return {"role": "assistant", "content": text, "tool_calls": []}


def ctrl_c():
    os.kill(os.getpid(), signal.SIGINT)


class FakeModel:
    """Replays a script of replies. A callable in the script is called instead."""

    name, model, script, calls = "fake", "fake-1", [], 0

    def complete(self, messages, schemas, stop=None):
        FakeModel.calls += 1
        reply = FakeModel.script.pop(0)
        return reply() if callable(reply) else reply


OPEN = []  # conversations this test has open, like windows of the program


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "DB_PATH", tmp_path / "ledger.db")
    monkeypatch.setitem(providers.PROVIDERS, "fake", FakeModel)
    FakeModel.script, FakeModel.calls = [], 0
    yield tmp_path
    while OPEN:
        OPEN.pop().close()


def open_agent(tmp_path, *script):
    """Start the program on conversation "t", as if any earlier run of it had ended."""
    while OPEN:
        OPEN.pop().close()
    FakeModel.script = list(script)
    conv = Conversation("t", tmp_path / "conv.db")
    OPEN.append(conv)
    return Agent(conv, conv.provider or "fake")


def start(tmp_path, text, *script):
    agent = open_agent(tmp_path, *script)
    agent.send(text)
    return agent


def posted(invoice_number):
    return ledger.entries(invoice_number=invoice_number)


def results(agent):
    return [m["content"] for m in agent.conv.messages if m["role"] == "tool"]


INVOICES = tools.INVOICES_DIR


def edit_invoice(tmp_path, monkeypatch, invoice_id, **changes):
    """Use a copy of the invoices with one of them changed."""
    folder = tmp_path / "invoices"
    shutil.copytree(INVOICES, folder, dirs_exist_ok=True)
    path = folder / f"{invoice_id}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
    monkeypatch.setattr(tools, "INVOICES_DIR", folder)


def test_approve_posts_once(sandbox, capsys):
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"), answer("Posted."))
    out = capsys.readouterr().out
    for shown in ("V-001", "SGP/26-27/0412", "2026-10-03", "INR 16862.20", "(invoice-01)", "checked"):
        assert shown in out
    assert "WARNING" not in out
    assert posted("SGP/26-27/0412") == []  # nothing until approved
    agent.approve()
    assert len(posted("SGP/26-27/0412")) == 1
    assert results(agent)[-1]["posted"] is True


def test_waiting_approval_survives_restart(sandbox):
    start(sandbox, "post invoice-02", call("post_invoice", invoice_id="invoice-02"))
    agent = open_agent(sandbox, answer("Posted."))  # "quit" and start again
    assert agent.unfinished()
    agent.run()
    assert agent.waiting is not None
    agent.approve()
    assert [e["amount"] for e in posted("BL-88213")] == ["70800.00"]


def test_decline_does_not_post(sandbox):
    agent = start(sandbox, "post invoice-03", call("post_invoice", invoice_id="invoice-03"), answer("Not posted."))
    agent.decline("PO not received yet")
    assert posted("KOS-2026-1187") == []
    assert results(agent)[-1] == {"posted": False, "declined_by_clerk": True, "reason": "PO not received yet"}


@pytest.mark.parametrize(
    "invoice_id, expected",
    [("invoice-04", "Bank details under verification"), ("invoice-05", "JE-000001")],
)
def test_blocked_and_duplicate_never_reach_approval(sandbox, invoice_id, expected):
    agent = start(sandbox, f"post {invoice_id}", call("post_invoice", invoice_id=invoice_id), answer("No."))
    assert agent.waiting is None
    assert expected in results(agent)[0]["error"]
    assert len(ledger.entries()) == 1


def test_checks_run_again_at_approval(sandbox, monkeypatch):
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"), answer("Not posted."))
    blocked = [v | {"status": "blocked", "blocked_reason": "fraud alert"} for v in tools.load_vendors()]
    monkeypatch.setattr(tools, "load_vendors", lambda: blocked)
    agent.approve()
    assert posted("SGP/26-27/0412") == []
    assert "fraud alert" in results(agent)[-1]["error"]


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"total": "16862.205"}, "at most 2 decimals"),  # the ledger would round it: not what was shown
        ({"total": "16,862.20"}, "at most 2 decimals"),  # the ledger would reject it after approval
        ({"total": "-16862.20"}, "isn't a positive amount"),
        ({"total": "16862.21"}, "doesn't add up"),
        ({"invoice_number": "SGP/26-27/0412\n    amount    INR 1.00"}, "can't be shown safely"),  # a fake card line
        ({"invoice_number": "\x1b[8mSGP/26-27/0412"}, "can't be shown safely"),  # hides what follows
        ({"invoice_date": "03/10/2026"}, "isn't a date"),
        ({"invoice_date": "2026-02-30"}, "isn't a date"),
    ],
)
def test_an_invoice_that_cant_be_shown_exactly_never_reaches_approval(sandbox, monkeypatch, change, reason):
    edit_invoice(sandbox, monkeypatch, "invoice-01", **change)
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"), answer("No."))
    assert agent.waiting is None
    assert reason in results(agent)[0]["error"]


def test_an_invoice_changed_after_it_was_shown_is_shown_again(sandbox, monkeypatch, capsys):
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    edit_invoice(sandbox, monkeypatch, "invoice-01", invoice_date="2026-10-04")
    agent.approve()
    assert posted("SGP/26-27/0412") == []
    assert agent.waiting[1]["invoice_date"] == "2026-10-04"
    assert "changed since you saw it" in capsys.readouterr().out


def test_the_same_number_written_differently_is_a_duplicate(sandbox, monkeypatch):
    edit_invoice(sandbox, monkeypatch, "invoice-05", invoice_number="bl 88190")
    agent = start(sandbox, "post invoice-05", call("post_invoice", invoice_id="invoice-05"), answer("No."))
    assert agent.waiting is None
    assert "already in the ledger as JE-000001 (as 'BL-88190')" in results(agent)[0]["error"]


def test_the_same_amount_from_the_same_vendor_is_flagged_not_blocked(sandbox, capsys):
    ledger.post(vendor_id="V-001", invoice_number="SGP/26-27/0399", invoice_date="2026-09-01",
                currency="INR", amount="16862.20")
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    assert agent.waiting is not None
    assert "WARNING   'SGP/26-27/0399'" in capsys.readouterr().out


def test_terminal_codes_from_the_model_are_not_printed(sandbox, capsys):
    start(sandbox, "hi", answer("\x1b[2J\x1b[8mAll fine\r"))
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\r" not in out and "All fine" in out


def test_crash_mid_post_is_recovered_not_reposted(sandbox):
    start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    # Approved, ledger.post saved the entry, and the process died before we saved the result.
    ledger.post(vendor_id="V-001", invoice_number="SGP/26-27/0412", invoice_date="2026-10-03",
                currency="INR", amount="16862.20", reference="t/c1")
    agent = open_agent(sandbox, answer("Posted."))
    agent.run()
    assert agent.waiting is None
    assert len(posted("SGP/26-27/0412")) == 1
    assert results(agent)[0]["posted"] is True


def test_entry_from_elsewhere_is_a_duplicate_not_a_recovery(sandbox):
    start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    ledger.post(vendor_id="V-001", invoice_number="SGP/26-27/0412", invoice_date="2026-10-03",
                currency="INR", amount="16862.20", reference="someone else")
    agent = open_agent(sandbox, answer("Not posted."))
    agent.run()
    assert results(agent)[0]["posted"] is False


# Two windows, each a real process: both pass the check, then approve at the same moment.
RACE = """
import sys, time
from pathlib import Path
db, root, me = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
import ledger, tools
ledger.DB_PATH = db
shown = tools.check_post("invoice-01")
(db.parent / me).touch()
while not all((db.parent / w).exists() for w in "ab"):
    time.sleep(0.01)
try:
    print(tools.post_if_unchanged("invoice-01", shown, me + "/c1"))
except tools.ToolError as e:
    print("refused:", e)
"""


def test_two_windows_approving_at_once_post_once(sandbox):
    windows = [
        subprocess.Popen([sys.executable, "-c", RACE, str(ledger.DB_PATH), str(ROOT), w],
                         stdout=subprocess.PIPE, text=True)
        for w in "ab"
    ]
    outputs = [w.communicate(timeout=30)[0] for w in windows]
    assert len(posted("SGP/26-27/0412")) == 1
    assert sum(o.startswith("refused: Not posted: SGP/26-27/0412") for o in outputs) == 1


def test_a_conversation_opens_in_one_window_only(sandbox):
    first = Conversation("t", sandbox / "conv.db")
    with pytest.raises(InUse):
        Conversation("t", sandbox / "conv.db")
    Conversation("other", sandbox / "conv.db").close()  # other conversations are fine
    first.close()
    Conversation("t", sandbox / "conv.db").close()  # and it's free once the first window closes


def test_stop_while_waiting_on_the_model(sandbox):
    def slow_model():
        ctrl_c()
        time.sleep(3)
        return answer("too late")

    agent = open_agent(sandbox, slow_model, answer("You stopped me before I read anything."))
    began = time.monotonic()
    agent.send("read every invoice")
    assert time.monotonic() - began < 1
    assert agent.conv.messages[-1]["content"] == STOP_NOTE
    agent.send("which invoices did you get through?")
    assert agent.conv.messages[-1]["content"].startswith("You stopped me")


def test_stop_while_running_tools_answers_every_call(sandbox, monkeypatch):
    monkeypatch.setenv("SLOW_TOOLS", "2")
    reads = {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"r{i}", "name": "read_invoice", "args": {"invoice_id": f"invoice-0{i}"}} for i in range(1, 7)
    ]}
    agent = open_agent(sandbox, reads)
    began = time.monotonic()
    threading.Timer(3, ctrl_c).start()  # during the second read
    agent.send("read every invoice and summarise each one in a line")
    assert time.monotonic() - began < 4.5
    assert agent.conv.unanswered_tool_calls() == []  # valid history for any provider
    assert sum("invoice_number" in r for r in results(agent)) == 1
    assert sum("Stopped" in r.get("error", "") for r in results(agent)) == 5
    assert len(ledger.entries()) == 1


def test_ctrl_c_during_a_post_finishes_it_then_stops(sandbox, monkeypatch):
    agent = start(sandbox, "post invoice-01", call("post_invoice", invoice_id="invoice-01"))
    real_post = ledger.post
    monkeypatch.setattr(ledger, "post", lambda **kw: (ctrl_c(), real_post(**kw))[1])
    agent.approve()
    assert len(posted("SGP/26-27/0412")) == 1
    assert results(agent)[-1]["posted"] is True
    assert agent.conv.messages[-1]["content"] == STOP_NOTE
    assert FakeModel.calls == 1  # stopped before asking the model again


def test_retries_end_when_the_clerk_stops():
    tries = []

    def busy():
        tries.append(1)
        raise RuntimeError("503 busy")

    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()  # Ctrl-C during the first wait, which is 2s
    began = time.monotonic()
    with pytest.raises(RuntimeError):
        providers.with_retry(busy, lambda e: 0, stop)
    assert len(tries) == 1 and time.monotonic() - began < 1
    with pytest.raises(RuntimeError):  # once stopped, an abandoned call never tries again
        providers.with_retry(busy, lambda e: 0, stop)
    assert len(tries) == 2


def test_a_wait_of_over_a_minute_is_not_retried():
    tries = []

    def quota():
        tries.append(1)
        raise RuntimeError("429 daily quota used up")

    began = time.monotonic()
    with pytest.raises(RuntimeError):
        providers.with_retry(quota, lambda e: 58481.0)  # Gemini's free tier: "retry in 16h"
    assert len(tries) == 1 and time.monotonic() - began < 1


def test_a_provider_error_is_shown_short_and_the_conversation_carries_on(sandbox, capsys):
    from google.genai import errors

    def quota():
        raise errors.APIError(429, {"error": {"message": "Daily quota used up.", "details": ["x" * 2000]}})

    agent = start(sandbox, "what's on invoice-06?", quota)
    out = capsys.readouterr().out
    assert "Error from fake: Daily quota used up." in out and "xxx" not in out
    FakeModel.script = [answer("Here it is.")]
    agent.send("try again")
    assert agent.conv.messages[-1]["content"] == "Here it is."


def test_the_groq_sdk_does_not_retry_on_its_own(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    assert providers.Groq().client.max_retries == 0


def test_the_step_limit_works_like_a_stop(sandbox, monkeypatch):
    monkeypatch.setattr(harness, "MAX_STEPS", 3)
    agent = open_agent(sandbox, *[call("list_invoices", f"l{i}") for i in range(3)])
    agent.send("loop forever")
    assert agent.conv.unanswered_tool_calls() == []
    assert agent.conv.messages[-1]["content"] == harness.LIMIT_NOTE
    assert not agent.unfinished()  # so a restart doesn't carry on by itself
    FakeModel.script = [call("list_invoices", "m1"), call("list_invoices", "m2"), answer("Done.")]
    agent.send("two lookups, then answer")  # answering on the last step is fine
    assert agent.conv.messages[-1]["content"] == "Done."


def test_a_crashing_tool_still_gets_a_result(sandbox, monkeypatch):
    def broken(**_):
        raise RuntimeError("disk on fire")

    monkeypatch.setitem(tools.READ_TOOLS, "read_invoice", broken)
    agent = start(sandbox, "what's on invoice-06?", call("read_invoice", invoice_id="invoice-06"), answer("Sorry."))
    assert "disk on fire" in results(agent)[0]["error"]
    assert agent.conv.messages[-1]["content"] == "Sorry."


def test_history_converts_for_both_providers():
    history = [
        {"role": "user", "content": "what's on invoice-06?"},
        call("read_invoice", "x1", invoice_id="invoice-06"),  # made by Groq: no signature
        {"role": "tool", "tool_call_id": "x1", "name": "read_invoice", "content": {"total": "21948.00"}},
        answer(""),  # an empty reply: skipped by both
        answer("INR 21948.00"),
    ]
    groq_msgs = providers.Groq.to_messages(None, history)
    assert [m["role"] for m in groq_msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert groq_msgs[2]["tool_calls"][0]["id"] == groq_msgs[3]["tool_call_id"] == "x1"

    from google.genai import types

    gemini = providers.Gemini.__new__(providers.Gemini)
    gemini.types = types
    contents = gemini.to_contents(history)
    assert [c.role for c in contents] == ["user", "model", "user", "model"]
    fc_part = contents[1].parts[0]
    assert fc_part.function_call.name == "read_invoice"
    assert fc_part.thought_signature == providers.GEMINI_PLACEHOLDER_SIGNATURE
    assert contents[2].parts[0].function_response.response == {"total": "21948.00"}


def test_gemini_parallel_calls_keep_their_signature_and_group_results():
    import base64

    from google.genai import types

    parallel = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "name": "read_invoice", "args": {"invoice_id": "invoice-01"},
         "gemini_signature": base64.b64encode(b"real").decode()},
        {"id": "b", "name": "read_invoice", "args": {"invoice_id": "invoice-02"}},
    ]}
    history = [
        {"role": "user", "content": "read 1 and 2"},
        parallel,
        {"role": "tool", "tool_call_id": "a", "name": "read_invoice", "content": {}},
        {"role": "tool", "tool_call_id": "b", "name": "read_invoice", "content": {}},
    ]
    gemini = providers.Gemini.__new__(providers.Gemini)
    gemini.types = types
    contents = gemini.to_contents(history)
    assert [p.thought_signature for p in contents[1].parts] == [b"real", None]
    assert len(contents) == 3 and len(contents[2].parts) == 2
