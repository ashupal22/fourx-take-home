"""The agent's tools, and the checks that guard posting.

The model only ever names a tool and its arguments. Everything here runs in our code,
and every rule that matters (blocked vendors, duplicates) is checked here, not in the
prompt.
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import closing
from pathlib import Path

import ledger
from store import exclusive_lock

HERE = Path(__file__).parent
INVOICES_DIR = HERE / "invoices"
VENDORS_FILE = HERE / "vendors.json"

POST_TOOL = "post_invoice"

# One schema per tool, in plain JSON Schema. Each provider adapter converts these.
SCHEMAS = [
    {
        "name": "list_invoices",
        "description": "List every invoice in the inbox with its id, number, vendor, date and total.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "read_invoice",
        "description": "Read one invoice in full: lines, taxes and totals.",
        "parameters": {
            "type": "object",
            "properties": {"invoice_id": {"type": "string", "description": "e.g. invoice-01"}},
            "required": ["invoice_id"],
        },
    },
    {
        "name": "lookup_vendor",
        "description": "Look up a vendor by vendor_id (V-001) or by name. Returns its status.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "vendor_id or name"}},
            "required": ["query"],
        },
    },
    {
        "name": "ledger_entries",
        "description": "List entries already posted to the ledger, optionally for one vendor_id.",
        "parameters": {
            "type": "object",
            "properties": {"vendor_id": {"type": "string"}},
        },
    },
    {
        "name": POST_TOOL,
        "description": (
            "Post an invoice to the ledger. The program checks the vendor and the ledger and "
            "asks the clerk to approve before anything is posted; you don't need to ask first."
        ),
        "parameters": {
            "type": "object",
            "properties": {"invoice_id": {"type": "string", "description": "e.g. invoice-01"}},
            "required": ["invoice_id"],
        },
    },
]


class ToolError(Exception):
    """A problem the model should hear about (bad id, blocked vendor...), not a crash."""


class AlreadyPosted(ToolError):
    def __init__(self, invoice: dict, entries: list[dict]):
        first = entries[0]
        super().__init__(
            f"Not posted: {invoice['invoice_number']} from {first['vendor_id']} is already in"
            f" the ledger as {first['entry_id']}"
        )
        self.entries = entries


class Changed(ToolError):
    """The invoice no longer matches what the clerk was shown."""

    def __init__(self, details: dict):
        super().__init__("Not posted: the invoice changed since the clerk saw it")
        self.details = details


def _invoice_ids() -> list[str]:
    return sorted(p.stem for p in INVOICES_DIR.glob("invoice-*.json"))


def load_invoice(invoice_id: str) -> dict:
    # Accept "invoice-01", "invoice-1" or "1", but only open files we listed ourselves,
    # so the model can't make us read an arbitrary path.
    match = re.fullmatch(r"(?:invoice-?)?(\d+)(?:\.json)?", str(invoice_id).strip().lower())
    invoice_id = f"invoice-{int(match.group(1)):02d}" if match else str(invoice_id)
    if invoice_id not in _invoice_ids():
        raise ToolError(f"No invoice {invoice_id!r}. Known: {', '.join(_invoice_ids())}")
    return json.loads((INVOICES_DIR / f"{invoice_id}.json").read_text()) | {"invoice_id": invoice_id}


def load_vendors() -> list[dict]:
    return json.loads(VENDORS_FILE.read_text())


def list_invoices() -> dict:
    keys = ("invoice_id", "invoice_number", "vendor_name", "invoice_date", "currency", "total")
    return {"invoices": [{k: inv[k] for k in keys} for inv in map(load_invoice, _invoice_ids())]}


def read_invoice(invoice_id: str) -> dict:
    # SLOW_TOOLS=3 makes each read take 3 seconds, so there's time to press Ctrl-C.
    time.sleep(float(os.environ.get("SLOW_TOOLS", "0")))
    return load_invoice(invoice_id)


def lookup_vendor(query: str) -> dict:
    q = str(query).strip().lower()
    found = [v for v in load_vendors() if q in (v["vendor_id"].lower(), v["name"].lower())]
    found = found or [v for v in load_vendors() if q and q in v["name"].lower()]
    if not found:
        raise ToolError(f"No vendor matches {query!r}")
    return {"vendors": found}


def ledger_entries(vendor_id: str | None = None) -> dict:
    return {"entries": ledger.entries(vendor_id=vendor_id) if vendor_id else ledger.entries()}


READ_TOOLS = {
    "list_invoices": list_invoices,
    "read_invoice": read_invoice,
    "lookup_vendor": lookup_vendor,
    "ledger_entries": ledger_entries,
}


def run_read_tool(name: str, args: dict) -> dict:
    """Run a tool that changes nothing. Expected problems come back as {"error": ...}."""
    if name not in READ_TOOLS:
        return {"error": f"Unknown tool {name!r}"}
    try:
        return READ_TOOLS[name](**args)
    except ToolError as e:
        return {"error": str(e)}


def check_post(invoice_id: str) -> dict:
    """Everything that must be true before a post is offered to the clerk, and again
    right before it's posted. Returns exactly what would be posted, built from our files,
    never from the model's words. Raises ToolError if it must not be posted.
    """
    invoice = load_invoice(invoice_id)
    vendors = [v for v in load_vendors() if v["name"] == invoice["vendor_name"]]
    if len(vendors) != 1:
        raise ToolError(f"Not posted: vendor {invoice['vendor_name']!r} is not on the vendor list")
    vendor = vendors[0]
    # The ledger comes before the vendor status: if we posted this and then crashed, the
    # caller needs to see that entry even if the vendor has been blocked since.
    existing = ledger.entries(vendor_id=vendor["vendor_id"], invoice_number=invoice["invoice_number"])
    if existing:
        raise AlreadyPosted(invoice, existing)
    if vendor["status"] != "active":
        raise ToolError(
            f"Not posted: vendor {vendor['vendor_id']} ({vendor['name']}) is {vendor['status']}:"
            f" {vendor.get('blocked_reason', 'no reason given')}"
        )
    return {
        "invoice_id": invoice["invoice_id"],
        "vendor_id": vendor["vendor_id"],
        "vendor_name": vendor["name"],
        "invoice_number": invoice["invoice_number"],
        "invoice_date": invoice["invoice_date"],
        "currency": invoice["currency"],
        "amount": invoice["total"],
    }


def post_if_unchanged(invoice_id: str, shown: dict, reference: str) -> str:
    """Check again and post, holding the posting lock, so another window can't post the
    same invoice between our check and our post. Raises Changed if the invoice no longer
    matches what the clerk saw. Returns the new entry's id.
    """
    try:
        lock = exclusive_lock(ledger.DB_PATH.parent / ".locks" / "ledger.lock", timeout=5)
    except TimeoutError:
        raise ToolError("Not posted: another window is posting right now. Try again in a moment.") from None
    with closing(lock):
        details = check_post(invoice_id)
        if details != shown:
            raise Changed(details)
        return post(details, reference)


def post(details: dict, reference: str) -> str:
    """Post what the clerk approved. `reference` ties the ledger entry to the tool call."""
    return ledger.post(
        vendor_id=details["vendor_id"],
        invoice_number=details["invoice_number"],
        invoice_date=details["invoice_date"],
        currency=details["currency"],
        amount=details["amount"],
        reference=reference,
    )
