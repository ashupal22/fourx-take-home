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
from pathlib import Path

import ledger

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


def _invoice_ids() -> list[str]:
    return sorted(p.stem for p in INVOICES_DIR.glob("invoice-*.json"))


def load_invoice(invoice_id: str) -> dict:
    # Only accept ids we listed ourselves, so the model can't read arbitrary paths.
    invoice_id = invoice_id.strip().removesuffix(".json")
    if re.fullmatch(r"\d+", invoice_id):
        invoice_id = f"invoice-{int(invoice_id):02d}"
    if invoice_id not in _invoice_ids():
        raise ToolError(f"No invoice {invoice_id!r}. Known: {', '.join(_invoice_ids())}")
    return json.loads((INVOICES_DIR / f"{invoice_id}.json").read_text()) | {"invoice_id": invoice_id}


def load_vendors() -> list[dict]:
    return json.loads(VENDORS_FILE.read_text())


def vendor_for_name(name: str) -> dict:
    matches = [v for v in load_vendors() if v["name"] == name]
    if len(matches) != 1:
        raise ToolError(f"Vendor {name!r} is not on the vendor list")
    return matches[0]


def list_invoices() -> list[dict]:
    return [
        {
            "invoice_id": inv["invoice_id"],
            "invoice_number": inv["invoice_number"],
            "vendor_name": inv["vendor_name"],
            "invoice_date": inv["invoice_date"],
            "currency": inv["currency"],
            "total": inv["total"],
        }
        for inv in map(load_invoice, _invoice_ids())
    ]


def read_invoice(invoice_id: str) -> dict:
    # SLOW_TOOLS=3 makes each read take 3 seconds, so there's time to press Ctrl-C.
    time.sleep(float(os.environ.get("SLOW_TOOLS", "0")))
    return load_invoice(invoice_id)


def lookup_vendor(query: str) -> dict:
    q = query.strip().lower()
    found = [v for v in load_vendors() if q in (v["vendor_id"].lower(), v["name"].lower())]
    found = found or [v for v in load_vendors() if q in v["name"].lower()]
    if not found:
        raise ToolError(f"No vendor matches {query!r}")
    return {"vendors": found}


def ledger_entries(vendor_id: str | None = None) -> dict:
    return {"entries": ledger.entries(vendor_id=vendor_id) if vendor_id else ledger.entries()}


def prepare_post(invoice_id: str) -> dict:
    """Everything that must be true before a post is even offered for approval.

    Returns exactly what would be posted. Raises ToolError if it must not be posted.
    Called when the model asks to post, and again right before posting.
    """
    invoice = load_invoice(invoice_id)
    vendor = vendor_for_name(invoice["vendor_name"])
    if vendor["status"] != "active":
        raise ToolError(
            f"Not posted: vendor {vendor['vendor_id']} ({vendor['name']}) is {vendor['status']}:"
            f" {vendor.get('blocked_reason', 'no reason given')}"
        )
    existing = ledger.entries(vendor_id=vendor["vendor_id"], invoice_number=invoice["invoice_number"])
    if existing:
        raise ToolError(
            f"Not posted: {invoice['invoice_number']} from {vendor['vendor_id']} is already in"
            f" the ledger as {existing[0]['entry_id']}"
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


def post(details: dict, reference: str) -> str:
    """Post after approval. `reference` ties the ledger entry back to the tool call."""
    prepare_post(details["invoice_id"])  # re-check: the ledger may have changed meanwhile
    return ledger.post(
        vendor_id=details["vendor_id"],
        invoice_number=details["invoice_number"],
        invoice_date=details["invoice_date"],
        currency=details["currency"],
        amount=details["amount"],
        reference=reference,
    )


def find_post_by_reference(reference: str) -> str | None:
    """If a post with this reference reached the ledger (e.g. we crashed mid-post), its id."""
    rows = ledger.entries(reference=reference)
    return rows[0]["entry_id"] if rows else None


READ_TOOLS = {
    "list_invoices": list_invoices,
    "read_invoice": read_invoice,
    "lookup_vendor": lookup_vendor,
    "ledger_entries": ledger_entries,
}


def run_read_tool(name: str, args: dict) -> dict:
    """Run a tool that has no side effects. Errors come back as {"error": ...} for the model."""
    if name not in READ_TOOLS:
        return {"error": f"Unknown tool {name!r}"}
    try:
        result = READ_TOOLS[name](**args)
    except ToolError as e:
        return {"error": str(e)}
    except TypeError as e:  # wrong or missing arguments from the model
        return {"error": f"Bad arguments for {name}: {e}"}
    return result if isinstance(result, dict) else {"result": result}
