"""Example answer checker: is the invoice in the reply readable, and do its lines add up?

Reads one ``synaptic-answer-check/v1`` request from stdin and writes one JSON
reply to stdout. The invoice is the assistant's last message, for example:

    {"lines": [{"item": "Paint", "quantity": 3, "price": 20}], "total": 60}

Run by the operator only, for example:
    python -m SynthChat.run generate ... --answer-checker-config examples/answer_checker/checker.yaml
"""

import json
import sys
from decimal import Decimal


def readable(invoice):
    if invoice is None:
        return {"result": "fail", "detail": "The reply is not an invoice in JSON."}
    return {"result": "pass"}


def total(invoice):
    if invoice is None:
        # Nothing to add up. That is no mistake in the total; `readable` reports it.
        return {"result": "error", "detail": "There is no invoice to add up."}
    right = sum(line["quantity"] * line["price"] for line in invoice["lines"])
    if right == invoice["total"]:
        return {"result": "pass"}
    # The detail is for a person. The model only gets the scenario's own feedback sentence.
    return {"result": "fail", "detail": f"The lines add up to {right}, the invoice says {invoice['total']}."}


CHECKS = {"readable": readable, "total": total}


def read_invoice(conversation):
    replies = [message["content"] for message in conversation if message["role"] == "assistant"]
    try:
        invoice = json.loads(replies[-1], parse_float=Decimal)
        numbers = [invoice["total"], *(line[key] for line in invoice["lines"] for key in ("quantity", "price"))]
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return invoice if all(type(number) in (int, Decimal) for number in numbers) else None


def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if request.get("protocol") != "synaptic-answer-check/v1":
        sys.stderr.write("unsupported protocol\n")
        return 2
    invoice = read_invoice(request["conversation"])
    sys.stdout.write(json.dumps({"checks": {check: CHECKS[check](invoice) for check in request["checks"]}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
