"""Public preview page on AWS. Runs the Forecast function on three made-up examples only; visitors cannot send readings."""
import json, os
from datetime import datetime, timedelta
import boto3

EXAMPLES = {"falling": [170, 160, 148, 136, 124, 112, 100, 89, 79],
            "steady": [118, 120, 119, 121, 122, 120, 119, 121, 120],
            "rising": [110, 118, 129, 142, 156, 171, 185, 198, 209]}
PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html"), encoding="utf-8").read()
aws = boto3.client("lambda")


def reply(code, kind, body):
    return {"statusCode": code, "headers": {"Content-Type": kind, "Cache-Control": "no-store"}, "body": body}


def handler(event, context=None):
    name = (event.get("pathParameters") or {}).get("example")
    if name is None:
        return reply(200, "text/html; charset=utf-8", PAGE)
    if name not in EXAMPLES:
        return reply(404, "application/json", '{"error": "unknown example"}')
    sent = [{"t": (datetime(2026, 1, 1, 8) + timedelta(minutes=15*i)).isoformat(), "mg_dl": g} for i, g in enumerate(EXAMPLES[name])]
    r = aws.invoke(FunctionName=os.environ["FORECAST"], Payload=json.dumps({"body": json.dumps({"readings": sent})}))
    out = json.loads(r["Payload"].read())
    if r.get("FunctionError") or out.get("statusCode") != 200:
        return reply(502, "application/json", '{"error": "forecast failed"}')
    return reply(200, "application/json", json.dumps({"sent": sent, "answer": json.loads(out["body"])}))
