"""Signed (SigV4) test of the deployed framework with made-up readings:  python3 test_live.py <API URL>"""
import json, statistics, sys, time, urllib.error, urllib.request, uuid
from datetime import datetime, timedelta
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session

url, creds = sys.argv[1], Session().get_credentials()
start = datetime(2026, 1, 1, 8, 0)
FALLING = [170, 160, 148, 136, 124, 112, 100, 89, 79]      # "falling towards a low" from aws/test_app.py


def call(values, ref, signed=True):
    body = json.dumps({"patient_ref": ref, "readings": [{"t": (start + timedelta(minutes=15*i)).isoformat(), "mg_dl": v} for i, v in enumerate(values)]})
    for attempt in range(3):
        req = AWSRequest("POST", url, data=body, headers={"Content-Type": "application/json"})
        if signed: SigV4Auth(creds.get_frozen_credentials(), "execute-api", "eu-west-2").add_auth(req)
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body.encode(), dict(req.headers), method="POST"), timeout=35) as x: s, text = x.status, x.read().decode()
        except urllib.error.HTTPError as e: s, text = e.code, e.read().decode()
        ms = (time.perf_counter() - t)*1000
        if s not in (429, 502, 503, 504): break
        print(f"HTTP {s}, trying again"); time.sleep(2)    # slow first start or rate limit
    return s, json.loads(text), ms


def need(ok, what):
    print("PASS" if ok else "FAIL", what)
    if not ok: sys.exit("LIVE TEST FAILED")


ref = "test-" + uuid.uuid4().hex[:12]
need(call(FALLING, ref, signed=False)[0] == 403, "unsigned request refused (HTTP 403)")
s, out, first = call(FALLING, ref); print(json.dumps(out, indent=1))
need(s == 200 and out["low_within_30min"]["alert"], f"signed request answered with a low-glucose alert ({first:.0f} ms, first call)")
need(out["interval_method"] == "adaptive", "patient state is stored in DynamoDB (adaptive interval)")
w0 = out["forecast_30min"]["high_90"] - out["forecast_30min"]["low_90"]
wide = [*FALLING, 200, 320, 330, 340]                      # impossible jump: earlier intervals are missed
for n in range(10, 14): s, last, _ = call(wide[:n], ref)
fixed = call(wide, None)[1]                                # same readings without patient state
width = lambda o: o["forecast_30min"]["high_90"] - o["forecast_30min"]["low_90"]
need(width(last) > width(fixed), f"interval widened after misses ({width(fixed):.1f} -> {width(last):.1f} mg/dL)")
warm = []
for _ in range(10): warm.append(call(wide, ref)[2]); time.sleep(.25)
print(f"Response time, next 10 calls: median {statistics.median(warm):.0f} ms, min {min(warm):.0f}, max {max(warm):.0f}")
print("LIVE TEST PASSED")
