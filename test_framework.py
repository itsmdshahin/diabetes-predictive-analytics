"""Local tests with simulated AWS (no account needed):  pip install -r serving/requirements.txt pandas scikit-learn "moto[s3,dynamodb]"
then  python test_framework.py"""
import contextlib, hashlib, importlib.util, io, json, logging, os, sys
from datetime import datetime, timedelta
os.environ.update(AWS_ACCESS_KEY_ID="test", AWS_SECRET_ACCESS_KEY="test", AWS_DEFAULT_REGION="eu-west-2")
import boto3, numpy as np, pandas as pd
from moto import mock_aws
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, path)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


old, app, train, registry = load("old", "../aws/app.py"), load("app", "serving/app.py"), load("train", "training/train.py"), load("registry", "registry.py")
T0 = datetime(2026, 1, 1, 8, 0); rng = np.random.RandomState(0); quiet = lambda: contextlib.redirect_stdout(io.StringIO())


def readings(v, start=T0, step=15): return [{"t": (start + timedelta(minutes=step*i)).isoformat(), "mg_dl": float(x)} for i, x in enumerate(v)]
def call(r, ref=None, mod=app):
    with quiet(): x = mod.handler({"body": json.dumps({"patient_ref": ref, "readings": r})})
    return x["statusCode"], json.loads(x["body"])
def walk(n, jump=14): return np.clip(140 + np.cumsum(rng.normal(0, jump, n)), 40, 400).round(0)
def tables():
    boto3.client("dynamodb").create_table(TableName="state", BillingMode="PAY_PER_REQUEST", AttributeDefinitions=[{"AttributeName": "patient", "AttributeType": "S"}],
                                          KeySchema=[{"AttributeName": "patient", "KeyType": "HASH"}])
    app.TABLE = "state"; vars(app).pop("_table", None)


# 1. Without patient state the answers equal aws/app.py
for i in range(200):
    r = readings(walk(9), T0 + timedelta(minutes=37*i)); a, b = call(r, mod=old)[1], call(r)[1]
    assert b.pop("interval_method") == "split_conformal" and a == b
print("PASS 200 random requests: same forecast, interval and alert as aws/app.py")

# 2. With state, the interval equals the notebook's adaptive conformal algorithm at every step
with mock_aws():
    tables(); v = walk(120, 22); M = app.model(); n = len(v) - 4; seqs = [(T0 + timedelta(minutes=15*(i+8)), v[i:i+9]) for i in range(n - 8)]
    X = np.vstack([app.features(w[::-1], t) for t, w in seqs])
    d = pd.DataFrame({"t": [t for t, _ in seqs], "person": "p", "y30": v[10:10+len(seqs)], "y60": v[12:12+len(seqs)]})
    want = {}
    for h in (30, 60):
        p = np.sort(np.stack([X[:, 0] + M.m[f"q{q}_{h}"].predict(X) for q in ("05", "95")]), 0); want[h] = train.aci(d, p[0], p[1], M.cal[h], h)
    al = {30: [], 60: []}; cov = {30: [], 60: []}
    for i, (t, w) in enumerate(seqs):
        out, alpha, seen = app.infer(readings(w, t - timedelta(minutes=120)), "patient-01")
        for h in al: al[h].append(alpha[h]); cov[h] += seen[h]
    for h in al:
        assert np.allclose(al[h], want[h][1]) and cov[h] == [int(c) for c in want[h][0][:len(cov[h])]] and len(cov[h]) == len(seqs) - h//15
    assert min(cov[30]) == 0 and len(set(al[30])) > 3
    print(f"PASS adaptive intervals equal the notebook algorithm over {len(seqs)} steps ({cov[30].count(0)} misses learned from)")

    # 3. Stored state: pseudonymous, no change on repeats or late data, survives clashes, falls back if DynamoDB fails
    items = boto3.client("dynamodb").scan(TableName="state")["Items"]; assert len(items) == 1 and "patient-01" not in json.dumps(items) and "expires" in items[0]
    t, w = seqs[-1]; r = readings(w, t - timedelta(minutes=120)); before = items; a = call(r, "patient-01")[1]; call(readings(seqs[3][1], T0 + timedelta(minutes=45)), "patient-01")
    assert boto3.client("dynamodb").scan(TableName="state")["Items"] == before and a["interval_method"] == "adaptive"
    r5 = [readings(walk(40), T0, 5)[:n] for n in (25, 26, 27, 28)]; [call(x, "five-min") for x in r5]
    s = app.load_state(app.check_ref("five-min"), M.version)[0]; assert len(s["pending"]["30"]) == 2       # 08:00+2h and 15 min later only
    real, fails = app.save_state, [1]
    app.save_state = lambda *k: False if fails and fails.pop() else real(*k)
    assert call(readings(walk(9)), "clash-test")[1]["interval_method"] == "adaptive"; app.save_state = real
    app.TABLE = "missing"; del app._table; logging.disable(50); s, o = call(readings(walk(9)), "patient-02"); logging.disable(0)
    assert s == 200 and o["interval_method"] == "split_conformal"; app.TABLE = None
    print("PASS state: pseudonymous, repeat-safe, 5-minute sensors, write clashes, safe fallback")

# 4. Bad input, and nothing personal in the logs
for bad in ({"body": "not json"}, {"body": "[]"}, {"body": json.dumps({"readings": [{"t": "x", "mg_dl": "y"}]})}, {"body": json.dumps({"readings": readings([120, 121])})},
            {"body": json.dumps({"patient_ref": "Jane Doe", "readings": readings(walk(9))})}, {"body": json.dumps({"patient_ref": 5, "readings": readings(walk(9))})}):
    assert app.handler(bad)["statusCode"] == 400
with mock_aws():
    tables(); buf = io.StringIO()
    with contextlib.redirect_stdout(buf): app.handler({"body": json.dumps({"patient_ref": "secret-ref", "readings": readings([173, 163, 151, 139, 127, 113, 101, 89, 77])})})
    line = json.loads(buf.getvalue()); names = {m["Name"] for m in line["_aws"]["CloudWatchMetrics"][0]["Metrics"]}
    assert set(line) == {"_aws", "Service", "event", "version"} | names and names <= {"AlertRate", "StateErrors", "Alpha30", "Coverage30", "Coverage60"}
    assert "secret-ref" not in buf.getvalue() and app.check_ref("secret-ref") not in buf.getvalue(); app.TABLE = None
print("PASS bad input gives HTTP 400; logs hold no readings or patient reference")

# 5. Registry: gate -> review -> release -> the API loads it; changed files are refused
with mock_aws():
    s3 = boto3.client("s3"); s3.create_bucket(Bucket="models", CreateBucketConfiguration={"LocationConstraint": "eu-west-2"}); folder = os.path.join(HERE, "serving", "model")
    def stops(f, *a, **k):
        try:
            with quiet(): f(*a, **k)
        except (SystemExit, RuntimeError): return True
        return False
    app.BUCKET, app._model, app._checked = "models", None, 0; assert app.model().version == "1.0.0"                 # nothing approved: container version
    with quiet(): registry.upload(s3, "models", folder)
    assert stops(registry.approve, s3, "models", "1.0.0", "T", ask=lambda q: "no") and app.approved_version(s3) is None
    with quiet(): registry.approve(s3, "models", "1.0.0", "Tester", ask=lambda q: "approve 1.0.0"); registry.status(s3, "models")
    app._model, app._checked = None, 0
    assert app.model().version == "1.0.0" and app.approved_version(s3)["reviewer"] == "Tester"
    s3.put_object(Bucket="models", Key="releases/1.0.0/alert.txt", Body=b"changed"); app._model, app._checked = None, 0
    logging.disable(50); assert stops(app.model); logging.disable(0)
    s3.put_object(Bucket="models", Key="candidates/1.0.0/alert.txt", Body=b"changed"); assert stops(registry.approve, s3, "models", "1.0.0", "T", ask=lambda q: "approve 1.0.0")
    bad = json.load(open(f"{folder}/metrics.json")); bad["rmse_30"] = 30; bad["gate"] = train.gate(bad); assert not bad["gate"]["passed"]
    raw = json.dumps(bad).encode(); man = json.load(open(f"{folder}/manifest.json")); man["files"]["metrics.json"] = hashlib.sha256(raw).hexdigest(); man["version"] = "bad"
    for f in man["files"]: s3.put_object(Bucket="models", Key=f"candidates/bad/{f}", Body=raw if f == "metrics.json" else open(f"{folder}/{f}", "rb").read())
    s3.put_object(Bucket="models", Key="candidates/bad/manifest.json", Body=json.dumps(man).encode()); assert stops(registry.approve, s3, "models", "bad", "T", ask=lambda q: "approve bad")
print("PASS registry: failed UK test, refused review and changed files are all blocked; approved version is loaded")

# 6. The retraining launcher sends a valid, time-limited job request (checked against the AWS API model)
from unittest import mock
from botocore.stub import Stubber, ANY
launch = load("launch", "training/launch.py"); sm, lam = boto3.client("sagemaker"), boto3.client("lambda"); os.environ.update(MODEL_BUCKET="models", TRAINING_ROLE="arn:aws:iam::123456789012:role/training")
with Stubber(sm) as a, Stubber(lam) as b, mock.patch.object(launch.boto3, "client", lambda n: {"sagemaker": sm, "lambda": lam}[n]):
    b.add_response("get_function", {"Code": {"ImageUri": "x.dkr.ecr/y:v1"}}, {"FunctionName": "f"})
    a.add_response("create_training_job", {"TrainingJobArn": "arn:aws:sagemaker:eu-west-2:123456789012:training-job/x"}, {k: ANY for k in ("TrainingJobName", "RoleArn", "AlgorithmSpecification", "InputDataConfig", "OutputDataConfig", "ResourceConfig", "Environment")} | {"StoppingCondition": {"MaxRuntimeInSeconds": 3600}})
    assert launch.handler({}, mock.Mock(function_name="f"))["training_job"].startswith("glucose-cw2-r")
print("PASS retraining launcher: valid SageMaker request, one-hour limit")
print("ALL FRAMEWORK TESTS PASSED")
