"""AWS Lambda handler for the full framework: forecast, patient-adaptive 90% interval and low-glucose alert.

Same models and features as ../../aws/app.py. Added here: approved model versions from S3, a pseudonymous
state per patient in DynamoDB (adaptive conformal inference, notebook section 7) and CloudWatch metrics.
Readings and patient references are never written to the logs.
"""
import hashlib, json, logging, math, os, re, tempfile, time
from datetime import datetime, timedelta
import numpy as np
import lightgbm as lgb

log = logging.getLogger(); log.setLevel(logging.INFO)
HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET, TABLE = os.environ.get("MODEL_BUCKET"), os.environ.get("STATE_TABLE")
STEP, HALF = timedelta(minutes=15), timedelta(minutes=7.5)
ALPHA, GAMMA, A_MIN, A_MAX = .10, .01, .001, .5            # same values as the notebook
KEEP_DAYS, RECHECK_S = 30, 300                             # state retention; how often a new approval is looked for
HORIZONS = (30, 60)


class BadInput(ValueError):
    pass


# ---------- model versions ----------
class Model:
    def __init__(self, folder):
        self.cfg = json.load(open(os.path.join(folder, "config.json")))
        self.version, self.lags = self.cfg["version"], self.cfg["lags"]
        self.m = {k: lgb.Booster(model_file=os.path.join(folder, f"{k}.txt")) for k in self.cfg["models"]}
        c = np.load(os.path.join(folder, "calibration.npz")); self.cal = {h: c[f"s{h}"] for h in HORIZONS}

    def qhat(self, h, a):
        s = self.cal[h]; return float(s[min(len(s) - 1, max(0, int(np.ceil((len(s) + 1)*(1 - a))) - 1))])


def approved_version(s3):
    """The registry pointer written by registry.py after the UK test and the safety review. None = nothing approved yet."""
    try:
        return json.loads(s3.get_object(Bucket=BUCKET, Key="registry/approved.json")["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None


def fetch(s3, pointer):
    """Download one release and check every file against the approved SHA-256 values."""
    v = pointer["version"]; folder = os.path.join(tempfile.gettempdir(), "models", v); os.makedirs(folder, exist_ok=True)
    raw = s3.get_object(Bucket=BUCKET, Key=f"releases/{v}/manifest.json")["Body"].read()
    if hashlib.sha256(raw).hexdigest() != pointer["manifest_sha256"]:
        raise RuntimeError("manifest does not match the approved version")
    for name, sha in json.loads(raw)["files"].items():
        data = s3.get_object(Bucket=BUCKET, Key=f"releases/{v}/{name}")["Body"].read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"{name} does not match the approved version")
        with open(os.path.join(folder, os.path.basename(name)), "wb") as f:
            f.write(data)
    return Model(folder)


_model, _checked = None, 0.0


def model():
    global _model, _checked
    if _model is not None and (not BUCKET or time.time() - _checked < RECHECK_S):
        return _model
    if not BUCKET:
        _model = Model(os.path.join(HERE, "model")); return _model
    try:
        import boto3
        s3 = boto3.client("s3"); p = approved_version(s3)
        if p is None:
            _model = _model or Model(os.path.join(HERE, "model"))      # version 1.0.0 packed in the container
        elif _model is None or _model.version != p["version"]:
            _model = fetch(s3, p)
    except Exception:
        if _model is None:
            raise                                          # never start with an unverified model
        log.exception("model check failed; keeping version %s", _model.version)
    _checked = time.time()
    return _model


# ---------- input and features (unchanged logic) ----------
def parse(readings):
    try:
        pts = sorted((datetime.fromisoformat(r["t"]).replace(tzinfo=None), float(r["mg_dl"])) for r in readings)
    except (KeyError, TypeError, ValueError) as e:
        raise BadInput("each reading needs an ISO time 't' and a number 'mg_dl'") from e
    pts = [(t, g) for t, g in pts if 36 <= g <= 510]
    if not pts:
        raise BadInput("no valid readings")
    return pts


def to_slots(pts, lags):
    """Causal 15-minute grid ending at the newest reading: each slot = last value received in that slot."""
    now = pts[-1][0]; slots = [math.nan] * lags
    for t, g in pts:
        k = int((now - t) / STEP)
        if 0 <= k < lags:
            slots[k] = g
    for k in range(1, lags):
        if math.isnan(slots[k]) and k + 1 < lags and not math.isnan(slots[k + 1]):
            slots[k] = slots[k + 1]
    if any(math.isnan(s) for s in slots):
        raise BadInput("not enough history: two hours without long gaps are required")
    return now, np.array(slots)


def features(g, now):
    h = now.hour + now.minute / 60
    return np.array([[*g, g[0]-g[1], g[0]-g[2], g[0]-g[4], (g[0]-g[1]) - (g[1]-g[2]), g[:5].mean(), g[:5].std(), g.mean(), g.std(),
                      g.min(), g.max(), math.sin(2*math.pi*h/24), math.cos(2*math.pi*h/24)]])


# ---------- adaptive state ----------
def new_state(version):
    return {"version": version, "last": None, "alpha": {str(h): ALPHA for h in HORIZONS}, "pending": {str(h): [] for h in HORIZONS}}


def learn(state, pts, now):
    """Score earlier forecasts whose time has come and move alpha. Returns {horizon: [1 if covered else 0, ...]}."""
    seen = {h: [] for h in HORIZONS}
    for h in HORIZONS:
        a, wait = state["alpha"][str(h)], []
        for due, lo, hi in state["pending"][str(h)]:
            d = datetime.fromisoformat(due)
            if d > now:
                wait.append([due, lo, hi]); continue
            near = [(abs(t - d), g) for t, g in pts if abs(t - d) <= HALF]
            if near:
                y = min(near)[1]; hit = lo <= y <= hi; seen[h].append(int(hit))
                a = min(A_MAX, max(A_MIN, a + GAMMA*(ALPHA - (not hit))))
            elif now - d < HALF:
                wait.append([due, lo, hi])                 # the reading may still arrive
        state["alpha"][str(h)], state["pending"][str(h)] = a, wait
    return seen


def table():
    global _table
    try:
        return _table
    except NameError:
        import boto3
        _table = boto3.resource("dynamodb").Table(TABLE); return _table


def load_state(key, version):
    item = table().get_item(Key={"patient": key}, ConsistentRead=True).get("Item")
    if not item:
        return new_state(version), 0
    s = json.loads(item["state"])
    return (s if s["version"] == version else new_state(version)), int(item["rev"])


def save_state(key, state, rev):
    """Write only if nobody else changed the item since it was read. Returns False on a clash."""
    t = table()
    try:
        t.put_item(Item={"patient": key, "state": json.dumps(state), "rev": rev + 1, "expires": int(time.time()) + KEEP_DAYS*86400},
                   ConditionExpression="attribute_not_exists(patient) OR rev = :r", ExpressionAttributeValues={":r": rev})
        return True
    except t.meta.client.exceptions.ConditionalCheckFailedException:
        return False


def check_ref(ref):
    if ref is None:
        return None
    if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", ref):
        raise BadInput("patient_ref must be a pseudonymous code of 4-64 letters, digits, '-' or '_'")
    return hashlib.sha256(ref.encode()).hexdigest()


# ---------- prediction ----------
def adapt(M, key, pts, now, bands):
    """Return (alpha per horizon, method, outcomes). Falls back to the fixed split-conformal margin if state is unavailable."""
    fixed = {h: ALPHA for h in HORIZONS}
    if not TABLE or key is None:
        return fixed, "split_conformal", {}
    try:
        for _ in range(3):
            state, rev = load_state(key, M.version); last = state["last"] and datetime.fromisoformat(state["last"])
            if last and now <= last:                       # repeated or late request: use the state, do not change it
                return {h: state["alpha"][str(h)] for h in HORIZONS}, "adaptive", {}
            seen = learn(state, pts, now); alpha = {h: state["alpha"][str(h)] for h in HORIZONS}
            if last is None or now - last >= timedelta(minutes=12):     # learn at the 15-minute pace of the study
                for h in HORIZONS:
                    q = M.qhat(h, alpha[h]); lo, hi = bands[h]
                    state["pending"][str(h)].append([(now + timedelta(minutes=h)).isoformat(), lo - q, hi + q])
                state["last"] = now.isoformat()
            if save_state(key, state, rev):
                return alpha, "adaptive", seen
        raise RuntimeError("state kept changing")
    except Exception as e:
        log.error("adaptive state unavailable: %s", type(e).__name__)
        return fixed, "split_conformal", None


def infer(readings, ref=None):
    key = check_ref(ref); M = model(); pts = parse(readings); now, g = to_slots(pts, M.lags); X = features(g, now)
    out = {"as_of": now.isoformat(), "current_mg_dl": float(g[0])}
    bands = {h: tuple(sorted(g[0] + float(M.m[f"q{a}_{h}"].predict(X)[0]) for a in ("05", "95"))) for h in HORIZONS}
    alpha, method, seen = adapt(M, key, pts, now, bands)
    for h in HORIZONS:
        (lo, hi), q = bands[h], M.qhat(h, alpha[h])
        mid = float(np.clip(g[0] + M.m[f"point_{h}"].predict(X)[0], 36, 510))
        out[f"forecast_{h}min"] = {"mg_dl": round(mid, 1), "mmol_l": round(mid/18, 1), "low_90": round(max(36, lo - q), 1), "high_90": round(min(510, hi + q), 1)}
    p = float(M.m["alert"].predict(X)[0])
    out["already_low"] = bool(g[0] < 70); out["low_within_30min"] = {"probability": round(p, 4), "alert": bool(g[0] < 70 or p > M.cfg["alert_threshold"])}
    out["interval_method"], out["model_version"] = method, M.version
    out["notice"] = "Research prototype. Not a medical device. Do not change treatment on this output alone."
    return out, alpha, seen


def emit(out, alpha, seen):
    """CloudWatch embedded metrics: interval coverage, drift (alpha), alert rate, state errors. No glucose values."""
    m = {"AlertRate": int(out["low_within_30min"]["alert"]), "StateErrors": int(seen is None)}
    if out["interval_method"] == "adaptive":
        m["Alpha30"] = alpha[30]
    for h, v in (seen or {}).items():
        if v:
            m[f"Coverage{h}"] = v
    print(json.dumps({"_aws": {"Timestamp": int(time.time()*1000), "CloudWatchMetrics": [{"Namespace": "GlucoseForecast", "Dimensions": [["Service"]],
                      "Metrics": [{"Name": k} for k in m]}]}, "Service": "forecast", "event": "prediction", "version": out["model_version"], **m}))


def reply(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def handler(event, context=None):
    try:
        body = event.get("body", event); body = json.loads(body) if isinstance(body, str) else body
        if not isinstance(body, dict) or not isinstance(body.get("readings"), list):
            raise BadInput("body must contain a 'readings' list")
        out, alpha, seen = infer(body["readings"], body.get("patient_ref"))
        emit(out, alpha, seen)
        return reply(200, out)
    except (BadInput, json.JSONDecodeError) as e:
        return reply(400, {"error": str(e)})
