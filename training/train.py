"""Retraining job (Part A of the framework, LightGBM only). Runs in SageMaker or locally:

  python train.py --data <3_Glucose-ML-collection folder> --out <folder> [--version X] [--evaluate <model folder>]

It repeats the notebook: clean -> interpolation audit -> 15-minute grid -> participant split -> train -> calibrate
-> UK external test. The result is only a CANDIDATE. registry.py must approve it before the API uses it.
"""
import argparse, glob, hashlib, json, os, shutil, time
import numpy as np, pandas as pd, lightgbm as lgb

SEED, LAGS, ALPHA, CAP = 42, 9, .10, 2500
DEV = ["AZT1D", "HUPA-UCM", "PhysioCGM", "ShanghaiT1DM", "ShanghaiT2DM"]
UK = ["Bris-T1D_Open", "T1D-UOM"]                          # never trained on
SEQ = [f"g_{15*k}" for k in range(LAGS)]
FEATS = SEQ + ["d15","d30","d60","accel","mean_60","sd_60","mean_120","sd_120","min_120","max_120","hour_sin","hour_cos"]
FILES = ["point_30", "point_60", "q05_30", "q95_30", "q05_60", "q95_60", "alert"]
GATE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate.json")))


# ---------- data (from the notebook, sections 1-3) ----------
def load_person(path):
    x = pd.read_csv(path); x.columns = ["t", "g"]
    x["t"] = pd.to_datetime(x["t"], errors="coerce"); x["g"] = pd.to_numeric(x["g"], errors="coerce")
    x = x.dropna(); x = x[(x.g >= 36) & (x.g <= 510)]
    x = x.groupby("t", as_index=False).g.median().sort_values("t").reset_index(drop=True)
    near = x.t.diff().dt.total_seconds().div(60) < 4.2; day = x.t.dt.date
    clash = (near & (x.g.diff().abs() > 40)).groupby(day).sum()
    return x[~day.isin(clash[clash >= 5].index)].reset_index(drop=True)


def genuine(x):
    """Mask of readings that were not created by linear interpolation, checked in blocks of one day."""
    g = x.g.values; n = len(g); keep = np.ones(n, bool)
    step = x.t.diff().dt.total_seconds().div(60).median()
    if n < 300 or abs(step - 5) > 0.1: return keep
    lin = np.zeros(n); lin[1:-1] = np.abs(g[:-2] + g[2:] - 2*g[1:-1]) < 0.35
    pos = (x.t.astype("datetime64[ns]").astype("int64") // (5*60*10**9)).values % 3
    block = np.arange(n) // 288
    for b in np.unique(block):
        i = block == b
        f = np.array([lin[i & (pos == p)].mean() if (i & (pos == p)).any() else 0 for p in range(3)])
        if np.sort(f)[1:].min() > 0.80 and f.min() < 0.70: keep[i & (pos != f.argmin())] = False
    return keep


def windows(x):
    s = x.groupby(x.t.dt.ceil("15min")).g.last()
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="15min"))
    v = s.values.astype("float32"); n = len(v)
    if n < LAGS + 4: return None
    f = s.ffill(limit=1).values.astype("float32"); idx = np.arange(LAGS - 1, n - 4)
    L = np.stack([f[idx - k] for k in range(LAGS)], 1); L[:, 0] = v[idx]
    y15, y30, y60 = v[idx+1], v[idx+2], v[idx+4]
    ok = np.isfinite(L).all(1) & np.isfinite(y30) & np.isfinite(y60)
    d = pd.DataFrame(L, columns=SEQ); d["y30"], d["y60"] = y30, y60
    d["low30"] = ((np.fmin(y15, y30) < 70) & (L[:, 0] >= 70)).astype(int); d["t"] = s.index[idx]
    return d[ok]


def add_features(d):
    g = d[SEQ].values
    d["d15"], d["d30"], d["d60"] = g[:,0]-g[:,1], g[:,0]-g[:,2], g[:,0]-g[:,4]
    d["accel"] = (g[:,0]-g[:,1]) - (g[:,1]-g[:,2])
    d["mean_60"], d["sd_60"] = g[:,:5].mean(1), g[:,:5].std(1)
    d["mean_120"], d["sd_120"] = g.mean(1), g.std(1)
    d["min_120"], d["max_120"] = g.min(1), g.max(1)
    h = d.t.dt.hour + d.t.dt.minute/60
    d["hour_sin"], d["hour_cos"] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    return d


def load_data(base):
    W = []
    for c in DEV + UK:
        paths = sorted(glob.glob(f"{base}/{c}/{c}-extracted-glucose-files/*.csv"))
        if not paths: raise SystemExit(f"no files for cohort {c} in {base}")
        for f in paths:
            x = load_person(f); d = windows(x[genuine(x)].reset_index(drop=True))
            if d is not None and len(d): W.append(d.assign(cohort=c, person=f"{c}|{os.path.basename(f)[:-4]}"))
    W = add_features(pd.concat(W, ignore_index=True)); rng = np.random.RandomState(SEED); role = {}
    for c in DEV:
        ids = np.array(sorted(W[W.cohort == c].person.unique())); rng.shuffle(ids); n = len(ids)
        nte, ncal = max(1, round(.15*n)), max(1, round(.15*n))
        for i, p in enumerate(ids): role[p] = "test" if i < nte else "calib" if i < nte+ncal else "train"
    W["role"] = W.person.map(role).fillna("uk")
    cap = lambda d: d.sample(frac=1, random_state=SEED).groupby("person").head(CAP).sort_values(["person", "t"]).reset_index(drop=True)
    return cap(W[W.role == "train"]), cap(W[W.role == "calib"]), W[W.role == "uk"].reset_index(drop=True)


# ---------- model ----------
def fit_all(tr):
    tree = dict(n_estimators=600, learning_rate=.03, subsample=.8, random_state=SEED, n_jobs=-1, num_leaves=31, min_child_samples=200,
                colsample_bytree=.7, subsample_freq=1, verbose=-1)
    B = {}
    for h in (30, 60):
        z = tr[f"y{h}"] - tr.g_0
        B[f"point_{h}"] = lgb.LGBMRegressor(reg_lambda=5, **tree).fit(tr[FEATS], z).booster_
        for a, k in ((.05, "q05"), (.95, "q95")):
            B[f"{k}_{h}"] = lgb.LGBMRegressor(objective="quantile", alpha=a, **tree).fit(tr[FEATS], z).booster_
    s = tr[tr.g_0 >= 70].reset_index(drop=True)
    B["alert"] = lgb.LGBMClassifier(reg_lambda=5, **tree).fit(s[FEATS], s.low30).booster_
    return B


def band(B, d, h):
    lo, hi = (d.g_0.values + B[f"{k}_{h}"].predict(d[FEATS]) for k in ("q05", "q95")); return np.minimum(lo, hi), np.maximum(lo, hi)


def qhat(s, a): return s[min(len(s) - 1, max(0, int(np.ceil((len(s) + 1)*(1 - a))) - 1))]


def calibrate(B, cal):
    S = {}
    for h in (30, 60):
        lo, hi = band(B, cal, h); y = cal[f"y{h}"].values; S[h] = np.sort(np.maximum(lo - y, y - hi))
    c = cal[(cal.g_0 >= 70) & (cal.low30 == 1)]
    return S, float(np.quantile(B["alert"].predict(c[FEATS]), .20))


def aci(d, lo, hi, s, h, gamma=.01):
    """Adaptive conformal inference per patient; an outcome is used only after its horizon has passed."""
    y = d[f"y{h}"].values; cov, A = np.empty(len(d)), np.empty(len(d)); step = h*60*10**9
    for _, i in d.groupby("person").indices.items():
        i = i[np.argsort(d.t.values[i])]; t = d.t.values[i].astype("datetime64[ns]").astype("int64"); a = ALPHA; j = 0; miss = np.empty(len(i))
        for k in range(len(i)):
            while j < k and t[j] + step <= t[k]: a = min(.5, max(.001, a + gamma*(ALPHA - miss[j]))); j += 1
            q = qhat(s, a); cov[i[k]] = lo[i[k]] - q <= y[i[k]] <= hi[i[k]] + q; miss[k] = 1 - cov[i[k]]; A[i[k]] = a
    return cov, A


def evaluate(B, S, thr, uk):
    """UK external test: the numbers used by the release gate."""
    M = {}; mean_rmse = lambda e: float(np.sqrt((pd.Series(e)**2).groupby(uk.person.values).mean()).mean())
    for h in (30, 60):
        y = uk[f"y{h}"].values; p = np.clip(uk.g_0.values + B[f"point_{h}"].predict(uk[FEATS]), 36, 510)
        M[f"rmse_{h}"], M[f"persistence_rmse_{h}"] = mean_rmse(p - y), mean_rmse(uk.g_0.values - y)
        lo, hi = band(B, uk, h); q = qhat(S[h], ALPHA); M[f"split_coverage_{h}"] = float(((y >= lo - q) & (y <= hi + q)).mean()*100)
        cov, A = aci(uk, lo, hi, S[h], h); M[f"adaptive_coverage_{h}"] = float(cov.mean()*100)
        M[f"worst_patient_coverage_{h}"] = float(pd.Series(cov).groupby(uk.person.values).mean().min()*100)
        M[f"mean_alpha_{h}"] = float(A.mean())
    d = uk[uk.g_0 >= 70].reset_index(drop=True); d = d.assign(a=B["alert"].predict(d[FEATS]) > thr).sort_values(["person", "t"])
    M["alert_window_recall"] = float(d.a[d.low30 == 1].mean()*100)
    new = (d.low30 == 1) & ~((d.groupby("person").low30.shift() == 1) & (d.groupby("person").t.diff() == pd.Timedelta("15min")))
    M["alert_episode_recall"] = float(d[d.low30 == 1].groupby(new.cumsum()[d.low30 == 1]).a.max().mean()*100)
    M["uk_participants"], M["uk_windows"] = int(uk.person.nunique()), len(uk)
    return M


def gate(M):
    checks = {f"{k} >= {v}": M[k] >= v for k, v in GATE["min"].items()}
    checks.update({f"{k} <= {v}": M[k] <= v for k, v in GATE["max"].items()})
    checks["rmse_30 beats persistence"] = M["rmse_30"] < M["persistence_rmse_30"]
    return {"passed": all(checks.values()), "checks": checks}


def write_manifest(out, version):
    sha = lambda f: hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest()
    names = [f"{k}.txt" for k in FILES] + ["config.json", "calibration.npz", "metrics.json"]
    json.dump({"version": version, "files": {f: sha(f) for f in names}}, open(f"{out}/manifest.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); env = os.environ.get
    ap.add_argument("--data", default="/opt/ml/input/data/training"); ap.add_argument("--out", default="/opt/ml/model")
    ap.add_argument("--version", default=env("MODEL_VERSION") or time.strftime("r%Y%m%d-%H%M%S")); ap.add_argument("--evaluate", help="score existing model files instead of training")
    a, _ = ap.parse_known_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    tr, cal, uk = load_data(a.data); print(f"windows: train {len(tr)}, calibration {len(cal)}, UK {len(uk)} ({time.time()-t0:.0f}s)", flush=True)
    if a.evaluate:
        cfg = json.load(open(f"{a.evaluate}/config.json")); a.version = cfg["version"]
        B = {k: lgb.Booster(model_file=f"{a.evaluate}/{k}.txt") for k in FILES}; S, thr = calibrate(B, cal)
        for h in (30, 60): assert np.isclose(qhat(S[h], ALPHA), cfg["qhat"][str(h)], rtol=1e-6), f"calibration scores do not reproduce qhat {h}"
        assert np.isclose(thr, cfg["alert_threshold"], rtol=1e-6), "alert threshold not reproduced"
        print("calibration scores reproduce config.json exactly", flush=True); thr = cfg["alert_threshold"]
        for f in [f"{k}.txt" for k in FILES] + ["config.json"]:
            if os.path.abspath(a.evaluate) != os.path.abspath(a.out): shutil.copy(f"{a.evaluate}/{f}", a.out)
    else:
        B = fit_all(tr); print(f"trained ({time.time()-t0:.0f}s)", flush=True); S, thr = calibrate(B, cal)
        for k in FILES: B[k].save_model(f"{a.out}/{k}.txt")
        json.dump(dict(version=a.version, lags=LAGS, features=FEATS, models=FILES, qhat={str(h): float(qhat(S[h], ALPHA)) for h in (30, 60)},
                       alert_threshold=thr), open(f"{a.out}/config.json", "w"), indent=1)
    np.savez_compressed(f"{a.out}/calibration.npz", s30=S[30], s60=S[60])
    M = evaluate(B, S, thr, uk); M["gate"] = gate(M); json.dump(M, open(f"{a.out}/metrics.json", "w"), indent=1); write_manifest(a.out, a.version)
    print(json.dumps(M, indent=1)); print(f"UK external test passed: {M['gate']['passed']} ({time.time()-t0:.0f}s)")
    if env("MODEL_BUCKET"):
        import boto3
        s3 = boto3.client("s3")
        for f in [*json.load(open(f"{a.out}/manifest.json"))["files"], "manifest.json"]:
            s3.upload_file(f"{a.out}/{f}", env("MODEL_BUCKET"), f"candidates/{a.version}/{f}")
        print("uploaded candidate", a.version)


if __name__ == "__main__":
    main()
