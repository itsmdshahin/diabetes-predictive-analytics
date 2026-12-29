"""Checks that demo/model.js gives the same answers as serving/app.py on 500 random made-up requests (needs Node.js)."""
import json, os, random, subprocess, sys
from datetime import datetime, timedelta
HERE = os.path.dirname(os.path.abspath(__file__)); [os.environ.pop(k, None) for k in ("MODEL_BUCKET", "STATE_TABLE")]
sys.path.insert(0, os.path.join(HERE, "..", "serving"))
import app

random.seed(1); cases, want = [], []
for i in range(500):
    g = [random.uniform(60, 300)]
    for _ in range(8): g.append(min(500, max(40, g[-1] + random.gauss(0, 14))))
    g = [round(v, random.choice([0, 1])) for v in g]; end = datetime(2026, 1, 1) + timedelta(minutes=random.randrange(1440))
    want.append(app.infer([{"t": (end - timedelta(minutes=15*(8 - k))).isoformat(), "mg_dl": v} for k, v in enumerate(g)])[0])
    cases.append([g, end.hour + end.minute/60])
js = """const m=require(process.argv[1]),fs=require('fs'),d=process.argv[2];m.loadModel(async n=>fs.readFileSync(d+'/'+n,'utf8')).then(M=>
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(c=>m.forecast(M,...c)))))"""
r = subprocess.run(["node", "-e", js, os.path.join(HERE, "model.js"), os.path.join(HERE, "..", "serving", "model")], input=json.dumps(cases), capture_output=True, text=True, check=True)
worst = 0
for a, b in zip(json.loads(r.stdout), want, strict=True):
    b.pop("as_of"); assert a.keys() == b.keys()
    for k in a:
        if not isinstance(a[k], dict): assert a[k] == b[k], (k, a, b); continue
        for f in a[k]:
            if f == "alert": assert a[k][f] == b[k][f]
            else: d = abs(a[k][f] - b[k][f]); worst = max(worst, d); assert d <= (.00011 if f == "probability" else .1001), (k, f, a, b)
print(f"PASS 500 requests, {sum(b['low_within_30min']['alert'] for b in want)} alerts identical, largest difference {worst:.4f} (rounding)")
