// Runs the LightGBM model files of serving/model in the browser. Same steps as infer() in serving/app.py,
// with the fixed (split conformal) 90% range. demo/check.py compares the two.
const HORIZONS = [30, 60];

function parseModel(text) {
  const trees = [];
  for (const block of text.split("\nTree=").slice(1)) {
    const f = {};
    for (const line of block.split("\n")) { const i = line.indexOf("="); if (i > 0 && !(line.slice(0, i) in f)) f[line.slice(0, i)] = line.slice(i + 1); }
    const nums = k => Float64Array.from((f[k] || "").split(" ").filter(Boolean), Number);
    trees.push({ feature: nums("split_feature"), threshold: nums("threshold"), left: nums("left_child"), right: nums("right_child"), leaf: nums("leaf_value") });
  }
  return trees;
}

function predict(trees, x) {
  let sum = 0;
  for (const t of trees) {
    let n = t.feature.length ? 0 : -1;
    while (n >= 0) n = x[t.feature[n]] <= t.threshold[n] ? t.left[n] : t.right[n];
    sum += t.leaf[~n];
  }
  return sum;
}

function features(g, hour) {                              // g: newest reading first, 15 minutes apart
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length, sd = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
  const h = g.slice(0, 5), w = 2 * Math.PI * hour / 24;
  return [...g, g[0]-g[1], g[0]-g[2], g[0]-g[4], (g[0]-g[1]) - (g[1]-g[2]), mean(h), sd(h), mean(g), sd(g), Math.min(...g), Math.max(...g), Math.sin(w), Math.cos(w)];
}

async function loadModel(readText) {
  const cfg = JSON.parse(await readText("config.json"));
  const texts = await Promise.all(cfg.models.map(k => readText(k + ".txt")));
  return { cfg, trees: Object.fromEntries(cfg.models.map((k, i) => [k, parseModel(texts[i])])) };
}

function forecast({ cfg, trees }, readings, hour) {       // readings: oldest first
  const g = [...readings].reverse(), x = features(g, hour), r1 = v => Math.round(v * 10) / 10, out = { current_mg_dl: g[0] };
  for (const h of HORIZONS) {
    const [lo, hi] = ["q05", "q95"].map(q => g[0] + predict(trees[`${q}_${h}`], x)).sort((a, b) => a - b), q = cfg.qhat[h];
    const mid = Math.min(510, Math.max(36, g[0] + predict(trees[`point_${h}`], x)));
    out[`forecast_${h}min`] = { mg_dl: r1(mid), mmol_l: r1(mid / 18), low_90: r1(Math.max(36, lo - q)), high_90: r1(Math.min(510, hi + q)) };
  }
  const p = 1 / (1 + Math.exp(-predict(trees.alert, x)));
  out.already_low = g[0] < 70;
  out.low_within_30min = { probability: Math.round(p * 1e4) / 1e4, alert: g[0] < 70 || p > cfg.alert_threshold };
  out.interval_method = "split_conformal"; out.model_version = cfg.version;
  out.notice = "Research prototype. Not a medical device. Do not change treatment on this output alone.";
  return out;
}

if (typeof module !== "undefined") module.exports = { loadModel, forecast };
