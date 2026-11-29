"""The crowd picture: the model's 500 traders, day by day, through its biggest crash. Shared by the
Start page and the Story (step 3), so both draw it from one copy of the code."""
import json

import numpy as np
import streamlit as st

from herding import explore as ex
from web import common as c

CROWD_TRADERS = 500


def crowd_data():
    """The crowd picture's numbers: the default simulated history (the S&P fit, the figures' first
    seed) around its biggest one-day fall. Per day: (value traders, optimists, pessimists) out of 500
    (explore.crowd_counts), the price, and the day number. None if that history ran away in the warm-up."""
    run = c.default_run()
    mm = c.model_market("herding", run["a1"], run["a2"], run["v1"], run["days"], run["seed"])
    if mm is None:
        return None
    a, b = ex.zoom_window(mm["r"], "crash")
    counts = ex.crowd_counts(mm["z"][a:b + 1], mm["x"][a:b + 1], CROWD_TRADERS)
    price = mm["price"][a:b + 1]
    return dict(counts=counts.tolist(), price=[round(float(v), 4) for v in price], first=int(a),
                crash=int(np.argmin(mm["r"][a:b])) + 1)       # the day the biggest fall ends, in the window


# a canvas the browser animates; Python only fills in the numbers and the colors. One trader per dot,
# grouped by what each is doing that day; the price line underneath, with a marker on the day shown.
# Reduced motion (the visitor's setting): no playing, one still frame on the crash day.
CROWD_HTML = """<div class="crowd" id="crowd-box">
<canvas id="crowd-cv" width="640" height="400" role="img"
  aria-label="__N__ simulated traders, colored by what each is doing, day by day through the model's biggest crash"></canvas>
<div class="crowd-key"><span><i style="background:__FUND__"></i>Value traders <b id="crowd-f"></b></span>
<span><i style="background:__CHART__"></i>Optimists (buy) <b id="crowd-o"></b></span>
<span><i style="border:2px solid __CHART__"></i>Pessimists (sell) <b id="crowd-p"></b></span>
<span class="crowd-day">simulated day <b id="crowd-d"></b></span>
<button type="button" id="crowd-jump">&#9889; Jump to the crash</button>
<button type="button" id="crowd-play">Pause</button></div></div>
<script>
(function () {
  const D = __DATA__, C = __COLORS__, N = __N__;
  const cv = document.getElementById("crowd-cv"); if (!cv) return;
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, days = D.counts.length;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ZONES = [{x: 12, label: "VALUE TRADERS", col: C.fund, ring: false},
                 {x: 222, label: "OPTIMISTS: BUY", col: C.chart, ring: false},
                 {x: 432, label: "PESSIMISTS: SELL", col: C.chart, ring: true}];
  const COLS = 20, GAP = 9.6, TOP = 46;
  const dots = []; for (let i = 0; i < N; i++) dots.push({g: 0, x: 0, y: 0, tx: 0, ty: 0});
  function regroup(target) {                      // move only as many traders as the counts changed by
    const have = [0, 1, 2].map(g => dots.filter(d => d.g === g));
    for (let g = 0; g < 3; g++) while (have[g].length > target[g]) {
      const to = [0, 1, 2].find(h => have[h].length < target[h]);
      const d = have[g].splice(have[g].length - 1, 1)[0]; d.g = to; have[to].push(d);
    }
    for (let g = 0; g < 3; g++) have[g].forEach((d, i) => {
      d.tx = ZONES[g].x + 8 + (i % COLS) * GAP; d.ty = TOP + Math.floor(i / COLS) * GAP; });
  }
  let day = still ? D.crash : 0, playing = !still, last = 0;
  dots.forEach((d, i) => { const c0 = D.counts[day]; d.g = i < c0[0] ? 0 : i < c0[0] + c0[1] ? 1 : 2; });
  regroup(D.counts[day]); dots.forEach(d => { d.x = d.tx; d.y = d.ty; });
  const lo = Math.min(...D.price), hi = Math.max(...D.price);
  const sx = i => 14 + i / (days - 1) * (W - 28), sy = v => H - 14 - (v - lo) / ((hi - lo) || 1) * 64;
  const btn = document.getElementById("crowd-play");
  btn.textContent = playing ? "Pause" : "Play";
  btn.onclick = () => { playing = !playing; btn.textContent = playing ? "Pause" : "Play"; };
  const box = document.getElementById("crowd-box");
  document.getElementById("crowd-jump").onclick = () => {    // a few days before the biggest fall, then flash
    day = Math.max(0, D.crash - 12); regroup(D.counts[day]);
    box.classList.remove("flash"); void box.offsetWidth; box.classList.add("flash"); };
  function frame(t) {
    if (!cv.isConnected) return;                  // the page was redrawn: this copy stops
    if (playing && t - last > 90) { last = t; day = (day + 1) % days; regroup(D.counts[day]); }
    ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H);
    ctx.font = "600 12px 'JetBrains Mono', monospace";
    ZONES.forEach(z => { ctx.fillStyle = z.col; ctx.fillText(z.label, z.x + 6, 28);
      ctx.strokeStyle = C.grid; ctx.strokeRect(z.x, 36, 200, 250); });
    const k = still ? 1 : 0.25;
    dots.forEach(d => { d.x += (d.tx - d.x) * k; d.y += (d.ty - d.y) * k; const z = ZONES[d.g];
      ctx.beginPath(); ctx.arc(d.x, d.y, 3.3, 0, 6.283);
      if (z.ring) { ctx.strokeStyle = z.col; ctx.lineWidth = 1.4; ctx.stroke(); ctx.lineWidth = 1; }
      else { ctx.fillStyle = z.col; ctx.fill(); } });
    ctx.fillStyle = C.muted; ctx.fillText("PRICE", 14, H - 84);
    ctx.strokeStyle = C.real; ctx.lineWidth = 1.8; ctx.beginPath();
    D.price.forEach((v, i) => i ? ctx.lineTo(sx(i), sy(v)) : ctx.moveTo(sx(i), sy(v))); ctx.stroke();
    ctx.lineWidth = 1; ctx.strokeStyle = C.accent; ctx.beginPath();
    ctx.moveTo(sx(day), H - 80); ctx.lineTo(sx(day), H - 6); ctx.stroke();
    ctx.fillStyle = C.accent; ctx.beginPath(); ctx.arc(sx(day), sy(D.price[day]), 4, 0, 6.283); ctx.fill();
    const n = D.counts[day];
    document.getElementById("crowd-f").textContent = n[0];
    document.getElementById("crowd-o").textContent = n[1];
    document.getElementById("crowd-p").textContent = n[2];
    document.getElementById("crowd-d").textContent = (D.first + day).toLocaleString();
    if (playing || !still) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
</script>"""


def crowd_html(data):
    """The crowd picture's HTML and script, with the numbers and the site's colors filled in."""
    p = c.pal()
    colors = dict(fund=p["MIXC"]["fundamentalists"], chart=p["MIXC"]["chartists"], card=p["CARD"],
                  grid=p["GRID"], muted=p["MUTED"], real=p["REAL"], accent=p["ACCENT"])
    return (CROWD_HTML.replace("__DATA__", json.dumps(data)).replace("__COLORS__", json.dumps(colors))
            .replace("__N__", str(CROWD_TRADERS)).replace("__FUND__", colors["fund"])
            .replace("__CHART__", colors["chart"]))


CROWD_CSS = """<style>
.crowd {border: 1px solid __LINE__; background: __CARD__}
.crowd canvas {display: block; width: 100%; height: auto}
.crowd-key {display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; padding: 8px 12px;
  border-top: 1px solid __LINE__; font-size: .8rem}
.crowd-key i {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px;
  vertical-align: -1px; box-sizing: border-box}
.crowd-day {margin-left: auto; color: __MUTED__}
#crowd-play {min-height: 30px; padding: 0 12px; font-size: .8rem; background: transparent; color: inherit;
  border: 1px solid __LINE__; border-radius: 2px; cursor: pointer}
#crowd-play:hover {border-color: __ACCENT__; color: __ACCENT__}
#crowd-jump {min-height: 30px; padding: 0 12px; font-size: .8rem; background: transparent; color: #FF7A6B;
  border: 1px solid #FF7A6B; border-radius: 2px; cursor: pointer}
.crowd.flash {animation: flash .9s cubic-bezier(.2,.8,.2,1)}
@keyframes flash {0% {box-shadow: inset 0 0 0 2px #FF7A6B, 0 0 30px rgba(255,122,107,.5)} 100% {box-shadow: none}}
</style>"""


def crowd(caption=True):
    """The crowd picture, with its caption unless caption is False (nothing if the history ran away in
    the warm-up). Drawn on the Start page and in the Story's step 3: one copy of the code for both."""
    data = crowd_data()
    if data is None:
        return
    p = c.pal()
    st.html(CROWD_CSS.replace("__LINE__", p["LINE"]).replace("__CARD__", p["CARD"])
            .replace("__MUTED__", p["MUTED"]).replace("__ACCENT__", p["ACCENT"]))
    st.html(crowd_html(data), unsafe_allow_javascript=True)
    if not caption:
        return
    n, k = data["counts"], data["crash"]
    st.caption(f"The model's {CROWD_TRADERS} traders, day by day, around its biggest one-day fall. Each dot is "
               f"one trader. Trend chasers copy each other's mood, so pessimism spreads: on the day of the fall, "
               f"optimists go from {n[k - 1][1]} to {n[k][1]} and pessimists from {n[k - 1][2]} to {n[k][2]}. "
               f"Value traders, who buy below the true value, pull the price back up.")
