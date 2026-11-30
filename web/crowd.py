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
# a canvas the browser animates; Python only fills in the numbers and the colors. One dot per trader on a 25 x 20
# grid, colored by what each is doing that day (the dashboard redesign, 29 Nov 2026); the price underneath, with
# the true value dotted. Hover a dot to meet that trader; "Jump to the crash" goes to a few days before the fall.
# Reduced motion (the visitor's setting): no playing, one still frame on the crash day.
CROWD_HTML = """<div class="crowd" id="crowd-box">
<canvas id="crowd-cv" class="crowd-dots" role="img"
  aria-label="__N__ simulated traders, colored by what each is doing, day by day through the model's biggest crash"></canvas>
<canvas id="crowd-px" class="crowd-line" aria-hidden="true"></canvas>
<div class="crowd-key"><span title="They buy when a stock looks cheap and sell when it looks too expensive (economists: value traders)."><i style="background:__FUND__"></i>Careful buyers <b id="crowd-f"></b></span>
<span title="Copycats buying because others are buying (economists: optimistic trend chasers)."><i style="background:__UP__"></i>Copycats buying <b id="crowd-o"></b></span>
<span title="Copycats selling because others are selling (economists: pessimistic trend chasers)."><i style="background:__DOWN__"></i>Copycats selling <b id="crowd-p"></b></span>
<span class="crowd-day">day <b id="crowd-d"></b></span>
<button type="button" id="crowd-jump">&#9889; Jump to the crash</button>
<button type="button" id="crowd-play">Pause</button></div>
<div class="crowd-tip" id="crowd-tip"></div></div>
<script>
(function () {
  const D = __DATA__, C = __COLORS__, N = __N__;
  const cv = document.getElementById("crowd-cv"), pc = document.getElementById("crowd-px"); if (!cv) return;
  const box = document.getElementById("crowd-box"), tip = document.getElementById("crowd-tip");
  const days = D.counts.length, COLS = 25, ROWS = 20;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // a fixed shuffled order, so traders change color one by one, not in blocks
  const order = [...Array(N).keys()]; let s = 7;
  for (let k = N - 1; k > 0; k--) { s = (s * 9301 + 49297) % 233280; const j = Math.floor(s / 233280 * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; }
  const kind = new Array(N).fill(0);
  let day = still ? D.crash : 0, playing = !still, last = 0;
  const lo = Math.min(...D.price), hi = Math.max(...D.price);
  function fit(c) { const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    c.width = r.width * d; c.height = r.height * d; const x = c.getContext("2d"); x.setTransform(d, 0, 0, d, 0, 0); return [x, r.width, r.height]; }
  function draw() {
    const n = D.counts[day];
    const [g, w, h] = fit(cv), cw = w / COLS, rh = h / ROWS;
    for (let k = 0; k < N; k++) { const id = order[k]; kind[id] = k < n[0] ? 0 : k < n[0] + n[1] ? 1 : 2;
      g.fillStyle = [C.fund, C.up, C.down][kind[id]]; g.beginPath();
      g.arc((id % COLS) * cw + cw / 2, Math.floor(id / COLS) * rh + rh / 2, Math.min(cw, rh) * 0.3, 0, 6.283); g.fill(); }
    const [p, pw, ph] = fit(pc), X = i => i / (days - 1) * pw, Y = v => ph - 4 - (v - lo) / ((hi - lo) || 1) * (ph - 8);
    p.strokeStyle = C.real; p.lineWidth = 1.6; p.beginPath();
    for (let i = 0; i <= day; i++) i ? p.lineTo(X(i), Y(D.price[i])) : p.moveTo(X(i), Y(D.price[i])); p.stroke();
    p.fillStyle = C.accent; p.beginPath(); p.arc(X(day), Y(D.price[day]), 3.5, 0, 6.283); p.fill();
    document.getElementById("crowd-f").textContent = n[0];
    document.getElementById("crowd-o").textContent = n[1];
    document.getElementById("crowd-p").textContent = n[2];
    document.getElementById("crowd-d").textContent = (D.first + day).toLocaleString();
  }
  const btn = document.getElementById("crowd-play");
  btn.textContent = playing ? "Pause" : "Play";
  btn.onclick = () => { playing = !playing; btn.textContent = playing ? "Pause" : "Play"; };
  document.getElementById("crowd-jump").onclick = () => {    // a few days before the biggest fall, then flash
    day = Math.max(0, D.crash - 12); draw(); box.classList.remove("flash"); void box.offsetWidth; box.classList.add("flash"); };
  cv.addEventListener("mousemove", e => { const r = cv.getBoundingClientRect();
    const id = Math.floor((e.clientY - r.top) / r.height * ROWS) * COLS + Math.floor((e.clientX - r.left) / r.width * COLS);
    if (id < 0 || id >= N) { tip.style.opacity = 0; return; }
    tip.textContent = "Trader #" + (id + 1) + " · " + ["careful buyer: buys when the price looks cheap", "copycat, buying with the crowd", "copycat, selling with the crowd"][kind[id]];
    tip.style.left = (e.clientX - box.getBoundingClientRect().left + 12) + "px"; tip.style.top = (e.clientY - box.getBoundingClientRect().top + 12) + "px"; tip.style.opacity = 1; });
  cv.addEventListener("mouseleave", () => tip.style.opacity = 0);
  // off the Story page the crowd is gone, so a later resize must not draw it (it threw "Cannot set properties of null")
  function onResize() { if (cv.isConnected) draw(); else window.removeEventListener("resize", onResize); }
  window.addEventListener("resize", onResize);
  draw();
  (function frame(t) {
    if (!cv.isConnected) return;                  // the page was redrawn: this copy stops
    if (playing && t - last > 90) { last = t; day = (day + 1) % days; draw(); }
    requestAnimationFrame(frame);
  })(0);
})();
</script>"""


def crowd_html(data):
    """The crowd picture's HTML and script, with the numbers and the site's colors filled in."""
    p = c.pal()
    colors = dict(fund=p["MIXC"]["fundamentalists"], up=p["UP"], down=p["DOWN"], card=p["CARD"],
                  grid=p["GRID"], muted=p["MUTED"], real=p["REAL"], accent=p["ACCENT"])
    return (CROWD_HTML.replace("__DATA__", json.dumps(data)).replace("__COLORS__", json.dumps(colors))
            .replace("__N__", str(CROWD_TRADERS)).replace("__FUND__", colors["fund"])
            .replace("__UP__", colors["up"]).replace("__DOWN__", colors["down"]))


CROWD_CSS = """<style>
.crowd {position: relative; border: 1px solid #1E1F24; border-radius: 14px; background: __CARD__; padding: 14px 14px 6px}
.crowd-dots {display: block; width: 100%; aspect-ratio: 25 / 13}
.crowd-line {display: block; width: 100%; height: 56px; margin-top: 8px}
.crowd-key {display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; padding: 8px 0; font-size: .8rem}
.crowd-key i {display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: -1px}
.crowd-day {margin-left: auto; color: __MUTED__}
#crowd-play, #crowd-jump {min-height: 30px; padding: 0 12px; font-size: .8rem; background: transparent; color: inherit;
  border: 1px solid #2C2E34; border-radius: 10px; cursor: pointer}
#crowd-play:hover {border-color: __ACCENT__; color: __ACCENT__}
#crowd-jump {color: __DOWN__; border-color: __DOWN__}
.crowd-tip {position: absolute; pointer-events: none; opacity: 0; transition: opacity .1s; background: #121216;
  border: 1px solid #2C2E34; border-radius: 8px; padding: 4px 8px; font-size: .78rem; white-space: nowrap; z-index: 5}
.crowd.flash {animation: flash .9s cubic-bezier(.2,.8,.2,1)}
@keyframes flash {0% {box-shadow: inset 0 0 0 2px __DOWN__, 0 0 30px rgba(217,102,109,.45)} 100% {box-shadow: none}}
</style>"""


def crowd(caption=True):
    """The crowd picture, with its caption unless caption is False (nothing if the history ran away in
    the warm-up). Drawn on the Start page and in the Story's step 3: one copy of the code for both."""
    data = crowd_data()
    if data is None:
        return
    p = c.pal()
    st.html(CROWD_CSS.replace("__CARD__", p["CARD"]).replace("__MUTED__", p["MUTED"])
            .replace("__ACCENT__", p["ACCENT"]).replace("__DOWN__", p["DOWN"]))
    st.html(crowd_html(data), unsafe_allow_javascript=True)
    if not caption:
        return
    n, k = data["counts"], data["crash"]
    st.caption(f"Each dot is one of the {CROWD_TRADERS} pretend traders, day by day around the biggest one-day fall. "
               f"Copycats follow the crowd's mood, so selling spreads: on the day of the fall, copycats buying go from "
               f"{n[k - 1][1]} to {n[k][1]} and copycats selling from {n[k - 1][2]} to {n[k][2]}. "
               f"Careful buyers, who buy when the price looks cheap, pull it back up.")
