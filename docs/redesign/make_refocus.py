"""Data for the refocus mock-up (docs/redesign/refocus.html): writes refocus.js next to it.
Adds what data.js lacks:
- daily moves (in sd) of the value-traders-only market, same seed and recipe as data.js, so the hero
  slider's 'copying off' stop shows a real run, not made-up noise;
- the calm/wild band for every chart: the typical size of a day's move (root-mean-square, in sd) over
  the surrounding BAND_DAYS trading days, computed from ALL days and then read off at the points the
  charts draw. (The drawn points keep the biggest days, so a band computed from them would be too wide.)
Checks that the rerun histories reproduce data.js's saved points exactly before writing anything."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from herding import explore as ex

BAND_DAYS = 125                                   # about half a year of trading days, centred on each day
HERE = Path(__file__).parent


def band(z, days=BAND_DAYS):
    """Centred moving root-mean-square of the daily moves z (in sd): the typical size of nearby moves."""
    z = np.asarray(z, float)
    c = np.concatenate([[0.0], np.cumsum(z * z)])
    j = np.arange(len(z)); a = np.maximum(0, j - days // 2); b = np.minimum(len(z), j + days // 2 + 1)
    return np.sqrt((c[b] - c[a]) / (b - a))


saved = json.loads((HERE / "data.js").read_text().split("=", 1)[1].strip().rstrip(";"))
p, burn = ex.fitted_settings()
nums = ex.web_numbers()
r = ex.log_returns(ex.saved_prices("S&P 500"))
days = len(r)
seed = int(nums["recipe"]["seeds"][0])
out = {"band_days": BAND_DAYS, "runs": {}}

# the S&P 500: data.js keeps dates; find each one's place among all days
zs = ex.moves_in_sd(r.values)
pos = {d: k for k, d in enumerate(str(x)[:10] for x in r.index[1:])} if len(zs) == len(r) - 1 else \
      {d: k for k, d in enumerate(str(x)[:10] for x in r.index)}
idx = [pos[d] for d in saved["bursts_spx"]["x"]]
assert np.allclose(zs[idx], saved["bursts_spx"]["y"]), "S&P points do not match data.js"
out["spx_band"] = band(zs)[idx].round(4).tolist()

# the herding runs at each slider stop, and the value-traders-only run
for a1 in (0.9, 1.0, round(float(p["a1"]), 2), 1.2, 1.4):
    m = ex.run_mixes(p, burn, a1, p["a2"], p["v1"], days, seed)
    zh = ex.moves_in_sd(m["herding"][0])
    s = saved["runs"][str(a1)]
    assert np.allclose(zh[s["burst_x"]], s["burst_y"]), f"run {a1} does not match data.js"
    out["runs"][str(a1)] = band(zh)[s["burst_x"]].round(4).tolist()
    fund = m["fundamentalists"][0]
z = ex.moves_in_sd(fund)
i = ex.thin_indices(np.asarray(z, float), 1200)
sm = ex.summary(fund)
out["fund"] = {"burst_x": [int(j) for j in i], "burst_y": [float(z[j]) for j in i], "band": band(z)[i].round(4).tolist(),
               "big": sm["big_days"], "kurt": sm["kurtosis"], "worst": float(np.min(z))}
# the replay: each slider stop's biggest one-day fall, the same window recipe as data.js's crash
def crash(mix, a1):
    mm = ex.model_market(p, burn, mix, a1, p["a2"], p["v1"], days, seed)
    a, b = ex.zoom_window(mm["r"], "crash")
    return {"day": list(range(a, b + 1)), "price": mm["price"][a:b + 1].round(4).tolist(),
            "value": mm["value"][a:b + 1].round(4).tolist(), "z": mm["z"][a:b + 1].round(4).tolist(),
            "mood": mm["x"][a:b + 1].round(4).tolist()}
out["crash"] = {"off": crash("fundamentalists", float(p["a1"]))}
for a1 in (0.9, 1.0, round(float(p["a1"]), 2), 1.2, 1.4):
    out["crash"][str(a1)] = crash("herding", a1 if a1 != round(float(p["a1"]), 2) else float(p["a1"]))
best = out["crash"][str(round(float(p["a1"]), 2))]
c = saved["crash"]
assert best["day"] == c["day"] and np.allclose(best["price"], c["price"], atol=1e-3) and \
    np.allclose(np.array(best["z"]) * np.array(best["mood"]), c["crowd"], atol=1e-3), "best-fit crash does not match data.js"
for k, v in out["crash"].items():
    pr = np.array(v["price"]); lo = int(pr.argmin()); pk = int(np.argmax(pr[:lo + 1]))
    print(f"replay {k:<5} days {v['day'][0]}-{v['day'][-1]}: fall {100 * (1 - pr[lo] / pr[pk]):.1f}% in {lo - pk} days, "
          f"trend chasers up to {100 * max(v['z']):.0f}%")
(HERE / "refocus.js").write_text("window.REFOCUS = " + json.dumps(out) + ";\n")
for name, b in [("S&P 500", out["spx_band"]), ("copying off", out["fund"]["band"])] + [(f"herding {k}", v) for k, v in out["runs"].items()]:
    print(f"{name:<14} typical day nearby: median {np.median(b):.2f} sd, range {min(b):.2f}-{max(b):.2f} sd")
