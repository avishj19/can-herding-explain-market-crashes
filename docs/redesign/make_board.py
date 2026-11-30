"""Writes board.js for terminal.html: last close, day change and last 60 closes of every saved market,
plus the documented biggest days (data/big_days_events.csv) for the headline strip. Real data only."""
import csv, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
MARKETS = [("S&P 500", "sp500_daily.csv", "INDEX"), ("NASDAQ-100", "nasdaq100_daily.csv", "INDEX"),
           ("DOW JONES", "dow_jones_daily_from_1896.csv", "INDEX"),
           ("MSFT", "stocks/MSFT.csv", "STOCK"), ("DIS", "stocks/DIS.csv", "STOCK"), ("HD", "stocks/HD.csv", "STOCK"),
           ("NKE", "stocks/NKE.csv", "STOCK"), ("HON", "stocks/HON.csv", "STOCK"),
           ("GOLD", "commodities/gold.csv", "COMMODITY"), ("BRENT OIL", "commodities/oil_brent.csv", "COMMODITY"),
           ("COPPER", "commodities/copper.csv", "COMMODITY")]
board = []
for name, f, kind in MARKETS:
    rows = [r for r in csv.DictReader(open(ROOT / "data" / f)) if r["Close"] not in ("", ".")]
    c = [float(r["Close"]) for r in rows[-60:]]
    board.append({"name": name, "kind": kind, "last": c[-1], "chg": c[-1] / c[-2] - 1, "spark": c, "date": rows[-1]["Date"]})
news = [{"date": r["date"], "move": float(r["move_percent"]), "event": r["event"]}
        for r in csv.DictReader(open(ROOT / "data" / "big_days_events.csv")) if r["event"]]
(pathlib.Path(__file__).parent / "board.js").write_text("window.BOARD = " + json.dumps({"board": board, "news": news}) + ";\n")
print(len(board), "markets,", len(news), "headlines")

# --- the Checks page's numbers, from the same saved file and functions as the real site ---
import sys
sys.path.insert(0, str(ROOT))
import math
from herding import explore as ex, market_data
nums = json.loads((ROOT / "web" / "numbers.json").read_text())
spx_r = market_data.spx_returns().values
fix = lambda v: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
crash = [{k: fix(v) for k, v in r.items()} for r in ex.crash_table(nums, spx_r)]
checks = {"seeds": nums["recipe"]["seeds"],
          "fund_kurt": nums["checks"]["fundamentalists"]["kurtosis"],
          "herd_tail": nums["checks"]["herding"]["tail"],
          "herd_memory": nums["checks"]["herding"]["memory"],
          "herd_worst": nums["checks"]["herding"]["worst"],
          "crash": crash,
          "spx_worst": float(ex.moves_in_sd(spx_r).min())}   # Black Monday, in sd (negative)
p = pathlib.Path(__file__).parent / "board.js"
p.write_text(p.read_text() + "window.CHECKS = " + json.dumps(checks) + ";\n")
print("checks:", len(checks["seeds"]), "histories,", len(crash), "crash sizes")

# --- the Sources page's timeline: first and last date of every saved data file ---
spans = []
for label, f, src in [("S&P 500 (from 1950)", "sp500_daily.csv", "Yahoo Finance"), ("S&P 500 (from 1928)", "sp500_daily_from_1928.csv", "Yahoo Finance"),
                      ("Nasdaq-100", "nasdaq100_daily.csv", "Yahoo Finance"), ("Dow Jones", "dow_jones_daily_from_1896.csv", "MeasuringWorth"),
                      ("5 stocks (MSFT, DIS, HD, NKE, HON)", "stocks/MSFT.csv", "Yahoo Finance"),
                      ("Brent oil", "commodities/oil_brent.csv", "FRED"), ("Gold", "commodities/gold.csv", "Yahoo Finance"),
                      ("Copper", "commodities/copper.csv", "Yahoo Finance")]:
    rows = [r for r in csv.DictReader(open(ROOT / "data" / f)) if r["Close"] not in ("", ".")]
    spans.append({"label": label, "source": src, "start": rows[0]["Date"], "end": rows[-1]["Date"], "days": len(rows)})
p.write_text(p.read_text() + "window.SPANS = " + json.dumps(spans) + ";\n")
print("spans:", [(s["label"], s["start"]) for s in spans])
