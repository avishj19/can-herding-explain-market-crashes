"""The Start page's top section: explore.start_hero and its helpers (calm_wild_band, hero_label, hero_news,
hero_numbers) and web/hero.json made by scripts/web_numbers.py --hero.
Spec in one line: the saved numbers are the model's and the S&P 500's own daily moves, thinned, with a band."""
import json
import math

import numpy as np
import pytest

from conftest import ROOT
from herding import explore as ex

P, BURN = ex.fitted_settings()


@pytest.fixture(scope="module")
def hero():
    return ex.start_hero()


def _cases():
    return [(s, ex.hero_label(s, P)) for s in ex.HERO_STOPS]


# ------------------------------------------------------------------ calm_wild_band

# Spec: root-mean-square of the days within half a window either side, cut short at the ends.
def test_band_constant_series_is_constant():
    assert ex.calm_wild_band(np.full(40, 3.0), 7) == pytest.approx(np.full(40, 3.0))


def test_band_by_hand_on_small_array():
    z = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # window 3: day i uses days i-1..i+1; the ends use only 2 days
    want = [math.sqrt((1 + 4) / 2), math.sqrt((1 + 4 + 9) / 3), math.sqrt((4 + 9 + 16) / 3),
            math.sqrt((9 + 16 + 25) / 3), math.sqrt((16 + 25) / 2)]
    assert ex.calm_wild_band(z, 3) == pytest.approx(want)


def test_band_spike_raises_only_nearby_days():
    z = np.ones(41)
    z[20] = 10.0
    b = ex.calm_wild_band(z, 11)           # half-window 5: days 15..25 see the spike
    near = np.arange(15, 26)
    assert b[near] == pytest.approx(math.sqrt((10 * 1 + 100) / 11))
    far = np.setdiff1d(np.arange(41), near)
    assert b[far] == pytest.approx(np.ones(far.size))


def test_band_ignores_sign_and_window_one_is_absolute_value():
    z = np.array([-2.0, 3.0, -4.0])
    assert ex.calm_wild_band(z, 1) == pytest.approx([2.0, 3.0, 4.0])


def test_band_window_longer_than_series_is_the_whole_series_rms():
    z = np.array([3.0, 4.0])
    assert ex.calm_wild_band(z, 125) == pytest.approx([math.sqrt(12.5)] * 2)


def test_band_matches_slow_loop_on_random_data():
    z = np.random.default_rng(0).standard_normal(300)
    k = 25
    want = [math.sqrt(np.mean(z[max(0, i - k // 2): i + k // 2 + 1] ** 2)) for i in range(300)]
    assert ex.calm_wild_band(z, k) == pytest.approx(want)


@pytest.mark.parametrize("z,days", [([1, np.nan], 3), ([[1, 2]], 3), ([1, 2], 0), ([1, 2], 2.5),
                                    ([1, 2], True), ([np.inf], 3)])
def test_band_bad_inputs(z, days):
    with pytest.raises(ValueError):
        ex.calm_wild_band(z, days)


# ------------------------------------------------------------------ hero_label

def test_labels():
    assert [lab for _, lab in _cases()] == ["off", "0.9", "1.0", "1.08", "1.2", "1.4"]
    assert ex.hero_label("fit", {"a1": 1.0449}) == "1.04"


# ------------------------------------------------------------------ start_hero

def test_structure(hero):
    assert hero["stops"] == ["off", "0.9", "1.0", "1.08", "1.2", "1.4"]
    assert hero["fit"] == "1.08" and hero["days"] == 19329 and hero["points"] == 1200
    assert hero["band_days"] == ex.HERO_BAND_DAYS == 125
    assert hero["seed"] == ex.web_numbers()["recipe"]["seeds"][0]
    assert set(hero["model"]) == set(hero["stops"])
    for m in hero["model"].values():
        assert set(m) == {"x", "y", "band", "big", "worst", "crash"}
        assert len(m["x"]) == len(m["y"]) == len(m["band"]) <= 1200
        assert set(m["crash"]) == {"day", "price", "value", "z", "mood", "summary"}   # summary: review fix, 29 Nov
        assert len({len(v) for k, v in m["crash"].items() if k != "summary"}) == 1   # one value per day
    assert set(hero["spx"]) == {"x", "y", "band", "big", "worst", "bell_big"}   # bell_big: review fix, 29 Nov


def test_json_ready_and_rounded(hero):
    text = json.dumps(hero, allow_nan=False)           # NaN or inf would raise
    assert json.loads(text) == hero
    for m in list(hero["model"].values()) + [hero["spx"]]:
        for v in m["y"] + m["band"]:
            assert v == round(v, 4)
        assert all(b > 0 for b in m["band"])


@pytest.mark.parametrize("stop,label", _cases())
def test_points_equal_a_rerun(hero, stop, label):
    """Rerun the history on its own and read its moves at the saved indices."""
    mix, a1 = ("fundamentalists", P["a1"]) if stop == "off" else ("herding", P["a1"] if stop == "fit" else stop)
    r, err = ex.run_mix(P, mix, a1, hero["days"], hero["seed"], BURN)
    assert err is None
    z = np.asarray(ex.moves_in_sd(r))
    m = hero["model"][label]
    assert np.allclose(z[m["x"]], m["y"], atol=5e-5, rtol=0)
    assert m["x"] == sorted(set(m["x"])) and m["x"][0] == 0 and m["x"][-1] == len(z) - 1
    assert m["big"] == int(np.sum(np.abs(z) > 4)) and m["worst"] == pytest.approx(z.min(), abs=5e-5)
    # the thinning kept the worst day, so it is among the drawn points
    assert min(m["y"]) == pytest.approx(z.min(), abs=5e-5)
    # the band was taken from ALL days, then read off at x
    full = np.sqrt([np.mean(z[max(0, i - 62): i + 63] ** 2) for i in m["x"]])
    assert np.allclose(m["band"], full, atol=5e-5, rtol=0)


def test_fit_stop_crash_is_the_zoom_window_of_that_run(hero):
    mm = ex.model_market(P, BURN, "herding", P["a1"], P["a2"], P["v1"], hero["days"], hero["seed"])
    a, b = ex.zoom_window(mm["r"], "crash")
    c = hero["model"]["1.08"]["crash"]
    assert c["day"] == list(range(a, b + 1))
    assert np.allclose(c["price"], mm["price"][a:b + 1], atol=5e-5, rtol=0)
    assert np.allclose(c["value"], mm["value"][a:b + 1], atol=5e-5, rtol=0)
    assert np.allclose(c["z"], mm["z"][a:b + 1], atol=5e-5, rtol=0)
    assert np.allclose(c["mood"], mm["x"][a:b + 1], atol=5e-5, rtol=0)
    # the window is centred on the biggest one-day fall (move i ends on day i + 1)
    assert int(np.argmin(mm["r"])) + 1 in c["day"]
    z = ex.moves_in_sd(mm["r"])
    assert hero["model"]["1.08"]["worst"] == pytest.approx(z.min(), abs=5e-5)


def test_off_has_no_trend_chasers_and_a_bell_curve(hero):
    off = hero["model"]["off"]
    assert off["crash"]["z"] == [0.0] * len(off["crash"]["z"])
    assert off["crash"]["mood"] == [0.0] * len(off["crash"]["mood"])
    assert off["big"] <= 1 and off["worst"] > -5            # a bell curve: almost no days beyond 4 sd
    assert all(-1 <= m <= 1 and math.isfinite(m) for h in hero["model"].values() for m in h["crash"]["mood"])
    assert all(0 <= z <= 1 for h in hero["model"].values() for z in h["crash"]["z"])


def test_herding_stops_have_trend_chasers_and_fat_tails(hero):
    for lab in ("0.9", "1.0", "1.08", "1.2", "1.4"):
        m = hero["model"][lab]
        assert max(m["crash"]["z"]) > 0 and m["big"] > hero["model"]["off"]["big"]
        assert m["worst"] < -4


def test_spx_points_match_the_saved_file(hero):
    r = ex.log_returns(ex.saved_prices("S&P 500"))
    z = np.asarray(ex.moves_in_sd(r.values))
    s = hero["spx"]
    pos = {str(d)[:10]: i for i, d in enumerate(r.index)}
    idx = [pos[d] for d in s["x"]]
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    assert np.allclose(z[idx], s["y"], atol=5e-5, rtol=0)
    assert s["big"] == int(np.sum(np.abs(z) > 4)) == 108
    assert s["worst"] == pytest.approx(z.min(), abs=5e-5)
    assert hero["days"] == len(r)


def test_news_is_dows_documented_days_inside_the_spx_dates(hero):
    ev = ex.day_events()
    first, last = hero["spx"]["x"][0], hero["spx"]["x"][-1]
    inside = ev[(ev.index >= first) & (ev.index <= last)]
    want = inside["move_percent"].abs().sort_values(ascending=False).index[:4]
    assert [n["date"] for n in hero["news"]] == [d.strftime("%Y-%m-%d") for d in want]
    assert [abs(n["move"]) for n in hero["news"]] == sorted((abs(n["move"]) for n in hero["news"]), reverse=True)
    assert hero["news"][0]["date"] == "1987-10-19" and hero["news"][0]["move"] == -22.61


def test_start_hero_is_deterministic_and_seed_changes_it(hero):
    assert ex.start_hero() == hero
    other = ex.start_hero(seed=hero["seed"] + 1)
    assert other["model"]["1.08"]["y"] != hero["model"]["1.08"]["y"]
    assert other["spx"] == hero["spx"]


def test_start_hero_with_shorter_history():
    h = ex.start_hero(days=2000, points=100)
    assert h["days"] == 2000 and all(len(m["x"]) <= 100 for m in h["model"].values())
    assert h["model"]["off"]["x"][-1] == 1999


@pytest.mark.parametrize("kw", [{"days": 100}, {"days": 2.5}, {"days": True}, {"seed": -1}, {"seed": 1.5},
                                {"points": 2}, {"band_days": 0}])
def test_start_hero_bad_inputs(kw):
    with pytest.raises(ValueError):
        ex.start_hero(**kw)


# ------------------------------------------------------------------ hero_news

def test_hero_news_limit_order_and_empty_range():
    two = ex.hero_news("1900-01-01", "2030-01-01", limit=2)
    assert [n["date"] for n in two] == ["1987-10-19", "1933-03-15"]
    assert ex.hero_news("1990-01-01", "1991-01-01") == []
    one_day = ex.hero_news("1987-10-19", "1987-10-19")
    assert [n["date"] for n in one_day] == ["1987-10-19"]       # both ends are included
    with pytest.raises(ValueError):
        ex.hero_news("1900-01-01", "2030-01-01", limit=0)


# ------------------------------------------------------------------ saved file and loader

def test_saved_file_equals_start_hero(hero):
    assert ex.hero_numbers() == hero


def test_saved_file_is_compact_json():
    text = (ROOT / "web" / "hero.json").read_text()
    assert text.count("\n") == 1 and len(text) < 400_000


def test_hero_numbers_rejects_a_file_missing_keys(tmp_path):
    f = tmp_path / "h.json"
    f.write_text('{"stops": []}')
    with pytest.raises(ValueError, match="missing"):
        ex.hero_numbers(f)
    with pytest.raises(FileNotFoundError):
        ex.hero_numbers(tmp_path / "none.json")


def test_hero_flag_writes_only_hero_json(tmp_path):
    import web_numbers
    f = tmp_path / "hero.json"
    d = web_numbers.write_hero(f)
    assert json.loads(f.read_text()) == d


# ------------------------------------------------------------------ the approved mock-up

# Spec: the mock-up (docs/redesign/data.js) drew these runs; the stops other than the fit must be identical.
# The fit stop is NOT checked here: data.js drew its points at the rounded a1 = 1.08 but its crash at the
# exact fit, 1.0844; the saved file uses the exact fit for both (see the report).
@pytest.mark.skipif(not (ROOT / "docs" / "redesign" / "data.js").exists(), reason="mock-up data not present")
def test_other_stops_equal_the_mockup(hero):
    d = json.loads((ROOT / "docs/redesign/data.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    for lab in ("0.9", "1.0", "1.2", "1.4"):
        s, m = d["runs"][lab], hero["model"][lab]
        assert m["big"] == s["big"] and m["x"] == s["burst_x"]
        assert np.allclose(m["y"], s["burst_y"], atol=5e-5, rtol=0)
    assert hero["spx"]["x"] == d["bursts_spx"]["x"] and hero["spx"]["big"] == d["spx"]["big"]
    c = d["crash"]
    assert hero["model"]["1.08"]["crash"]["day"] == c["day"]
    assert np.allclose(hero["model"]["1.08"]["crash"]["price"], c["price"], atol=5e-4, rtol=0)


# ---------------------------------------------------------------- replay_summary (review fix, 29 Nov 2026)
# The replay plays a window centred on the biggest one-day fall. Its closing sentence must describe a
# fall that CONTAINS that day: the highest price before it, to the lowest price at or after it. (The
# first version took the window's lowest price anywhere, which at 3 of 6 stops came before the plunge.)

def _summary(price, value=None, z=None, mood=None):
    n = len(price)
    return ex.replay_summary(price, value if value is not None else [100.0] * n,
                             z if z is not None else [0.2] * n, mood if mood is not None else [-0.5] * n)


def test_summary_contains_the_plunge_even_when_an_earlier_low_is_lower():
    # an early dip to 70, then a recovery to 120, then the plunge (120 -> 90, the biggest one-day fall)
    price = [100, 80, 70, 90, 110, 120, 90, 85, 95]
    s = _summary(price)
    assert s["steep"] == 6                       # 90/120 = -25%, the biggest one-day fall
    assert s["peak"] == 5 and s["low"] == 7      # highest before it (120), lowest at or after it (85)
    assert s["days"] == 2
    assert s["fall_pct"] == pytest.approx(100 * (1 - 85 / 120), abs=1e-4)   # saved to 4 decimals


def test_summary_by_hand_news_mood_and_selling_days():
    price = [100, 104, 103, 80, 78, 82]
    value = [100, 101, 102, 101, 99, 100]
    z = [0.1, 0.15, 0.2, 0.3, 0.25, 0.2]
    mood = [0.4, 0.2, -0.3, -0.8, 0.1, -0.2]
    s = ex.replay_summary(price, value, z, mood)
    assert (s["steep"], s["peak"], s["low"], s["days"]) == (3, 1, 4, 3)
    assert s["news_pct"] == pytest.approx(100 * (99 / 101 - 1), abs=1e-4)
    assert s["z_start"] == pytest.approx(0.15) and s["z_top"] == pytest.approx(0.3)   # days 2..4
    assert s["selling_days"] == 2                # days 2, 3 mostly selling; day 4 not
    assert s["kind"] == "crowd"                  # the news moved 2% against a 25% fall


def test_summary_kind_follows_how_much_the_news_explains():
    price = [100, 100, 80, 80]
    assert _summary(price, value=[100, 100, 99, 99])["kind"] == "crowd"        # news 1% of a 20% fall
    assert _summary(price, value=[100, 100, 95, 95])["kind"] == "news_part"    # 5% = a quarter of 20%
    assert _summary(price, value=[100, 100, 80, 80], z=[0, 0, 0, 0])["kind"] == "no_chasers"


def test_summary_without_trend_chasers_counts_no_selling():
    s = _summary([100, 101, 90, 89], z=[0, 0, 0, 0], mood=[0, 0, 0, 0])
    assert s["z_top"] == 0 and s["selling_days"] == 0 and s["kind"] == "no_chasers"


@pytest.mark.parametrize("bad", [dict(price=[100]), dict(price=[100, 0, 90]), dict(price=[100, float("nan"), 90])])
def test_summary_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        _summary(bad["price"])
    with pytest.raises(ValueError):
        ex.replay_summary([100, 90, 80], [100, 100], [0.1] * 3, [0.0] * 3)          # lengths differ


def test_every_saved_replay_summary_contains_its_plunge_brute_force():
    # independent loop over hero.json: biggest one-day fall, then max before / min after
    h = ex.hero_numbers()
    for stop in h["stops"]:
        c = h["model"][stop]["crash"]
        p = c["price"]
        steep = min(range(1, len(p)), key=lambda i: p[i] / p[i - 1])
        peak = max(range(steep), key=lambda i: p[i])
        low = min(range(steep, len(p)), key=lambda i: p[i])
        s = c["summary"]
        assert (s["steep"], s["peak"], s["low"]) == (steep, peak, low), stop
        assert s["peak"] < s["steep"] <= s["low"]
        assert s["selling_days"] == sum(1 for i in range(peak + 1, low + 1) if c["z"][i] > 0 and c["mood"][i] < 0)


def test_spx_carries_the_bell_curve_expectation():
    h = ex.hero_numbers()
    n = len(ex.log_returns(ex.saved_prices("S&P 500")))
    assert h["spx"]["bell_big"] == pytest.approx(ex.bell_big_days(n), abs=1e-4)
