"""web/start_hero.py: the top of the Start page (the HerdCast hero). The drawing itself runs in the browser
(web/start_hero/index.html; checked by hand in a real browser, see NEXT_STEPS.md). What can be proven here:
the component is handed exactly the numbers of explore.hero_numbers(), the site's own colors and three
correct facts; the page renders without errors; and the wording the approved design shows is in the file."""
import json
import re
from pathlib import Path

import pytest

from test_web_pages import open_page  # noqa: F401

from herding import explore as ex
from web import common as c
from web import start_hero as sh

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "web" / "start_hero" / "index.html").read_text()


def _component(at):
    """The hero's arguments as the browser receives them (Streamlit sends them as JSON)."""
    found = [e for e in at.get("component_instance") if e.proto.component_name.endswith("start_hero")]
    assert len(found) == 1
    return json.loads(found[0].proto.json_args)


# ---------------------------------------------------------------- hero_facts (worked out by hand)
# Spec: years = days / 252 rounded (19,329 / 252 = 76.7 -> 77); bm_model with a comma and no decimals;
# spx_years = S&P 500 days / 252, no decimals.
def test_hero_facts_by_hand():
    f = sh.hero_facts({"bm_model": 1534.4}, 19329, 19329)
    assert f == {"years": "77", "bm_model": "1,534", "spx_years": "77"}


def test_hero_facts_use_each_input_not_a_constant():
    # a second input with its own answer: a function returning the one answer above would fail here
    f = sh.hero_facts({"bm_model": 2_000_000.6}, 2520, 504)
    assert f == {"years": "2", "bm_model": "2,000,001", "spx_years": "10"}


def test_hero_facts_edges():
    assert sh.hero_facts({"bm_model": 0.4}, 252, 252) == {"years": "1", "bm_model": "0", "spx_years": "1"}
    with pytest.raises(KeyError):
        sh.hero_facts({}, 252, 252)                       # the Black Monday wait is required, not guessed


# ---------------------------------------------------------------- colors: the site's one palette
# Spec: every color the component draws with is one of web.common.pal()'s colors (no second palette).
def test_hero_colors_are_the_sites_palette():
    p, h = c.pal(), sh.hero_colors()
    assert h["text"] == p["REAL"] and h["muted"] == p["MUTED"] and h["orange"] == p["ACCENT"]
    assert h["up"] == p["UP"] and h["down"] == p["DOWN"] and h["panel"] == p["PANEL"] and h["grid"] == p["GRID"]
    assert (h["value"], h["chaser"], h["herd"]) == tuple(p["MIXC"][k] for k in ("fundamentalists", "chartists", "herding"))
    assert set(h.values()) <= set(v for v in p.values() if isinstance(v, str)) | set(p["MIXC"].values())


def test_component_file_has_no_palette_of_its_own():
    # the site's palette colors must not be typed into the component; it takes them from the page
    p = c.pal()
    for name in ("ACCENT", "BLUE", "PANEL", "UP", "DOWN", "REAL", "BELL", "MUTED"):
        assert p[name].lower() not in HTML.lower(), name
    for v in p["MIXC"].values():
        assert v.lower() not in HTML.lower()


# ---------------------------------------------------------------- the numbers it is handed
# Spec: the data is explore.hero_numbers() unchanged.
def test_hero_args_pass_hero_numbers_unchanged():
    data = ex.hero_numbers()
    cc = ex.crash_check(ex.web_numbers(), ex.log_returns(ex.saved_prices("S&P 500")).values)
    a = sh.hero_args(data, cc, 19329)
    assert a["data"] is data and a["c"] == sh.hero_colors()
    assert a["facts"] == sh.hero_facts(cc, 19329, data["days"])


# Spec: the component indexes every stop's series by position, so the lists in each stop must be as long as
# its x, the crash lists must agree with each other, and the stops named in 'stops' must all exist.
def test_hero_numbers_have_the_shape_the_component_draws():
    d = ex.hero_numbers()
    assert d["fit"] in d["stops"] and d["stops"][0] == "off" and len(d["stops"]) == 6
    for k in d["stops"]:
        m = d["model"][k]
        assert len(m["x"]) == len(m["y"]) == len(m["band"]) == d["points"]
        cr = m["crash"]
        assert len({len(cr[n]) for n in ("day", "price", "value", "z", "mood")}) == 1
        assert min(m["y"]) == pytest.approx(m["worst"], abs=1e-9)
        assert all(-1 <= v <= 1 for v in cr["mood"]) and all(0 <= v <= 1 for v in cr["z"])
    s = d["spx"]
    assert len(s["x"]) == len(s["y"]) == len(s["band"])
    assert d["news"] and all({"date", "move", "event"} <= set(n) for n in d["news"])   # the marks' hover text


# ---------------------------------------------------------------- the page
def test_start_page_hands_the_component_the_backend_numbers(open_page):
    at = open_page("web/page_guide.py")
    assert not at.exception
    got = _component(at)
    assert got["data"] == json.loads(json.dumps(ex.hero_numbers()))
    cc = ex.crash_check(ex.web_numbers(), ex.log_returns(ex.saved_prices("S&P 500")).values)
    spx_days = len(ex.log_returns(ex.saved_prices("S&P 500")))
    assert got["facts"]["bm_model"] == f"{cc['bm_model']:,.0f}"
    assert got["facts"]["spx_years"] == f"{spx_days / ex.YEAR_DAYS:.0f}"
    assert got["c"] == sh.hero_colors()


def test_start_page_keeps_its_sections_below_the_hero(open_page):
    at = open_page("web/page_guide.py")
    html = " ".join(h.proto.body for h in at.get("html"))
    for text in ("DOES THE MODEL LOOK LIKE THE S&amp;P 500?", "HOW WE CHECKED", "LEARN MORE",
                 "How long until a crash like 19 October 1987?"):
        assert text in html
    for old in ("Pretend", "PRETEND", "Huge days", "copycats", "Careful buyers", "Real life", "copying market"):
        assert old not in html                          # WORDING.md's term list (29 Nov)
    assert "THE QUESTION" not in html                   # the old hero is gone
    assert "The full answer, with every number" in [e.label for e in at.expander]


def test_site_name_and_module_list():
    app = (ROOT / "app.py").read_text()
    assert 'page_title="HerdCast"' in app
    assert '"web.start_hero"' in app.split("SITE_MODULES")[1].split("]")[0]


# ---------------------------------------------------------------- the wording the approved design shows
@pytest.mark.parametrize("text", [
    "HERDCAST · THE EXPERIMENT",
    "Can traders copying each other cause a stock market crash?",
    "The model is a market of 500 traders. Its only news is bell-curve news: mostly small, never extreme.",
    "Move the slider. Start with herding off.",
    "Big days (over 4 sd)", "Biggest fall", "Close to the S&amp;P 500?", "big days within 20% of it",
    "Play the biggest fall", "at this herding strength",
    "The short answer: partly", "Crashes happen, but less often",
    "Show the charts", "Play again", "The biggest fall, day by day",
    "Value traders", "Optimists (trend chasers who buy)", "Pessimists (trend chasers who sell)",
    "Trend chasers", "The crowd's mood", "Price vs true value",
    "Herding off.", "Best fit.", "More herding, calmer market.", "Wilder.",
    "No herding, no crash.", "prefers-reduced-motion",
])
def test_the_design_wording_is_in_the_component(text):
    # compared as text: the hard words are wrapped in <span class="t"> (their ? and definition)
    shown = re.sub(r'<span class="t[^"]*" tabindex="0" data-d="[^"]*">([^<]*)</span>', r"\1", HTML)
    assert text in shown


def test_old_wording_is_not_in_the_component():
    for old in ("chartists", "fundamentalists", "bulls", "Gaussian", "yrs"):
        assert old not in HTML.replace("economists call them chartists", "")


def test_the_component_sets_its_own_height():
    assert "streamlit:setFrameHeight" in HTML and "ResizeObserver" in HTML
    assert re.search(r"@media \(max-width:900px\)\{\.exp\{grid-template-columns:1fr", HTML)   # the columns stack


# ---- 29 Nov fixes: the calm number tick, the logo, the crowd's resize listener

def test_number_ticks_slide_instead_of_scrambling():
    """No random digits (a screenshot mid-tick showed made-up numbers), no green/red flash, and a timer that
    writes the real value even when the browser pauses animation frames."""
    hero = (ROOT / "web" / "start_hero" / "index.html").read_text()
    for code in (hero, c.SITE_SCRIPT):
        assert "Math.random" not in code.split("function tick")[1].split("function ")[0]
        assert '"t-up"' not in code.split("function tick")[1].split("function setNum")[0].replace('remove("t-up"', "")
    assert "el._f = setTimeout" in hero and "el._f = setTimeout" in c.SITE_SCRIPT


def test_logo_is_inlined_without_raw_tags_in_the_script():
    """The logo goes into the page as a real SVG (so its stripe wave plays); raw tags inside the script made
    Streamlit drop the whole site script."""
    body = c.SITE_SCRIPT.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert "<svg" not in body and "\\u003csvg" in body and "hc-logo" in body
    svg = (ROOT / "web" / "logo.svg").read_text()
    assert svg.count('class="hc-s') == 3 and "prefers-reduced-motion" in svg


def test_crowd_resize_listener_stops_off_the_story_page():
    from web import crowd
    src = Path(crowd.__file__).read_text()
    assert 'window.addEventListener("resize", draw)' not in src
    assert 'removeEventListener("resize", onResize)' in src


# ---- 29 Nov, evening (Avish's list): replay label, mood box, hard-word ?, typed question, past-year line

HERO_HTML = (ROOT / "web" / "start_hero" / "index.html").read_text()


def test_replay_price_line_keeps_clear_of_its_label():
    # the label is drawn at y = 11; the line's highest point is Y(pmax) = ph - 8 - (ph - 32) = 24
    assert "Y = v => ph - 8 - (v - pmin) / (pmax - pmin) * (ph - 32)" in HERO_HTML
    assert 'fillText("price (solid) · true value (dotted)", 4, 11)' in HERO_HTML


def test_hard_words_get_a_question_mark_not_an_orange_underline():
    assert "border-bottom:1px dotted var(--orange)" not in HERO_HTML
    assert '.t::after{content:"?"' in HERO_HTML
    terms = re.findall(r'class="t[^"]*" tabindex="0" data-d="([^"]+)">([^<]+)<', HERO_HTML)
    assert {w for _, w in terms} >= {"trend chasers", "herding strength", "bell-curve news", "sd", "true value"}
    assert all(len(d) > 30 for d, _ in terms)          # each has a real definition
    guide = (ROOT / "web" / "page_guide.py").read_text()
    assert "border-bottom: 1px dotted __A__" not in guide and '.t::after {content: "?"' in guide


def test_question_is_always_in_the_page_while_it_types():
    q = "Can traders copying each other cause a stock market crash?"
    assert f'<span class="ghost">{q}</span>' in HERO_HTML           # full text for layout and screen readers
    assert "if (still || document.hidden" in HERO_HTML               # no typing for reduced motion or a hidden tab


def test_past_year_line_under_the_quote():
    import pandas as pd
    pe = c
    days = pd.bdate_range("2024-01-01", "2026-10-30")
    up = pd.Series(range(100, 100 + len(days)), index=days, dtype=float)
    html = pe.year_html(up)
    assert "Past year" in html and c.pal()["UP"] in html and "<img" in html
    assert c.pal()["DOWN"] in pe.year_html(up[::-1].set_axis(days))
    assert pe.year_html(up.iloc[:10]) == "" and pe.year_html(None) == ""


def test_start_table_can_shrink_to_its_card():
    """It was 678px in a 596px card (29 Nov): column names could not wrap and the small charts were fixed."""
    guide = (ROOT / "web" / "page_guide.py").read_text()
    assert ".t {cursor: help; white-space: nowrap}" not in guide
    assert ".ev th {white-space: normal" in guide and "max-width: 120px; height: auto" in guide
    assert ".ev th:nth-child(2), .ev td:nth-child(2) {display: none}" in guide      # phones drop the small charts
