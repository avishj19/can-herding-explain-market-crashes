"""The top of the Start page (redesign, 29 Nov 2026): the approved mock-up's "hero" as a Streamlit component
(web/start_hero/index.html). It holds the headline, the herding-strength slider with its three numbers, two
chart tabs (every day of one simulated history next to the S&P 500, and the biggest fall day by day) and the
replay. All of that runs in the visitor's browser, so nothing here reruns the page.

This file only hands the component its inputs; it works out nothing about the model:
  data   the saved numbers of explore.hero_numbers() (web/hero.json), passed on unchanged
  c      the site's colors from web.common.pal() (one palette; the component draws with these)
  facts  three numbers the short answer quotes, worked out here from explore.crash_check"""
from pathlib import Path

import streamlit.components.v1 as components

from herding import explore as ex
from web import common as c

_hero = components.declare_component("start_hero", path=str(Path(__file__).parent / "start_hero"))


def hero_colors():
    """The palette the component draws with: the site's own colors, renamed for the drawing code.
    'dim' (quiet labels) is the bell-curve gray; 'line' is the card's border gray."""
    p = c.pal()
    return dict(text=p["REAL"], muted=p["MUTED"], dim=p["BELL"], grid=p["GRID"], bell=p["BELL"], line=p["LINE"],
                accent=p["BLUE"], orange=p["ACCENT"], up=p["UP"], down=p["DOWN"], panel=p["PANEL"],
                value=p["MIXC"]["fundamentalists"], chaser=p["MIXC"]["chartists"], herd=p["MIXC"]["herding"])


def hero_facts(cc, spx_days, days):
    """The numbers the hero quotes that are not in hero.json, as ready-to-print text:
    years     the length of one simulated history in years (days / 252, rounded);
    bm_model  how many years the model waits, on average, for a fall the size of Black Monday;
    spx_years how many years of S&P 500 data there are (the S&P 500 had one such fall in them).
    cc is explore.crash_check(...); spx_days is the number of S&P 500 days; days is hero.json's 'days'."""
    return dict(years=f"{round(days / ex.YEAR_DAYS)}",
                bm_model=f"{cc['bm_model']:,.0f}",
                spx_years=f"{spx_days / ex.YEAR_DAYS:.0f}")


def hero_args(data, cc, spx_days):
    """Everything the component receives, as one dict (kept apart from the drawing call so tests can read it)."""
    return dict(data=data, c=hero_colors(), facts=hero_facts(cc, spx_days, data["days"]))


def start_hero(cc, spx_days, key="start_hero"):
    """Draw the hero. cc: explore.crash_check(...) (the short answer's Black Monday wait); spx_days: the S&P 500's
    number of days. The numbers in the charts come from explore.hero_numbers()."""
    return _hero(key=key, default=None, **hero_args(ex.hero_numbers(), cc, spx_days))
