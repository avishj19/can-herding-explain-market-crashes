"""The Test program's herding-strength slider (redesign, 29 Nov 2026): the mock-up's slider as a Streamlit
component (web/herd_slider/index.html). It only draws and reports the value the visitor lets go on; the page
copies that value into its own herding slider (key in_a1), which runs the model, so presets, share links and
the tests keep using that one control."""
from pathlib import Path

import streamlit.components.v1 as components

_slider = components.declare_component("herd_slider", path=str(Path(__file__).parent / "herd_slider"))

LO, HI = 0.0, 2.0         # the same range as the page's herding slider
MAGNET = 0.03             # a release this close to a mark lands on the mark


def herd_slider(value, fit, edge, marks, colors, key, on_change=None):
    """Draw the slider at `value`. fit: the S&P 500 fit (the amber mark); edge: at or below it the price
    runs away in half or more of the saved histories; marks: [(value, label)] the visitor can click;
    colors: dict(accent, chaser, value) and, optionally, text, muted and line (the track is filled from
    chaser to accent, the site's blue-gray). Returns the last value sent back (None before the first)."""
    return _slider(value=float(value), lo=LO, hi=HI, fit=float(fit), edge=float(edge), magnet=MAGNET,
                   marks=[dict(v=float(v), label=label, fit=abs(v - fit) < 1e-9) for v, label in marks],
                   c=colors, key=key, on_change=on_change, default=None)
