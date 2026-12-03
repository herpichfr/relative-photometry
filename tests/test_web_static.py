"""String-level checks of the static web page."""

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "src" / "relphot" / "web" / "static"


def test_only_the_template_holds_rerun_entries():
    # app.js treats every .rerun-entry in the document as a rerun form (reads its .rr-night);
    # any other element with that class breaks the RERUN panel.
    html = (STATIC / "index.html").read_text()
    outside = re.sub(r"<template\b.*?</template>", "", html, flags=re.S)
    assert not re.search(r'class="[^"]*\brerun-entry\b', outside)


def test_keep_this_control_is_wired_to_its_endpoint_and_marks_superseded_events():
    js = (STATIC / "app.js").read_text()
    assert "/api/detection/${ev.det_id}/keep" in js
    # the control is built only for an event that competes with another of the same light curve
    assert "competing_det_ids" in js and "keepEventControl" in js
    assert "if (competing.length === 0) return null;" in js
    # superseded events are labelled, and drawn grey and dashed on the light curve
    assert "superseded by det" in js and 'dash: "dash"' in js


def test_edge_clipped_epochs_are_drawn_as_grey_crosses_and_auto_reasons_are_generic():
    js = (STATIC / "app.js").read_text()
    assert "function edgeClipTrace(" in js and "ev.edge_clip_bjd" in js
    assert 'symbol: "x"' in js and "edge outlier (excluded from the fit)" in js
    assert "if (clipTrace) traces.push(clipTrace);" in js
    # the automatic-rejection wording no longer says it is only the cross-candidate check
    assert "rejected by the cross-candidate check" not in js
    assert "det.auto_reason" in js


def test_raw_data_tab_is_wired_and_never_injects_database_text_as_html():
    html = (STATIC / "index.html").read_text()
    assert 'id="tab-bar"' in html and 'data-tab="raw"' in html
    assert 'id="main-results"' in html and 'id="raw-main"' in html
    assert '<script src="/static/raw.js"></script>' in html
    js = (STATIC / "raw.js").read_text()
    for endpoint in ("/api/raw/facets", "/api/raw/nights", "/api/raw/frames", "/api/raw/frame/",
                     "/api/raw/rules", "/api/raw/frames.csv"):
        assert endpoint in js
    # header cards, notes and file names are data: they are written with textContent only
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js
    # the read-only tab never writes
    assert "method:" not in js and '"POST"' not in js
