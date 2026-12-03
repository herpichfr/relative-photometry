"use strict";

// ---------------------------------------------------------------------
// "Raw data" tab: the raw-data inventory (/api/raw/*, read-only).
// Self-contained (no dependency on app.js); every value from the database is put into the page
// with textContent, never as HTML.
// ---------------------------------------------------------------------

(function () {
  const STATUSES = [
    "used", "dropped_relphot", "dropped_astrometry", "failed_reduction", "failed_other",
    "reduced", "excluded", "not_processed", "unreadable", "calibration",
  ];
  const NIGHT_COUNT_COLUMNS = [
    ["n_used", "used"], ["n_dropped_relphot", "dropped_relphot"],
    ["n_dropped_astrometry", "dropped_astrometry"], ["n_failed_reduction", "failed_reduction"],
    ["n_failed_other", "failed_other"], ["n_reduced", "reduced"], ["n_excluded", "excluded"],
    ["n_not_processed", "not_processed"], ["n_unreadable", "unreadable"],
  ];
  const FRAME_COLUMNS = [
    ["file_name", "File"], ["frame_type", "Type"], ["object", "Object"], ["filter", "Filter"],
    ["exptime", "Exp (s)"], ["date_obs", "Date-obs (UT)"], ["airmass", "Airmass"],
    ["status", "Status"], ["status_reason", "Reason"], ["fail_stage", "Fail stage"],
    ["fail_step", "Fail step"], ["astrom_rms_arcsec", "Astrom rms (\")"],
    ["relphot_state", "relphot"],
  ];
  const SORTABLE = new Set([
    "file_name", "frame_type", "object", "filter", "exptime", "date_obs", "airmass", "status",
    "astrom_rms_arcsec",
  ]);
  const PAGE = 200;

  const raw = {
    loaded: false,
    archive: null,
    night: null,
    offset: 0,
    total: 0,
    sort: "date_obs",
    order: "asc",
    header: null,
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, props, children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (key === "text") node.textContent = value;
        else if (key === "class") node.className = value;
        else node.setAttribute(key, value);
      }
    }
    for (const child of children || []) node.appendChild(child);
    return node;
  }

  function fmt(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(3);
    if (Array.isArray(value)) return value.join(", ");
    return String(value);
  }

  function fmtTime(value) {
    return value ? String(value).replace("T", " ").slice(0, 19) : "";
  }

  function chip(status, count) {
    return count ? el("span", { class: `chip chip-${status}`, text: String(count) }) : document.createTextNode("");
  }

  function selected(select) {
    return Array.from(select.selectedOptions).map((o) => o.value);
  }

  // ---- tabs ----
  function showTab(name) {
    const isRaw = name === "raw";
    $("main-results").hidden = isRaw;
    $("raw-main").hidden = !isRaw;
    for (const tab of document.querySelectorAll("#tab-bar .tab")) {
      tab.classList.toggle("active", tab.dataset.tab === name);
    }
    if (isRaw && !raw.loaded) {
      raw.loaded = true;
      loadFacets().then(() => {
        loadNights();
        loadRules();
      });
    }
  }

  // ---- filters ----
  function filterParams(extra) {
    const params = new URLSearchParams();
    if ($("raw-archive").value) params.set("archive", $("raw-archive").value);
    if ($("raw-object").value.trim()) params.set("object", $("raw-object").value.trim());
    if ($("raw-night-from").value.trim()) params.set("night_from", $("raw-night-from").value.trim());
    if ($("raw-night-to").value.trim()) params.set("night_to", $("raw-night-to").value.trim());
    for (const status of selected($("raw-status"))) params.append("status", status);
    for (const type of selected($("raw-frame-type"))) params.append("frame_type", type);
    if ($("raw-q").value.trim()) params.set("q", $("raw-q").value.trim());
    for (const [key, value] of Object.entries(extra || {})) {
      if (value !== null && value !== undefined) params.set(key, value);
    }
    return params;
  }

  async function getJson(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return response.json();
  }

  function fillSelect(select, values, keepFirst) {
    while (select.options.length > (keepFirst ? 1 : 0)) select.remove(select.options.length - 1);
    for (const value of values) select.appendChild(el("option", { value, text: value }));
  }

  async function loadFacets() {
    const facets = await getJson("/api/raw/facets");
    if (!facets.available) {
      $("raw-note").textContent = facets.note;
      return;
    }
    fillSelect($("raw-archive"), facets.archives, true);
    fillSelect($("raw-status"), STATUSES, false);
    fillSelect($("raw-frame-type"), facets.frame_types, false);
  }

  // ---- nights grid ----
  async function loadNights() {
    const params = filterParams();
    params.delete("q");
    params.delete("frame_type");
    if ($("raw-with-calib").checked) params.set("include_calibration_only", "true");
    const data = await getJson(`/api/raw/nights?${params}`);
    if (data.note) $("raw-note").textContent = data.note;
    const head = $("raw-nights-table").tHead;
    head.replaceChildren(
      el("tr", null, [
        ...["Archive", "Night", "Files", "Science", "Calib", "First obs (UT)", "Last obs (UT)", "Objects"]
          .map((text) => el("th", { text })),
        ...NIGHT_COUNT_COLUMNS.map(([, status]) => el("th", { text: status.replaceAll("_", " ") })),
        el("th", { text: "relphot night" }),
      ]),
    );
    const body = $("raw-nights-table").tBodies[0];
    body.replaceChildren();
    for (const night of data.nights) {
      const tr = el("tr", null, [
        el("td", { text: night.archive }),
        el("td", { text: night.night_label }),
        el("td", { class: "num", text: fmt(night.n_files) }),
        el("td", { class: "num", text: fmt(night.n_science) }),
        el("td", { class: "num", text: fmt(night.n_calibration) }),
        el("td", { text: fmtTime(night.first_obs) }),
        el("td", { text: fmtTime(night.last_obs) }),
        el("td", { text: fmt(night.objects) }),
        ...NIGHT_COUNT_COLUMNS.map(([key, status]) => {
          const td = el("td", { class: "num" });
          td.appendChild(chip(status, night[key]));
          return td;
        }),
        el("td", {
          text: night.night_id ? `#${night.night_id} (${night.night_n_kept}/${night.night_n_frames})` : "",
        }),
      ]);
      tr.addEventListener("click", () => openNight(night.archive, night.night_label, tr));
      body.appendChild(tr);
    }
    $("raw-nights-count").textContent = `(${data.nights.length})`;
  }

  // ---- frames of a night ----
  function openNight(archive, night, row) {
    raw.archive = archive;
    raw.night = night;
    raw.offset = 0;
    for (const tr of $("raw-nights-table").tBodies[0].rows) tr.classList.toggle("current", tr === row);
    $("raw-frames-panel").hidden = false;
    $("raw-detail-panel").hidden = true;
    loadFrames();
  }

  function frameQuery() {
    const params = filterParams({
      archive: raw.archive,
      night_label: raw.night,
      sort: raw.sort,
      order: raw.order,
      limit: PAGE,
      offset: raw.offset,
    });
    params.delete("night_from");
    params.delete("night_to");
    return params;
  }

  async function loadFrames() {
    const data = await getJson(`/api/raw/frames?${frameQuery()}`);
    raw.total = data.total;
    $("raw-frames-title").textContent = `Frames of ${raw.archive} ${raw.night}`;
    const first = data.total === 0 ? 0 : raw.offset + 1;
    $("raw-frames-count").textContent = `${first}-${raw.offset + data.frames.length} of ${data.total}`;
    $("raw-prev").disabled = raw.offset === 0;
    $("raw-next").disabled = raw.offset + PAGE >= data.total;
    $("raw-frames-table").tHead.replaceChildren(
      el("tr", null, FRAME_COLUMNS.map(([key, label]) => {
        const th = el("th", { text: label + (raw.sort === key ? (raw.order === "asc" ? " ▲" : " ▼") : "") });
        if (SORTABLE.has(key)) {
          th.addEventListener("click", () => {
            raw.order = raw.sort === key && raw.order === "asc" ? "desc" : "asc";
            raw.sort = key;
            raw.offset = 0;
            loadFrames();
          });
        }
        return th;
      })),
    );
    const body = $("raw-frames-table").tBodies[0];
    body.replaceChildren();
    for (const frame of data.frames) {
      const tr = el("tr", { title: frame.status_note || "" }, FRAME_COLUMNS.map(([key]) => {
        if (key === "status") {
          const td = el("td");
          td.appendChild(el("span", { class: `chip chip-${frame.status}`, text: frame.status }));
          return td;
        }
        return el("td", { text: key === "date_obs" ? fmtTime(frame.date_obs) : fmt(frame[key]) });
      }));
      tr.addEventListener("click", () => openFrame(frame.raw_id, tr));
      body.appendChild(tr);
    }
  }

  // ---- one frame ----
  async function openFrame(rawId, row) {
    for (const tr of $("raw-frames-table").tBodies[0].rows) tr.classList.toggle("current", tr === row);
    const data = await getJson(`/api/raw/frame/${rawId}`);
    const frame = data.frame;
    $("raw-detail-panel").hidden = false;
    $("raw-detail-title").textContent = `${frame.archive} ${frame.night_label} / ${frame.file_name}`;
    const dl = $("raw-detail-dl");
    dl.replaceChildren();
    const entries = [
      ["path", frame.raw_path], ["status", `${frame.status}${frame.status_reason ? " / " + frame.status_reason : ""}`],
      ["note", frame.status_note], ["rule", data.rule ? `#${data.rule.rule_id} ${data.rule.reason}: ${data.rule.note}` : null],
      ["type", frame.frame_type], ["object", frame.object], ["filter", frame.filter],
      ["exptime (s)", frame.exptime], ["date-obs (UT)", fmtTime(frame.date_obs)], ["MJD", frame.mjd],
      ["RA / Dec (deg)", frame.ra_deg === null ? null : `${fmt(frame.ra_deg)} / ${fmt(frame.dec_deg)}`],
      ["airmass", frame.airmass], ["instrument", frame.instrument],
      ["reduction", frame.proc_state], ["steps applied", frame.steps_applied],
      ["steps skipped", frame.steps_skipped], ["failed at", frame.fail_stage ? `${frame.fail_stage} / ${fmt(frame.fail_step)}` : null],
      ["error", frame.fail_message], ["astrometry", frame.astrom_state ? `${frame.astrom_state} (rms ${fmt(frame.astrom_rms_arcsec)}")` : null],
      ["photometry", frame.phot_state], ["relphot", `${frame.relphot_state}${frame.relphot_reason ? " / " + frame.relphot_reason : ""}`],
      ["relphot frame", data.relphot_frame ? `night #${data.relphot_frame.night_id} (${data.relphot_frame.label}), frame ${data.relphot_frame.frame_index}, kept=${data.relphot_frame.kept}` : null],
      ["product", frame.product_path], ["PSF catalogue", frame.forced_catalog_path],
      ["used as calibration for nights", frame.calib_for], ["header error", frame.header_error],
    ];
    for (const [label, value] of entries) {
      if (value === null || value === undefined || value === "") continue;
      dl.appendChild(el("dt", { text: label }));
      dl.appendChild(el("dd", { text: fmt(value) }));
    }
    raw.header = data.header || {};
    $("raw-header-filter").value = "";
    renderHeader();
  }

  function renderHeader() {
    const needle = $("raw-header-filter").value.trim().toLowerCase();
    const body = $("raw-header-table").tBodies[0];
    body.replaceChildren();
    for (const [key, value] of Object.entries(raw.header || {})) {
      if (needle && !key.toLowerCase().includes(needle)) continue;
      body.appendChild(el("tr", null, [el("td", { text: key }), el("td", { text: fmt(value) })]));
    }
  }

  // ---- rules ----
  async function loadRules() {
    const data = await getJson("/api/raw/rules");
    $("raw-rules-table").tHead.replaceChildren(
      el("tr", null, ["#", "Archive", "Night", "Object", "Type", "From", "Before", "Reason", "Note", "Source", "Frames"]
        .map((text) => el("th", { text }))),
    );
    const body = $("raw-rules-table").tBodies[0];
    body.replaceChildren();
    for (const rule of data.rules) {
      body.appendChild(el("tr", null, [
        rule.rule_id, rule.archive, rule.night_label, rule.object, rule.frame_type,
        fmtTime(rule.date_obs_from), fmtTime(rule.date_obs_to), rule.reason, rule.note,
        rule.source, rule.n_frames,
      ].map((value) => el("td", { text: fmt(value) }))));
    }
  }

  // ---- wiring ----
  for (const tab of document.querySelectorAll("#tab-bar .tab")) {
    tab.addEventListener("click", () => {
      showTab(tab.dataset.tab);
      history.replaceState(null, "", tab.dataset.tab === "raw" ? "#raw" : "#");
    });
  }
  $("raw-filter-form").addEventListener("submit", (event) => {
    event.preventDefault();
    loadNights();
    if (raw.night !== null) {
      raw.offset = 0;
      loadFrames();
    }
  });
  $("raw-reset").addEventListener("click", () => {
    $("raw-filter-form").reset();
    loadNights();
  });
  $("raw-prev").addEventListener("click", () => {
    raw.offset = Math.max(0, raw.offset - PAGE);
    loadFrames();
  });
  $("raw-next").addEventListener("click", () => {
    raw.offset += PAGE;
    loadFrames();
  });
  $("raw-header-filter").addEventListener("input", renderHeader);
  $("raw-csv").addEventListener("click", () => {
    const params = filterParams();
    if (raw.night !== null) {
      params.set("archive", raw.archive);
      params.set("night_label", raw.night);
    }
    $("raw-csv").href = `/api/raw/frames.csv?${params}`;
  });
  if (location.hash === "#raw") showTab("raw");
})();
