"""Stage 6d: catalogue cross-match for the search outputs.

Three independent, network-optional lookups, each cached under
``settings.search.cache_dir`` and each degrading to "nothing found" (never
raising) on any failure -- offline, astroquery missing, a bad server
response, or a catalogue this astroquery version does not know about:

* :func:`fetch_known_variables_detailed`/:func:`match_known_variables` --
  name, type, and period from the same VizieR catalogues
  :mod:`relphot.variables` already cross-matches against (VSX, Gaia DR3
  variability, ASAS-SN), but keeping those columns instead of collapsing to
  a boolean mask.
* :func:`fetch_known_planets`/:func:`match_known_planets` -- confirmed
  exoplanets (NASA Exoplanet Archive ``pscomppars``) and TESS objects of
  interest (``toi``), via ``astroquery.ipac.nexsci.nasa_exoplanet_archive``.
* :func:`fetch_gaia_neighbours`/:func:`compute_neighbour_dilution` -- for
  each master star, its nearest Gaia DR3 neighbour's own nearest *other*
  Gaia source within ``neighbour_radius_arcsec``, and the maximum transit
  depth that neighbour could dilute to (used for the ``NEIGHBOUR_BLEND`` vetting
  flag in :mod:`relphot.transit_search`). The Gaia positions are propagated with their
  proper motions (:func:`propagate_gaia_positions`) from the Gaia DR3 reference epoch (J2016.0)
  to the night's observation epoch before any match.

Every fetcher takes a ``fetcher`` (or a lower-level astroquery call) as an
injectable dependency, exactly like :mod:`relphot.variables`, so tests never
touch the network.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from astropy.table import Table, vstack
from scipy.spatial import cKDTree

from relphot.numeric import unit_vectors

if TYPE_CHECKING:
    from relphot.config import Settings
    from relphot.match import MatchedNight

logger = logging.getLogger(__name__)

__all__ = [
    "GaiaNeighbourFetcher",
    "KnownPlanetFetcher",
    "KnownVariableFetcher",
    "NeighbourDilutionResult",
    "PlanetMatchResult",
    "VariableMatchResult",
    "compute_neighbour_dilution",
    "fetch_gaia_neighbours",
    "fetch_known_planets",
    "fetch_known_variables_detailed",
    "is_disqualifying_variable_type",
    "match_known_planets",
    "match_known_variables",
    "propagate_gaia_positions",
]

_RA_COL = "ra_deg"
_DEC_COL = "dec_deg"

_RADEC_CANDIDATES = (
    ("RAJ2000", "DEJ2000"),
    ("RA_ICRS", "DE_ICRS"),
    ("_RAJ2000", "_DEJ2000"),
    ("RAdeg", "DEdeg"),
    ("ra", "dec"),
)

#: Per-catalogue (name, type, period) column candidates, tried in order.
_NAME_COLS = ("Name", "MainName", "OName", "ID", "asasn_name", "objID")
_TYPE_COLS = ("VarType", "Type", "Class", "var_type")
_PERIOD_COLS = ("Period", "period", "Per", "P")


class KnownVariableFetcher(Protocol):
    def __call__(
        self, ra_c: float, dec_c: float, radius_deg: float, settings: Settings
    ) -> Table: ...


class KnownPlanetFetcher(Protocol):
    def __call__(
        self, ra_c: float, dec_c: float, radius_deg: float, settings: Settings
    ) -> Table: ...


class GaiaNeighbourFetcher(Protocol):
    def __call__(
        self, ra_c: float, dec_c: float, radius_deg: float, settings: Settings
    ) -> Table: ...


def _sanitize(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def _cache_path(cache_dir: Path, tag: str, ra_c: float, dec_c: float, radius_deg: float) -> Path:
    name = f"{_sanitize(tag)}_{ra_c:.4f}_{dec_c:.4f}_{radius_deg:.4f}.ecsv"
    return cache_dir / name


def _cached(
    cache_dir: Path, tag: str, ra_c: float, dec_c: float, radius_deg: float, fetch
) -> Table:
    """Read-through ECSV cache around ``fetch()`` (a zero-argument callable).

    An empty result is never written, and a header-only cache file is a miss (re-queried): an
    empty reply is far more often a mirror outage than a genuinely empty cone, and caching it
    would make every later run of that field silently find nothing.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, tag, ra_c, dec_c, radius_deg)
    if path.is_file():
        cached = Table.read(path, format="ascii.ecsv")
        if len(cached):
            return cached
        logger.info("ignoring empty cache file %s; re-querying", path.name)
    table = fetch()
    if len(table):
        table.write(path, format="ascii.ecsv", overwrite=True)
    return table


def _first_present(table: Table, candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in table.colnames:
            return name
    return None


def _standardise_variable_table(table: Table) -> Table | None:
    """Reduce a VizieR variable-star result to ra_deg/dec_deg/name/var_type/period_days."""
    radec = None
    for ra_name, dec_name in _RADEC_CANDIDATES:
        if ra_name in table.colnames and dec_name in table.colnames:
            radec = (ra_name, dec_name)
            break
    if radec is None:
        return None
    ra_name, dec_name = radec

    n = len(table)
    out = Table()
    out[_RA_COL] = np.asarray(table[ra_name], dtype=np.float64)
    out[_DEC_COL] = np.asarray(table[dec_name], dtype=np.float64)

    name_col = _first_present(table, _NAME_COLS)
    if name_col:
        out["name"] = np.asarray(table[name_col], dtype=str)
    elif "Source" in table.colnames:
        # Gaia DR3 variability tables carry only the numeric source id.
        out["name"] = np.array([f"Gaia DR3 {v}" for v in np.asarray(table["Source"])], dtype=str)
    else:
        out["name"] = np.array([""] * n, dtype=object)

    type_col = _first_present(table, _TYPE_COLS)
    out["var_type"] = np.asarray(table[type_col], dtype=str) if type_col else np.array([""] * n)

    period_col = _first_present(table, _PERIOD_COLS)
    if period_col:
        with np.errstate(invalid="ignore"):
            out["period_days"] = np.asarray(table[period_col], dtype=np.float64)
    else:
        out["period_days"] = np.full(n, np.nan)
    return out


def _query_vizier_detailed(
    catalog: str, ra_c: float, dec_c: float, radius_deg: float, vizier_kwargs: dict
) -> Table:
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    vizier = Vizier(columns=["**"], row_limit=-1, **vizier_kwargs)
    centre = SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg)
    # cache=False: astroquery would otherwise cache an empty mirror reply on disk and every later
    # run would reread it; relphot keeps its own ECSV cache of the good, non-empty reply.
    result = vizier.query_region(
        centre, radius=radius_deg * u.deg, catalog=catalog, cache=False
    )

    parts = []
    if result is not None:
        parts = [
            t for table in result for t in [_standardise_variable_table(table)] if t is not None
        ]
    if parts:
        return vstack(parts, metadata_conflicts="silent")
    logger.warning(
        "VizieR %s returned 0 rows within %.4f deg of (%.4f, %.4f); not cached "
        "(mirror outage, or a genuinely empty cone)",
        catalog, radius_deg, ra_c, dec_c,
    )
    return Table(
        names=[_RA_COL, _DEC_COL, "name", "var_type", "period_days"],
        dtype=[np.float64, np.float64, str, str, np.float64],
    )


def fetch_known_variables_detailed(
    ra_c: float, dec_c: float, radius_deg: float, settings: Settings
) -> Table:
    """Known variables within ``radius_deg``, keeping name/type/period (not just a mask).

    Cached per (catalogue, rounded centre, radius) as ECSV under
    ``settings.search.cache_dir``. Requires ``astroquery``.
    """
    cache_dir = Path(settings.search.cache_dir).expanduser()
    catalogs = tuple(settings.variable.catalogs) + tuple(settings.variable.extra_catalogs)
    tables = []
    for catalog in catalogs:
        table = _cached(
            cache_dir, f"varmeta_{catalog}", ra_c, dec_c, radius_deg,
            lambda catalog=catalog: _query_vizier_detailed(
                catalog, ra_c, dec_c, radius_deg, settings.variable.vizier_kwargs()
            ),
        )
        if len(table):
            tables.append(table)
    if not tables:
        return Table(
            names=[_RA_COL, _DEC_COL, "name", "var_type", "period_days"],
            dtype=[np.float64, np.float64, str, str, np.float64],
        )
    return vstack(tables, metadata_conflicts="silent")


class VariableMatchResult:
    """Per-star known-variable cross-match, ``(n_stars,)`` arrays."""

    __slots__ = ("matched", "name", "period_days", "var_type")

    def __init__(self, matched: np.ndarray, name: np.ndarray, var_type: np.ndarray,
                 period_days: np.ndarray) -> None:
        self.matched = matched
        self.name = name
        self.var_type = var_type
        self.period_days = period_days


def _clean_name(value: object) -> str:
    """A catalogue string cell as ``str``, with masked/empty/placeholder cells as ``""``."""
    if value is None or value is np.ma.masked:
        return ""
    text = str(value).strip()
    return "" if text in ("", "0", "--", "nan", "None") else text


def match_known_variables(
    night: MatchedNight, settings: Settings, fetcher: KnownVariableFetcher | None = None
) -> VariableMatchResult:
    """Cross-match every master star against :func:`fetch_known_variables_detailed`."""
    n = night.n_stars
    matched = np.zeros(n, dtype=bool)
    name = np.full(n, "", dtype=object)
    var_type = np.full(n, "", dtype=object)
    period = np.full(n, np.nan)

    finite = np.isfinite(night.ra) & np.isfinite(night.dec)
    if not np.any(finite):
        return VariableMatchResult(matched, name, var_type, period)

    ra_c = float(np.median(night.ra[finite]))
    dec_c = float(np.median(night.dec[finite]))
    radius_deg = _field_radius_deg(night, ra_c, dec_c) + (
        settings.search.known_variable_match_radius_arcsec / 3600.0
    )

    fetch = fetcher if fetcher is not None else fetch_known_variables_detailed
    try:
        table = fetch(ra_c, dec_c, radius_deg, settings)
    except Exception:
        logger.warning("known-variable detailed cross-match failed", exc_info=True)
        return VariableMatchResult(matched, name, var_type, period)
    if table is None or len(table) == 0:
        return VariableMatchResult(matched, name, var_type, period)

    cat_vec = unit_vectors(np.asarray(table[_RA_COL]), np.asarray(table[_DEC_COL]))
    tree = cKDTree(cat_vec)
    star_vec = unit_vectors(night.ra[finite], night.dec[finite])
    radius_rad = np.radians(settings.search.known_variable_match_radius_arcsec / 3600.0)
    chord_radius = 2.0 * np.sin(radius_rad / 2.0)
    # Merge every catalogue entry within the radius, not just the nearest:
    # the same star usually appears in several catalogues (VSX, ASAS-SN,
    # Gaia DR3), and the nearest one alone may be the least informative
    # (e.g. a Gaia "SOLAR_LIKE" class hiding a VSX eclipsing-binary entry).
    # Names are taken in table order (catalogue order in settings), types are
    # joined, and the period is the first finite one.
    cat_name = [_clean_name(v) for v in np.asarray(table["name"])]
    cat_type = [_clean_name(v) for v in np.asarray(table["var_type"])]
    cat_period = np.asarray(table["period_days"], dtype=np.float64)
    hits = tree.query_ball_point(star_vec, r=chord_radius)

    idx_finite = np.nonzero(finite)[0]
    for i_star, rows in zip(idx_finite, hits, strict=True):
        if not rows:
            continue
        rows = sorted(rows)
        matched[i_star] = True
        name[i_star] = next((cat_name[r] for r in rows if cat_name[r]), "")
        types = []
        for r in rows:
            for part in cat_type[r].split("|"):
                if part and part not in types:
                    types.append(part)
        var_type[i_star] = "|".join(types)
        finite_p = [cat_period[r] for r in rows if np.isfinite(cat_period[r])]
        period[i_star] = finite_p[0] if finite_p else np.nan
    logger.info("known-variable detailed cross-match: %d/%d stars matched", int(matched.sum()), n)
    return VariableMatchResult(matched, name, var_type, period)


#: Columns requested from the NASA Exoplanet Archive ``toi`` table.
_TOI_SELECT = "toi,pl_orbper,pl_trandep,ra,dec"


def _toi_box_where(ra_c: float, dec_c: float, radius_deg: float) -> str:
    """ADQL ``where`` clause for the dec/RA box enclosing the cone.

    The RA half-width is ``asin(sin r / cos dec_c)`` (the exact RA extent of the cone), the
    clause wraps through RA 0/360 with an ``or``, and the RA restriction is dropped when the
    cone contains a pole. The box is a superset: the caller cuts the cone locally.
    """
    dec_lo = max(dec_c - radius_deg, -90.0)
    dec_hi = min(dec_c + radius_deg, 90.0)
    clauses = [f"dec >= {dec_lo:.6f}", f"dec <= {dec_hi:.6f}"]
    sin_ratio = np.sin(np.radians(radius_deg)) / max(np.cos(np.radians(dec_c)), 1e-9)
    if dec_c - radius_deg > -90.0 and dec_c + radius_deg < 90.0 and sin_ratio < 1.0:
        half = float(np.degrees(np.arcsin(sin_ratio))) + 1e-6
        ra_c = ra_c % 360.0
        lo, hi = ra_c - half, ra_c + half
        if lo >= 0.0 and hi <= 360.0:
            clauses += [f"ra >= {lo:.6f}", f"ra <= {hi:.6f}"]
        else:
            clauses.append(f"(ra >= {lo % 360.0:.6f} or ra <= {hi % 360.0:.6f})")
    return " and ".join(clauses)


def _query_exoplanet_archive(
    table_name: str, ra_c: float, dec_c: float, radius_deg: float
) -> Table:
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

    if table_name == "toi":
        # query_region builds its cone on an HTM index column that the toi table lacks (the
        # service answers ORA-00904: 'HTM20'), so query a dec/RA box and cut the cone locally.
        result = NasaExoplanetArchive.query_criteria(
            table="toi",
            select=_TOI_SELECT,
            where=_toi_box_where(ra_c, dec_c, radius_deg),
            cache=False,
        )
    else:
        result = NasaExoplanetArchive.query_region(
            table=table_name, coordinates=f"{ra_c} {dec_c}", radius=f"{radius_deg} deg"
        )
    out = Table()
    n = len(result) if result is not None else 0
    if n == 0:
        return Table(
            names=[_RA_COL, _DEC_COL, "name", "period_days", "depth", "is_toi"],
            dtype=[np.float64, np.float64, str, np.float64, np.float64, bool],
        )
    ra_name = "ra" if "ra" in result.colnames else "rastr"
    dec_name = "dec" if "dec" in result.colnames else "decstr"
    out[_RA_COL] = np.asarray(result[ra_name], dtype=np.float64)
    out[_DEC_COL] = np.asarray(result[dec_name], dtype=np.float64)
    if table_name == "toi":
        out["name"] = np.array([f"TOI-{v}" for v in np.asarray(result["toi"])])
        out["period_days"] = _safe_col(result, "pl_orbper", n)
        out["depth"] = _safe_col(result, "pl_trandep", n) / 1e6  # ppm -> fraction
        out["is_toi"] = np.ones(n, dtype=bool)
        return _cut_cone(out, ra_c, dec_c, radius_deg)
    else:
        out["name"] = np.asarray(result["pl_name"], dtype=str)
        out["period_days"] = _safe_col(result, "pl_orbper", n)
        rp = _safe_col(result, "pl_rade", n)
        rs = _safe_col(result, "st_rad", n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["depth"] = (rp * 0.009157) ** 2 / rs**2  # Earth radii, Solar radii -> depth
        out["is_toi"] = np.zeros(n, dtype=bool)
    return out


def _safe_col(table: Table, name: str, n: int) -> np.ndarray:
    if name not in table.colnames:
        return np.full(n, np.nan)
    with np.errstate(invalid="ignore"):
        return np.asarray(table[name], dtype=np.float64)


def fetch_known_planets(ra_c: float, dec_c: float, radius_deg: float, settings: Settings) -> Table:
    """Confirmed exoplanets (``pscomppars``) and TOIs within ``radius_deg``.

    Cached under ``settings.search.cache_dir``. Requires ``astroquery`` with
    the ``astroquery.ipac.nexsci`` submodule; a table this astroquery
    version does not expose (older releases lack ``toi``) is skipped with a
    warning rather than failing the whole lookup.
    """
    cache_dir = Path(settings.search.cache_dir).expanduser()
    tables = []
    for table_name in ("pscomppars", "toi"):
        try:
            table = _cached(
                cache_dir, f"planets_{table_name}", ra_c, dec_c, radius_deg,
                lambda table_name=table_name: _query_exoplanet_archive(
                    table_name, ra_c, dec_c, radius_deg
                ),
            )
        except Exception:
            logger.warning("exoplanet archive table %s unavailable", table_name, exc_info=True)
            continue
        if len(table):
            tables.append(table)
    if not tables:
        return Table(
            names=[_RA_COL, _DEC_COL, "name", "period_days", "depth", "is_toi"],
            dtype=[np.float64, np.float64, str, np.float64, np.float64, bool],
        )
    return vstack(tables, metadata_conflicts="silent")


class PlanetMatchResult:
    """Per-star known-exoplanet cross-match, ``(n_stars,)`` arrays."""

    __slots__ = ("depth", "is_toi", "matched", "name", "period_days")

    def __init__(self, matched, name, period_days, depth, is_toi) -> None:
        self.matched = matched
        self.name = name
        self.period_days = period_days
        self.depth = depth
        self.is_toi = is_toi


def match_known_planets(
    night: MatchedNight, settings: Settings, fetcher: KnownPlanetFetcher | None = None
) -> PlanetMatchResult:
    """Cross-match every master star against :func:`fetch_known_planets`."""
    n = night.n_stars
    matched = np.zeros(n, dtype=bool)
    name = np.full(n, "", dtype=object)
    period = np.full(n, np.nan)
    depth = np.full(n, np.nan)
    is_toi = np.zeros(n, dtype=bool)

    finite = np.isfinite(night.ra) & np.isfinite(night.dec)
    if not np.any(finite):
        return PlanetMatchResult(matched, name, period, depth, is_toi)

    ra_c = float(np.median(night.ra[finite]))
    dec_c = float(np.median(night.dec[finite]))
    radius_deg = _field_radius_deg(night, ra_c, dec_c) + (
        settings.search.known_planet_match_radius_arcsec / 3600.0
    )

    fetch = fetcher if fetcher is not None else fetch_known_planets
    try:
        table = fetch(ra_c, dec_c, radius_deg, settings)
    except Exception:
        logger.warning("known-planet cross-match failed", exc_info=True)
        return PlanetMatchResult(matched, name, period, depth, is_toi)
    if table is None or len(table) == 0:
        return PlanetMatchResult(matched, name, period, depth, is_toi)

    cat_vec = unit_vectors(np.asarray(table[_RA_COL]), np.asarray(table[_DEC_COL]))
    tree = cKDTree(cat_vec)
    star_vec = unit_vectors(night.ra[finite], night.dec[finite])
    radius_rad = np.radians(settings.search.known_planet_match_radius_arcsec / 3600.0)
    chord_radius = 2.0 * np.sin(radius_rad / 2.0)
    dist, idx = tree.query(star_vec, k=1)
    ok = dist <= chord_radius

    idx_finite = np.nonzero(finite)[0]
    matched[idx_finite[ok]] = True
    name[idx_finite[ok]] = np.asarray(table["name"])[idx[ok]]
    period[idx_finite[ok]] = np.asarray(table["period_days"])[idx[ok]]
    depth[idx_finite[ok]] = np.asarray(table["depth"])[idx[ok]]
    is_toi[idx_finite[ok]] = np.asarray(table["is_toi"])[idx[ok]]
    logger.info("known-planet cross-match: %d/%d stars matched", int(matched.sum()), n)
    return PlanetMatchResult(matched, name, period, depth, is_toi)


_GAIA_CHUNK_DEG = 0.3  # a ~1 deg Gaia cone (~2.3M rows) is cut off by the CfA mirror (~60 s)
_GAIA_RETRIES = 5
# each box is widened by this on every side: VizieR boxes leave ~1" gaps between RA neighbours
_GAIA_PAD_DEG = 0.01


def _gaia_chunks(ra_c: float, dec_c: float, radius_deg: float, chunk_deg: float = _GAIA_CHUNK_DEG):
    """``[(ra, dec, side_deg), ...]``: square VizieR boxes (true-angle side <= chunk_deg) tiling
    the cone's bounding square; boxes wholly outside the cone are dropped."""
    n = max(1, int(np.ceil(2.0 * radius_deg / chunk_deg)))
    side = 2.0 * radius_deg / n
    offs = (np.arange(n) + 0.5) * side - radius_deg
    reach = radius_deg + side * np.sqrt(0.5)
    out = []
    for dy in offs:
        dec = dec_c + float(dy)
        cos_dec = max(float(np.cos(np.radians(dec))), 1e-3)
        for dx in offs:
            if np.hypot(dx, dy) <= reach:
                out.append(((ra_c + float(dx) / cos_dec) % 360.0, dec, side))
    return out


#: Cache-file tag. Renamed from ``gaia_neighbours`` when the proper-motion columns were added: the
#: old files lack them and must never be read (neither tag is a prefix of the other, so the
#: superset glob in :func:`_superset_gaia_cache` cannot pick the old files up either).
_GAIA_TAG = "gaia_dr3_pm"
#: An interior box (wholly inside the cone) with fewer rows than this fraction of the median
#: interior box is taken as a truncated mirror reply and re-queried.
_GAIA_MIN_BOX_FRACTION = 0.1


def _angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    v1 = unit_vectors(np.array([ra1]), np.array([dec1]))[0]
    v2 = unit_vectors(np.array([ra2]), np.array([dec2]))[0]
    return float(np.degrees(2.0 * np.arcsin(min(1.0, np.linalg.norm(v1 - v2) / 2.0))))


def _superset_gaia_cache(
    cache_dir: Path, ra_c: float, dec_c: float, radius_deg: float
) -> Path | None:
    """A cached Gaia cone (``gaia_dr3_pm_<ra>_<dec>_<r>.ecsv``) that contains the requested
    cone, the one with the largest margin; ``None`` when there is none. The margin must exceed the
    4-decimal rounding of the cache key (2e-4 deg)."""
    best: tuple[float, Path] | None = None
    prefix = _GAIA_TAG + "_"
    for path in cache_dir.glob(prefix + "*.ecsv"):
        try:
            ra0, dec0, r0 = (float(v) for v in path.stem[len(prefix):].rsplit("_", 2))
        except ValueError:
            continue
        margin = r0 - (_angular_sep_deg(ra_c, dec_c, ra0, dec0) + radius_deg)
        if margin >= 2e-4 and (best is None or margin > best[0]):
            best = (margin, path)
    return None if best is None else best[1]


def _cut_cone(table: Table, ra_c: float, dec_c: float, radius_deg: float) -> Table:
    centre_vec = unit_vectors(np.array([ra_c]), np.array([dec_c]))[0]
    vec = unit_vectors(np.asarray(table[_RA_COL]), np.asarray(table[_DEC_COL]))
    chord = np.linalg.norm(vec - centre_vec, axis=1)
    return table[chord <= 2.0 * np.sin(np.radians(radius_deg) / 2.0)]


def _filled_float(col) -> np.ndarray:
    """A (possibly masked) table column as a float64 array, masked entries as NaN."""
    return np.ma.filled(np.ma.asarray(col).astype(np.float64), np.nan)


def fetch_gaia_neighbours(
    ra_c: float, dec_c: float, radius_deg: float, settings: Settings
) -> Table:
    """Gaia DR3 sources within ``radius_deg``: ``ra_deg``, ``dec_deg`` (epoch J2016.0), ``gaia_id``,
    ``gmag``, and the proper motions ``pmra`` (mas/yr, already multiplied by cos dec, as Gaia
    gives it) and ``pmdec`` (mas/yr), NaN where Gaia has none (2-parameter solutions).

    Queried from ``settings.search.gaia_catalog`` via VizieR. Cached under
    ``settings.search.cache_dir``. Requires ``astroquery``. A cached cone that contains the
    requested one is cut instead of querying VizieR; mirror replies that are empty or far below
    the median box count are re-queried and never cached.
    """
    cache_dir = Path(settings.search.cache_dir).expanduser()

    def _fetch() -> Table:
        superset = _superset_gaia_cache(cache_dir, ra_c, dec_c, radius_deg)
        if superset is not None:
            logger.info(
                "Gaia neighbours: cut from the cached cone %s (no VizieR query)", superset.name
            )
            cached = Table.read(superset, format="ascii.ecsv")
            return _cut_cone(cached, ra_c, dec_c, radius_deg)

        import time

        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.vizier import Vizier

        vizier = Vizier(
            columns=["RA_ICRS", "DE_ICRS", "Source", "Gmag", "pmRA", "pmDE"], row_limit=-1,
            **settings.variable.vizier_kwargs(),
        )

        def _query(centre, **geometry):
            for attempt in range(_GAIA_RETRIES):
                try:
                    # cache=False: astroquery would otherwise cache a bad (empty or truncated)
                    # mirror reply on disk and every retry -- and every later run -- would reread
                    # it; relphot keeps its own ECSV cache of the good, complete cone.
                    res = vizier.query_region(
                        centre, catalog=settings.search.gaia_catalog, cache=False, **geometry
                    )
                    if res is None or len(res) == 0 or len(res[0]) == 0:
                        raise RuntimeError("empty Gaia VizieR reply")
                    return res
                except Exception:
                    if attempt == _GAIA_RETRIES - 1:
                        raise
                    logger.warning(
                        "Gaia VizieR chunk failed (attempt %d), retrying",
                        attempt + 1,
                        exc_info=True,
                    )
                    time.sleep(30.0 * (attempt + 1))

        if abs(dec_c) + radius_deg > 85.0:  # near a pole the box grid is invalid: one cone
            results = [
                _query(SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg), radius=radius_deg * u.deg)
            ]
        else:
            def _box_query(r, d, s):
                return _query(
                    SkyCoord(ra=r * u.deg, dec=d * u.deg),
                    width=(s + 2 * _GAIA_PAD_DEG) * u.deg,
                    height=(s + 2 * _GAIA_PAD_DEG) * u.deg,
                )

            boxes = _gaia_chunks(ra_c, dec_c, radius_deg)
            results = [_box_query(r, d, s) for r, d, s in boxes]
            counts = [len(res[0]) for res in results]
            interior = [
                i for i, (r, d, s) in enumerate(boxes)
                if _angular_sep_deg(ra_c, dec_c, r, d) + s * np.sqrt(2.0) / 2.0 <= radius_deg
            ]
            if len(interior) >= 3:
                med = float(np.median([counts[i] for i in interior]))
                threshold = _GAIA_MIN_BOX_FRACTION * med
                for i in interior:
                    for attempt in range(_GAIA_RETRIES):
                        if counts[i] >= threshold:
                            break
                        logger.warning(
                            "Gaia box %d returned %d rows (median %d): re-querying",
                            i, counts[i], med,
                        )
                        if attempt:
                            time.sleep(30.0 * attempt)
                        results[i] = _box_query(*boxes[i])
                        counts[i] = len(results[i][0])
                    if counts[i] < threshold:
                        raise RuntimeError(
                            f"Gaia box {i} returned {counts[i]} rows, median interior box "
                            f"{med:g}: truncated VizieR reply"
                        )
        parts = [res[0] for res in results if res is not None and len(res) > 0]
        if not parts:
            # a Gaia field is never empty: raise so an empty reply is not cached
            raise RuntimeError("Gaia VizieR query returned no rows")
        table = vstack(parts, metadata_conflicts="silent")
        out = Table()
        out[_RA_COL] = np.asarray(table["RA_ICRS"], dtype=np.float64)
        out[_DEC_COL] = np.asarray(table["DE_ICRS"], dtype=np.float64)
        out["gaia_id"] = np.asarray(table["Source"], dtype=str)
        out["gmag"] = np.asarray(table["Gmag"], dtype=np.float64)
        out["pmra"] = _filled_float(table["pmRA"])
        out["pmdec"] = _filled_float(table["pmDE"])
        _, first = np.unique(out["gaia_id"], return_index=True)  # boxes overlap at their edges
        out = out[np.sort(first)]
        return _cut_cone(out, ra_c, dec_c, radius_deg)  # the original cone

    return _cached(cache_dir, _GAIA_TAG, ra_c, dec_c, radius_deg, _fetch)


def propagate_gaia_positions(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    pmra_masyr: np.ndarray,
    pmdec_masyr: np.ndarray,
    epoch_jyear: float,
    ref_epoch_jyear: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly propagate positions by their proper motion from ``ref_epoch_jyear`` to
    ``epoch_jyear`` (Julian years), returning ``(ra_deg, dec_deg)``.

    ``pmra_masyr`` is ``mu_alpha*`` (already times cos dec, as Gaia gives it) and
    ``pmdec_masyr`` is ``mu_delta``, both in mas/yr. Sources with a non-finite proper motion
    (Gaia 2-parameter solutions) keep their position. RA is wrapped to ``[0, 360)`` and Dec
    clipped to ``[-90, 90]``; ``cos(dec)`` is floored at ``1e-6`` near the poles.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    pmra = np.asarray(pmra_masyr, dtype=np.float64)
    pmdec = np.asarray(pmdec_masyr, dtype=np.float64)
    dt = float(epoch_jyear) - float(ref_epoch_jyear)
    ok = np.isfinite(pmra) & np.isfinite(pmdec)
    cos_dec = np.clip(np.cos(np.radians(dec)), 1e-6, None)
    dra = np.where(ok, pmra, 0.0) * dt / 3.6e6 / cos_dec
    ddec = np.where(ok, pmdec, 0.0) * dt / 3.6e6
    return (ra + dra) % 360.0, np.clip(dec + ddec, -90.0, 90.0)


def _night_epoch_jyear(night: MatchedNight) -> float:
    """Mean of the finite frame ``jd_utc`` as a Julian year; NaN when there is none."""
    jd = np.array(
        [getattr(meta, "jd_utc", np.nan) for meta in night.frame_meta], dtype=np.float64
    )
    jd = jd[np.isfinite(jd)]
    if jd.size == 0:
        return float("nan")
    return 2000.0 + (float(jd.mean()) - 2451545.0) / 365.25


class NeighbourDilutionResult:
    """Per-star nearest-neighbour blend dilution, ``(n_stars,)`` arrays."""

    __slots__ = ("gaia_id", "has_neighbour", "max_dilutable_depth", "neighbour_sep_arcsec")

    def __init__(self, gaia_id, has_neighbour, neighbour_sep_arcsec, max_dilutable_depth) -> None:
        self.gaia_id = gaia_id
        self.has_neighbour = has_neighbour
        self.neighbour_sep_arcsec = neighbour_sep_arcsec
        self.max_dilutable_depth = max_dilutable_depth


def compute_neighbour_dilution(
    night: MatchedNight, settings: Settings, fetcher: GaiaNeighbourFetcher | None = None
) -> NeighbourDilutionResult:
    """For each master star, the maximum transit depth a blended neighbour could dilute to.

    Matches each star to its nearest Gaia DR3 source (within
    ``settings.search.gaia_match_radius_arcsec``), then finds that source's
    own nearest *other* Gaia source within
    ``settings.search.neighbour_radius_arcsec``. ``max_dilutable_depth`` is
    ``r / (1 + r)`` where ``r`` is the neighbour-to-star flux ratio from
    their Gmag difference -- an observed depth below this is achievable by a
    100%-deep eclipse on the neighbour alone, diluted by the star's own flux
    (see ``NEIGHBOUR_BLEND`` in :mod:`relphot.transit_search`).

    The Gaia positions are propagated with their proper motions from
    ``settings.search.gaia_ref_epoch_jyear`` to the night's mean observation epoch (the mean of
    the finite frame ``jd_utc``) before both matches, so a high-proper-motion star is matched
    to its own Gaia source and not to a companion that sits nearer its J2016.0 position. A
    table without ``pmra``/``pmdec`` columns, or a night without a finite frame time, is
    matched unpropagated (with a warning).
    """
    n = night.n_stars
    gaia_id = np.full(n, "", dtype=object)
    has_neighbour = np.zeros(n, dtype=bool)
    sep = np.full(n, np.nan)
    max_depth = np.full(n, np.nan)

    finite = np.isfinite(night.ra) & np.isfinite(night.dec)
    if not np.any(finite):
        return NeighbourDilutionResult(gaia_id, has_neighbour, sep, max_depth)

    ra_c = float(np.median(night.ra[finite]))
    dec_c = float(np.median(night.dec[finite]))
    radius_deg = _field_radius_deg(night, ra_c, dec_c) + (
        settings.search.neighbour_radius_arcsec / 3600.0
    )

    fetch = fetcher if fetcher is not None else fetch_gaia_neighbours
    try:
        table = fetch(ra_c, dec_c, radius_deg, settings)
    except Exception:
        logger.warning("Gaia neighbour cross-match failed", exc_info=True)
        return NeighbourDilutionResult(gaia_id, has_neighbour, sep, max_depth)
    if table is None or len(table) < 2:
        return NeighbourDilutionResult(gaia_id, has_neighbour, sep, max_depth)

    gaia_ra = np.asarray(table[_RA_COL], dtype=np.float64)
    gaia_dec = np.asarray(table[_DEC_COL], dtype=np.float64)
    ref_epoch = settings.search.gaia_ref_epoch_jyear
    epoch = _night_epoch_jyear(night)
    has_pm = "pmra" in table.colnames and "pmdec" in table.colnames
    if has_pm and np.isfinite(epoch):
        pmra = np.asarray(table["pmra"], dtype=np.float64)
        pmdec = np.asarray(table["pmdec"], dtype=np.float64)
        gaia_ra, gaia_dec = propagate_gaia_positions(
            gaia_ra, gaia_dec, pmra, pmdec, epoch, ref_epoch
        )
        logger.info(
            "Gaia positions propagated from J%.1f to J%.3f (%d of %d sources with pm)",
            ref_epoch, epoch, int(np.count_nonzero(np.isfinite(pmra) & np.isfinite(pmdec))),
            len(table),
        )
    else:
        logger.warning(
            "Gaia positions not propagated to the observation epoch (%s); matching at J%.1f",
            "no proper motions in the Gaia table" if not has_pm else "no finite frame jd_utc",
            ref_epoch,
        )
    gaia_vec = unit_vectors(gaia_ra, gaia_dec)
    gaia_gmag = np.asarray(table["gmag"], dtype=np.float64)
    gaia_tree = cKDTree(gaia_vec)

    # Match master stars to their own Gaia counterpart.
    star_vec = unit_vectors(night.ra[finite], night.dec[finite])
    match_radius_rad = np.radians(settings.search.gaia_match_radius_arcsec / 3600.0)
    match_chord = 2.0 * np.sin(match_radius_rad / 2.0)
    dist_own, idx_own = gaia_tree.query(star_vec, k=1)
    own_ok = dist_own <= match_chord

    # Each Gaia source's own nearest *other* Gaia source.
    neigh_radius_rad = np.radians(settings.search.neighbour_radius_arcsec / 3600.0)
    neigh_chord = 2.0 * np.sin(neigh_radius_rad / 2.0)
    dist2, idx2 = gaia_tree.query(gaia_vec, k=2)
    neigh_dist = dist2[:, 1]
    neigh_idx = idx2[:, 1]
    neigh_ok = neigh_dist <= neigh_chord

    idx_finite = np.nonzero(finite)[0]
    for local_i, star_i in enumerate(idx_finite):
        if not own_ok[local_i]:
            continue
        g = idx_own[local_i]
        gaia_id[star_i] = str(table["gaia_id"][g])
        if not neigh_ok[g]:
            continue
        neighbour = neigh_idx[g]
        delta_gmag = gaia_gmag[neighbour] - gaia_gmag[g]
        if not np.isfinite(delta_gmag):
            continue
        ratio = 10.0 ** (-0.4 * delta_gmag)  # neighbour_flux / star_flux
        has_neighbour[star_i] = True
        theta = 2.0 * np.arcsin(np.clip(neigh_dist[g] / 2.0, 0.0, 1.0))
        sep[star_i] = np.degrees(theta) * 3600.0
        max_depth[star_i] = ratio / (1.0 + ratio)

    logger.info(
        "neighbour dilution: %d/%d stars have a Gaia neighbour", int(has_neighbour.sum()), n
    )
    return NeighbourDilutionResult(gaia_id, has_neighbour, sep, max_depth)


def _field_radius_deg(night: MatchedNight, ra_c: float, dec_c: float) -> float:
    """Angular radius from ``(ra_c, dec_c)`` covering every finite-position star."""
    finite = np.isfinite(night.ra) & np.isfinite(night.dec)
    if not np.any(finite):
        return 0.0
    field_vec = unit_vectors(np.array([ra_c]), np.array([dec_c]))[0]
    star_vec = unit_vectors(night.ra[finite], night.dec[finite])
    chord = np.linalg.norm(star_vec - field_vec, axis=1)
    max_chord = float(np.max(chord)) if chord.size else 0.0
    return float(np.degrees(2.0 * np.arcsin(np.clip(max_chord / 2.0, 0.0, 1.0))))


def is_disqualifying_variable_type(var_type: str, settings: Settings) -> bool:
    """Whether a catalogue variability-type string rules out transit candidacy.

    ``var_type`` may combine several ``|``-separated tokens (VSX/Gaia
    convention); disqualifying when *any* token contains (case-insensitive)
    one of ``settings.search.disqualifying_variable_types``. An empty or
    unrecognised type string is never disqualifying.
    """
    if not var_type:
        return False
    tokens = [tok.strip().upper() for tok in var_type.split("|") if tok.strip()]
    keywords = [kw.upper() for kw in settings.search.disqualifying_variable_types]
    return any(kw in tok for tok in tokens for kw in keywords)
