"""Shared helpers of the cadence-test scripts (scripts/cadence/): paths, safety checks, DSNs.

Nothing here writes anywhere. DSNs: the production DSN is only ever used for read-only SELECTs
(``ro_connect``); the scratch databases are relphot_cadence_ref and relphot_cadence_c90.
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse, urlunparse

ROOT = Path("/ssdsto1/data/tmp/test_cadence")
SMOKE_ROOT = Path("/ssdsto1/data/mnt/cadence_smoke")
SAFE_OUT_ROOTS = (ROOT, SMOKE_ROOT)
PROD_REDUCED = Path("/mnt/sto01/ROBO43/reduced")
PROD_RAW = Path("/mnt/sto01/ROBO43/raw")
ENV_FILE = Path("~/.config/relphot/relphotdb.env").expanduser()

NIGHTS = ("20250909", "20250911")
#: light-curve stem of the production run of each night (the synthetic run adds "_c90")
STEMS = {"20250909": "wasp4_psf", "20250911": "wasp145_psf"}
SCRATCH_DBS = {"ref": "relphot_cadence_ref", "c90": "relphot_cadence_c90"}


def read_env_value(key: str, path: Path = ENV_FILE) -> str | None:
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, _, value = line.partition("=")
                if name.strip() == key:
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                        value = value[1:-1]
                    return value
    except OSError:
        return None
    return None


def prod_dsn() -> str:
    """The production DSN (RELPHOT_DB_DSN): ONLY for read-only SELECTs (see ro_connect)."""
    dsn = os.environ.get("RELPHOT_DB_DSN") or read_env_value("RELPHOT_DB_DSN")
    if not dsn:
        raise RuntimeError("no production DSN (RELPHOT_DB_DSN)")
    return dsn


def with_dbname(dsn: str, dbname: str) -> str:
    u = urlparse(dsn)
    return urlunparse(u._replace(path="/" + dbname))


def scratch_dsn(which: str) -> str:
    """Owner DSN of a scratch database ('ref' or 'c90')."""
    return with_dbname(prod_dsn(), SCRATCH_DBS[which])


def dbname_of(dsn: str) -> str:
    return urlparse(dsn).path.lstrip("/")


def assert_scratch_dsn(dsn: str) -> None:
    """Refuse any DSN that is not one of the two scratch databases (guards every db command)."""
    if dbname_of(dsn) not in SCRATCH_DBS.values():
        raise RuntimeError(f"refusing: {dbname_of(dsn)!r} is not a scratch database")


def ro_connect(dsn: str):
    """A psycopg connection that cannot write (read-only session)."""
    import psycopg

    conn = psycopg.connect(dsn)
    conn.read_only = True
    return conn


def assert_safe_out(path: Path | str) -> Path:
    """Resolve an output path and refuse anything outside the scratch roots (never /mnt/sto01)."""
    p = Path(path).resolve()
    if not any(p == r or r in p.parents for r in SAFE_OUT_ROOTS):
        raise RuntimeError(f"refusing to write outside {[str(r) for r in SAFE_OUT_ROOTS]}: {p}")
    return p


def run_dir(root: Path | str, night: str, run: str) -> Path:
    """<root>/<night>/<run>/relphot, run = 'ref' (validation) or 'c90'."""
    return Path(root) / night / run / "relphot"


def run_stem(night: str, run: str) -> str:
    return STEMS[night] + ("_c90" if run == "c90" else "")
