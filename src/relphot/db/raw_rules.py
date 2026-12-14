"""Manual and marker dispositions of the raw-data inventory (``relphot.raw_rule``, schema v17).

A rule says why a set of science frames was left out: a whole night (``night_unusable``), a field
(``field_unusable``), a block of a night (``block_skipped``, with a time bound) or a judgement
(``too_sparse``, ``too_bad_quality``, ``other``). Rules are set from the command line
(``relphot db raw-rule add|list|rm``); a ``<TEL>/reduced/<night>/UNUSABLE.txt`` file becomes a
``source = 'marker'`` rule when ``relphot db scan-raw`` finds it. After any change the frames'
``status`` is recomputed (:func:`relphot.db.scan_raw.recompute_status`).
"""

from __future__ import annotations

import psycopg

from relphot.db.raw_profiles import FRAME_TYPES
from relphot.db.raw_status import Rule
from relphot.exceptions import RelphotError

__all__ = [
    "RULE_REASONS",
    "add_rule",
    "list_rules",
    "load_rules",
    "remove_rule",
    "sync_marker_rule",
]

RULE_REASONS = (
    "night_unusable",
    "field_unusable",
    "block_skipped",
    "too_sparse",
    "too_bad_quality",
    "other",
)

_COLUMNS = (
    "rule_id, archive, night_label, object, frame_type, date_obs_from, date_obs_to, reason, "
    "note, source, active"
)


def _row_to_rule(row: tuple) -> Rule:
    return Rule(
        rule_id=row[0], archive=row[1], night_label=row[2], object=row[3], frame_type=row[4],
        date_obs_from=row[5], date_obs_to=row[6], reason=row[7], note=row[8], source=row[9],
        active=row[10],
    )


def load_rules(conn: psycopg.Connection, *, only_active: bool = True) -> list[Rule]:
    """The rules, oldest first (the first matching rule explains a frame)."""
    sql = f"SELECT {_COLUMNS} FROM relphot.raw_rule"
    if only_active:
        sql += " WHERE active"
    with conn.cursor() as cur:
        cur.execute(sql + " ORDER BY rule_id")
        return [_row_to_rule(row) for row in cur.fetchall()]


def list_rules(conn: psycopg.Connection) -> list[Rule]:
    """Every rule, active or not."""
    return load_rules(conn, only_active=False)


def add_rule(conn: psycopg.Connection, rule: Rule) -> int:
    """Insert a manual rule; returns its ``rule_id``. Raises :class:`RelphotError` on bad input."""
    if rule.reason not in RULE_REASONS:
        msg = f"unknown reason {rule.reason!r}; use one of {', '.join(RULE_REASONS)}"
        raise RelphotError(msg)
    if rule.frame_type is not None and rule.frame_type not in FRAME_TYPES:
        msg = f"unknown frame type {rule.frame_type!r}; use one of {', '.join(FRAME_TYPES)}"
        raise RelphotError(msg)
    if not rule.note.strip():
        msg = "a rule needs a note (the reason in words)"
        raise RelphotError(msg)
    if (
        rule.night_label is None
        and rule.object is None
        and rule.date_obs_from is None
        and rule.date_obs_to is None
    ):
        msg = "a rule must restrict the night, the object or the time (it would cover every frame)"
        raise RelphotError(msg)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.raw_rule (archive, night_label, object, frame_type, "
            "date_obs_from, date_obs_to, reason, note, source) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'manual') RETURNING rule_id",
            (
                rule.archive, rule.night_label, rule.object, rule.frame_type,
                rule.date_obs_from, rule.date_obs_to, rule.reason, rule.note.strip(),
            ),
        )
        (rule_id,) = cur.fetchone()
    conn.commit()
    return int(rule_id)


def remove_rule(conn: psycopg.Connection, rule_id: int) -> bool:
    """Delete a rule (the frames it excluded return to their evidence-based status)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM relphot.raw_rule WHERE rule_id = %s", (rule_id,))
        removed = cur.rowcount > 0
    conn.commit()
    return removed


def sync_marker_rule(
    conn: psycopg.Connection, archive: str, night_label: str, note: str | None
) -> None:
    """Make the night's ``UNUSABLE.txt`` marker rule match the file.

    Created or updated with the file's first line as the note; deleted when the file is gone
    (``note`` is None). The caller commits.
    """
    with conn.cursor() as cur:
        if note is None:
            cur.execute(
                "DELETE FROM relphot.raw_rule "
                "WHERE source = 'marker' AND archive = %s AND night_label = %s",
                (archive, night_label),
            )
            return
        cur.execute(
            "INSERT INTO relphot.raw_rule (archive, night_label, frame_type, reason, note, source) "
            "VALUES (%s, %s, 'science', 'night_unusable', %s, 'marker') "
            "ON CONFLICT (archive, night_label) WHERE source = 'marker' "
            "DO UPDATE SET note = EXCLUDED.note, active = true",
            (archive, night_label, note),
        )
