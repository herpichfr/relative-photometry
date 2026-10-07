"""scripts/psf/frames_for_relphot.py and its use in psf_night.sh step_relphot.

The shell step cannot run without the 574-frame night, so it is checked at string level plus
``bash -n``; the helper that decides the frame list is run for real on a synthetic ``psf/``
directory.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "psf"
HELPER = SCRIPTS / "frames_for_relphot.py"

_spec = importlib.util.spec_from_file_location("frames_for_relphot", HELPER)
frames_for_relphot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frames_for_relphot)

STEMS = [f"2025-09-10-00-{i:02d}-00_ROBO43-WASP-4b-V-Bessell_{i:04d}" for i in range(8)]


def _night(tmp_path: Path, fails: list[str], ok: bool = True, counts: int | None = None):
    psf = tmp_path / "psf"
    psf.mkdir()
    for s in STEMS:
        (psf / f"{s}_proc.fits").write_text("")
        (psf / f"{s}_proc_forced_catalog.csv").write_text("")
    lines = [f"{len(STEMS)} frames, {len(fails)} frame-level failures, 1234 source-epochs"]
    lines += [f"frame_fail: {s}" for s in fails]
    lines += ["per-bit counts (source-epochs, fraction):", "   16 hot pixel   92205 0.5844"]
    if ok:
        lines.append(f"FINALIZE_OK frames={len(STEMS)} frame_fail={len(fails)}")
    log = tmp_path / "finalize.log"
    log.write_text("\n".join(lines) + "\n")
    counts_json = tmp_path / "psf_flag_counts.json"
    counts_json.write_text(json.dumps({"frames": len(STEMS),
                                       "frame_fail": len(fails) if counts is None else counts}))
    return psf, log, counts_json


def _run(psf, log, tmp_path, *extra):
    return subprocess.run(
        [sys.executable, str(HELPER), str(psf), str(log), str(tmp_path / "files.txt"),
         str(tmp_path / "left.txt"), *extra],
        capture_output=True, text=True, check=False,
    )


def test_frame_fail_frames_are_left_out_and_listed(tmp_path) -> None:
    fails = [STEMS[2], STEMS[5]]
    psf, log, counts = _night(tmp_path, fails)
    res = _run(psf, log, tmp_path, "--counts-json", str(counts))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "FRAMES total=8 left_out=2 used=6"
    files = (tmp_path / "files.txt").read_text().splitlines()
    assert files == [str(psf / f"{s}_proc.fits") for s in STEMS if s not in fails]
    assert (tmp_path / "left.txt").read_text().splitlines() == fails
    # the shell's count check: NF - nfail
    assert len(files) == len(STEMS) - len((tmp_path / "left.txt").read_text().splitlines())


def test_night_without_frame_fail_lists_every_frame_in_ls_order(tmp_path) -> None:
    psf, log, counts = _night(tmp_path, [])
    res = _run(psf, log, tmp_path, "--counts-json", str(counts))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "FRAMES total=8 left_out=0 used=8"
    assert (tmp_path / "files.txt").read_text().splitlines() == [
        str(psf / f"{s}_proc.fits") for s in STEMS
    ]
    assert (tmp_path / "left.txt").read_text() == ""


@pytest.mark.parametrize("case", ["no_finalize_ok", "unknown_stem", "counts_disagree"])
def test_inconsistent_inputs_fail_and_write_nothing(tmp_path, case) -> None:
    kwargs = {"no_finalize_ok": {"ok": False}, "counts_disagree": {"counts": 3}}.get(case, {})
    fails = ["2099-01-01-00-00-00_ROBO43-X_0000"] if case == "unknown_stem" else [STEMS[1]]
    psf, log, counts = _night(tmp_path, fails, **kwargs)
    res = _run(psf, log, tmp_path, "--counts-json", str(counts))
    assert res.returncode == 1
    assert "frames_for_relphot:" in res.stderr
    assert not (tmp_path / "files.txt").exists() and not (tmp_path / "left.txt").exists()


def test_helper_functions_parse_the_real_finalize_log_format() -> None:
    text = (
        "574 frames, 2 frame-level failures, 157722 source-epochs\n"
        "frame_fail: 2025-09-10-01-31-16_ROBO43-WASP-4b-V-Bessell_0154\n"
        "frame_fail: 2025-09-10-02-05-05_ROBO43-WASP-4b-V-Bessell_0218\n"
        "FINALIZE_OK frames=574 frame_fail=2\n"
    )
    assert frames_for_relphot.frame_fail_stems(text) == [
        "2025-09-10-01-31-16_ROBO43-WASP-4b-V-Bessell_0154",
        "2025-09-10-02-05-05_ROBO43-WASP-4b-V-Bessell_0218",
    ]
    assert frames_for_relphot.frame_fail_stems("frame_fail: x\n") is None


def test_psf_night_step_relphot_uses_the_helper_and_the_nf_minus_nfail_count() -> None:
    sh = (SCRIPTS / "psf_night.sh").read_text()
    step = sh[sh.index("step_relphot() {"): sh.index("step_sync_relphot() {")]
    assert 'frames_for_relphot.py" "$PERM/psf" "$fin" files_psf.txt frames_left_out.txt' in step
    assert '-eq $((NF - nfail))' in step
    assert 'ls "$PERM"/psf/*_proc.fits > files_psf.txt' not in step
    assert 'relphot without $nfail frame_fail frame(s)' in step
    # the other steps still count every frame: the frame_fail frames keep their catalogues and links
    assert sh.count('-eq "$NF"') >= 4
    syntax = subprocess.run(["bash", "-n", str(SCRIPTS / "psf_night.sh")], check=False)
    assert syntax.returncode == 0


def test_psf_redo_step_relphot_uses_the_helper_and_the_nf_minus_nfail_count() -> None:
    sh = (SCRIPTS / "psf_redo.sh").read_text()
    step = sh[sh.index("step_relphot() {"): sh.index("step_swap_relphot() {")]
    assert 'frames_for_relphot.py" "$PERM/psf" "$fin" files_psf.txt frames_left_out.txt' in step
    assert '--counts-json "$PERM/psf/psf_flag_counts.json"' in step
    assert '-eq $((NF - nfail))' in step
    assert 'ls "$PERM"/psf/*_proc.fits > files_psf.txt' not in step
    assert 'relphot without $nfail frame_fail frame(s)' in step
    # staged finalize.log first (refit / refinalize), the permanent one otherwise (relphot mode)
    assert 'fin=$STG/psf/psf_work/log/finalize.log' in step
    assert '[ -f "$fin" ] || fin=$PERM/psf/psf_work/log/finalize.log' in step
    # the helper call precedes the relphot chain
    assert step.index("frames_for_relphot.py") < step.index("relphot ingest")
    # every other step still counts every frame
    assert sh.count('-eq "$NF"') >= 3
    syntax = subprocess.run(["bash", "-n", str(SCRIPTS / "psf_redo.sh")], check=False)
    assert syntax.returncode == 0


def test_finalize_flag_mapping_header_mentions_the_bit16_relaxation() -> None:
    src = (SCRIPTS / "finalize.py").read_text()
    assert "relphot masks FLAGS & 252" in src
    assert "unguided-ROBO43 flag relaxation (relphot [flag_relax], default relax_bits 16), bit 16 does not mask the epoch and is stored as an advisory flag" in src
