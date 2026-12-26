"""Drift guard: the skill mirror must stay in sync with the source package.

The generated mirror at ``skills/kulitekan/scripts/kulitekan`` is produced by
``scripts/generate_skill.py``.  This test fails when the two trees diverge,
forcing regeneration before commit.
"""

import filecmp
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "kulitekan"
DST_PKG = REPO_ROOT / "skills" / "kulitekan" / "scripts" / "kulitekan"
GEN_SCRIPT = REPO_ROOT / "scripts" / "generate_skill.py"


def test_skill_mirror_is_in_sync():
    assert DST_PKG.is_dir(), "generated skill mirror missing — run scripts/generate_skill.py"

    src_files = {p.name for p in SRC_PKG.glob("*.py")}
    dst_files = {p.name for p in DST_PKG.glob("*.py")}

    missing_in_dst = src_files - dst_files
    stale_in_dst = dst_files - src_files

    assert not missing_in_dst, (
        f"skill mirror missing {sorted(missing_in_dst)} — run scripts/generate_skill.py"
    )
    assert not stale_in_dst, (
        f"skill mirror has stale {sorted(stale_in_dst)} — run scripts/generate_skill.py"
    )

    for name in sorted(src_files):
        same = filecmp.cmp(SRC_PKG / name, DST_PKG / name, shallow=False)
        assert same, f"skill mirror drifted for {name} — run scripts/generate_skill.py"


def test_generate_skill_script_exists():
    assert GEN_SCRIPT.is_file(), "scripts/generate_skill.py not found"
