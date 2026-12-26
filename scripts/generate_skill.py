#!/usr/bin/env python3
"""Regenerate the KuliTekan agent skill from the source tree.

The skill bundle at ``skills/kulitekan`` contains:

* ``SKILL.md``              – hand-written skill manifest (not overwritten)
* ``references/``           – hand-written reference docs (not overwritten)
* ``scripts/kulitekan_run.py`` – hand-written runner stub (not overwritten)
* ``scripts/kulitekan/``  – **generated mirror** of ``src/kulitekan`` (overwritten)

Run this script after any change to ``src/kulitekan`` to keep the mirror
in sync.  The mirror is a full copy of every ``.py`` file; ``__pycache__``
is excluded.

Usage::

    python3 scripts/generate_skill.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG  = REPO_ROOT / "src" / "kulitekan"
DST_PKG  = REPO_ROOT / "skills" / "kulitekan" / "scripts" / "kulitekan"


def generate() -> int:
    if not SRC_PKG.is_dir():
        print(f"ERROR: source package not found at {SRC_PKG}", file=sys.stderr)
        return 1

    # Remove the generated mirror (keep hand-written files)
    if DST_PKG.exists():
        shutil.rmtree(DST_PKG)
    DST_PKG.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for py in sorted(SRC_PKG.glob("*.py")):
        dst = DST_PKG / py.name
        shutil.copy2(py, dst)
        copied.append(py.name)

    print(f"Generated {len(copied)} files -> {DST_PKG.relative_to(REPO_ROOT)}")
    print("  " + "\n  ".join(copied))
    return 0


if __name__ == "__main__":
    sys.exit(generate())
