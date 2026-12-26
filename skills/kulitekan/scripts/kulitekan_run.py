#!/usr/bin/env python3
"""Standalone zero-dependency runner for the KuliTekan skill & MCP server.

Works both inside the full repository (`src/kulitekan`) and when `skills/kulitekan`
is installed standalone via `npx skills add mulqizamzam/kulitekan`.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_SRC = HERE.parents[2] / "src"

if (HERE / "kulitekan").is_dir():
    sys.path.insert(0, str(HERE))
elif (REPO_SRC / "kulitekan").is_dir():
    sys.path.insert(0, str(REPO_SRC))

from kulitekan.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
