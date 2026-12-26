"""Lossless Content-Addressed KuliTekan Vault, Single-Version Whiteboard, and Clean-Room Branching.

Module layout
=============

* ``_constants``  – guard constants, ReDoS guard, secret-redaction, ``FoldResult``
* ``_fold_core``  – fold / unfold / search / restore / slot I/O / label index
* ``board``       – living whiteboard (single-version, delta-capable)
* ``branch``      – clean-room trial-and-error quarantine
* ``telemetry``   – prune, stats, budget, handoff capsule
* ``vault`` (this file) – path resolution, locking, ledger I/O, and the
  ``KuliTekanVault`` class that composes all mixins above.

All public names previously exported from ``kulitekan.vault`` remain
importable from this module for backward compatibility.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .tokenizer import count_tokens, tokenizer_backend

# Re-export every name that external modules or tests import from
# ``kulitekan.vault`` so the public API surface is unchanged.
from ._constants import (  # noqa: F401
    MAX_FOLD_BYTES,
    MAX_UNFOLD_LINES,
    MAX_UNFOLD_LINE_CHARS,
    MAX_SEARCH_LINE_CHARS,
    MAX_REGEX_LINE_CHARS,
    MAX_SEARCH_SECONDS,
    DEFAULT_MAX_VAULT_BYTES,
    DEFAULT_FOCUS_MAX_LINES,
    BOARD_SNAPSHOT_KEEP,
    SLOT_ID_RE,
    _has_nested_quantifier,
    redact_secrets_text,
    FoldResult,
)
from .board import _BoardMixin
from .branch import _BranchMixin
from ._fold_core import _FoldMixin
from .telemetry import _TelemetryMixin

_PROJECT_MARKERS = (".git", ".kulitekan", "pyproject.toml", "package.json", "Cargo.toml", "go.mod")


def _path_is_system_or_install(resolved: Path) -> bool:
    if resolved == Path(resolved.anchor):
        return True
    norm = str(resolved).replace("\\", "/")
    low = norm.lower().rstrip("/")
    if (
        "/appdata/local/programs" in low
        or "/program files/" in low
        or low.endswith("/program files")
        or "/program files (x86)/" in low
        or low.endswith("/program files (x86)")
        or "/windows/system32" in low
        or "/windows/syswow64" in low
    ):
        return True
    for posix_root in ("/applications", "/usr", "/system"):
        if low == posix_root or low.startswith(posix_root + "/"):
            return True
    return False


def _is_system_or_install_dir(path: Path) -> bool:
    """Return True if `path` (or its symlink/junction target) is a root or OS/program/IDE dir."""
    try:
        logical = Path(os.path.abspath(path))
        real = Path(os.path.realpath(path))
    except OSError:
        return True
    return _path_is_system_or_install(logical) or _path_is_system_or_install(real)


def _default_user_vault_dir() -> Path:
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(local_app) / "kulitekan").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Caches" / "kulitekan").resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "kulitekan").resolve()


def resolve_vault_dir(
    root_dir: str | Path | None = None,
    *,
    prefer_user_dir: bool = False,
) -> Path:
    """Resolve the vault directory with safe fallback away from read-only/system/IDE dirs.

    Priority:
      1) Explicit `root_dir` (`--dir`)
      2) `KULITEKAN_DIR` environment variable
      3) `Path.cwd() / ".kulitekan"` ONLY if `cwd` is writable, not inside a system/program/IDE
         install directory, and (when `prefer_user_dir=True`) contains a project marker.
      4) OS user cache/app-data directory fallback.
    """
    if root_dir is not None and str(root_dir).strip():
        return Path(root_dir).expanduser().resolve()
    env_dir = os.environ.get("KULITEKAN_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()

    try:
        cwd = Path.cwd().resolve()
    except OSError:
        return _default_user_vault_dir()

    if not _is_system_or_install_dir(cwd) and os.access(cwd, os.W_OK):
        existing = cwd / ".kulitekan"
        existing_ok = (not existing.exists()) or os.access(existing, os.W_OK)
        if existing_ok:
            if not prefer_user_dir or any((cwd / marker).exists() for marker in _PROJECT_MARKERS):
                return existing.resolve()

    return _default_user_vault_dir()


class KuliTekanVault(_FoldMixin, _BoardMixin, _BranchMixin, _TelemetryMixin):
    """Persistent local store backing KuliTekan's 4 lossless context primitives.

    Composes the fold/ingest/recall/search primitives (``_fold_core``), the
    living whiteboard (``board``), the clean-room branch quarantine
    (``branch``), and the telemetry suite (``telemetry``) around a shared
    constructor, directory layout, locking primitives, and ledger I/O.
    """

    def __init__(
        self,
        root_dir: str | Path | None = None,
        min_fold_tokens: int = 140,
        max_vault_bytes: int | None = None,
        redact_secrets: bool | None = None,
    ) -> None:
        self.root = resolve_vault_dir(root_dir)
        self.slots_dir = self.root / "slots"
        self.boards_dir = self.root / "boards"
        self.branches_dir = self.root / "branches"
        self.ledger_path = self.root / "ledger.json"
        self.min_fold_tokens = min_fold_tokens
        if redact_secrets is None:
            self.redact_secrets = os.environ.get("KULITEKAN_REDACT_SECRETS", "").strip().lower() in ("1", "true", "yes")
        else:
            self.redact_secrets = bool(redact_secrets)
        if max_vault_bytes is None:
            env_cap = os.environ.get("KULITEKAN_MAX_VAULT_BYTES")
            try:
                self.max_vault_bytes = int(env_cap) if env_cap is not None else DEFAULT_MAX_VAULT_BYTES
            except ValueError:
                self.max_vault_bytes = DEFAULT_MAX_VAULT_BYTES
        else:
            self.max_vault_bytes = max(0, int(max_vault_bytes))
        self._lock_state = threading.local()
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        self.boards_dir.mkdir(parents=True, exist_ok=True)
        self.branches_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass
        gitignore = self.root / ".gitignore"
        if not gitignore.exists():
            try:
                gitignore.write_text(
                    "# KuliTekan vault: payloads may contain secrets or customer data.\n"
                    "*\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        if not self.ledger_path.exists():
            with self._write_lock():
                if not self.ledger_path.exists():
                    self._save_ledger(self._default_ledger())

    # ------------------------------------------------------------------
    # Crash- and concurrency-safety primitives
    # ------------------------------------------------------------------

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        """Write via temp file + os.replace so a crash never leaves half a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".part")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(6):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.02)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @contextmanager
    def _write_lock(self, timeout: float = 10.0) -> Iterator[None]:
        """Cross-process lock so parallel MCP/tool calls cannot lose ledger updates.

        Re-entrant per thread. Without this, any public method that held the lock and then
        called another one (`board_set` -> `_ledger_update`, `board_patch` -> `board_set`)
        waited on its own lock file and died with a 10s TimeoutError.
        """
        depth = getattr(self._lock_state, "depth", 0)
        if depth:
            self._lock_state.depth = depth + 1
            try:
                yield
            finally:
                self._lock_state.depth = depth
            return

        lock_path = self.root / ".lock"
        deadline = time.monotonic() + timeout
        fh = None
        owner: tuple[int, int] | None = None
        while True:
            try:
                fh = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                st = os.fstat(fh)
                owner = (st.st_dev, st.st_ino)
                break
            except (FileExistsError, PermissionError):
                # Windows raises PermissionError while a concurrent unlink is delete-pending.
                # Also reclaim a lock abandoned by a crashed process. Reclaim renames the stale
                # lock aside (atomic) instead of unlinking the path: unlinking let a second
                # process delete the live holder's lock after a reclaim, putting three
                # processes in the critical section at once.
                try:
                    if time.time() - lock_path.stat().st_mtime > 30:
                        stale = self.root / f".lock.stale.{os.getpid()}.{time.time_ns()}"
                        os.replace(lock_path, stale)
                        stale.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"KuliTekan vault lock timeout at {lock_path}")
                time.sleep(0.02)
        self._lock_state.depth = 1
        try:
            yield
        finally:
            self._lock_state.depth = 0
            if fh is not None:
                os.close(fh)
            try:
                cur = lock_path.stat()
                # Only release the lock file this acquisition created. If a stale-reclaim
                # renamed it away and someone else owns the path now, leave theirs alone.
                if owner is None or (cur.st_dev, cur.st_ino) == owner:
                    lock_path.unlink(missing_ok=True)
            except OSError:
                pass

    @contextmanager
    def _ledger_update(self) -> Iterator[dict[str, Any]]:
        """Read-modify-write the ledger atomically under the vault lock."""
        with self._write_lock():
            ledger = self._load_ledger()
            yield ledger
            self._save_ledger(ledger)

    @staticmethod
    def _default_ledger() -> dict[str, Any]:
        now = time.time()
        return {
            "created_at": now,
            "last_turn_at": now,
            "last_api_call_at": 0.0,
            "tokenizer": tokenizer_backend(),
            "folds_count": 0,
            "cached_ref_folds": 0,
            "unfolds_count": 0,
            "searches_count": 0,
            "raw_tokens_ingested": 0,
            "folded_tokens_emitted": 0,
            "delta_folds_count": 0,
            "unfold_tokens_spent": 0,
            "search_tokens_spent": 0,
            "board_updates": 0,
            "board_tokens_avoided": 0,
            "board_tokens_spent": 0,
            "branches_resolved": 0,
            "branch_tokens_quarantined": 0,
            "branch_tokens_spent": 0,
        }

    def _load_ledger(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return self._default_ledger()
        try:
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except Exception:
            return self._default_ledger()
        if not isinstance(data, dict):
            return self._default_ledger()
        # An older or partially written ledger must not crash every later command with
        # KeyError: fill missing counters from the defaults and keep what is on disk.
        merged = self._default_ledger()
        merged.update(data)
        return merged

    def _save_ledger(self, ledger: dict[str, Any]) -> None:
        ledger["tokenizer"] = tokenizer_backend()
        self._atomic_write(self.ledger_path, json.dumps(ledger, indent=2))

    def touch_turn(self, timestamp: float | None = None) -> None:
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = timestamp if timestamp is not None else time.time()

    # -------------------------------------------------------------------------
