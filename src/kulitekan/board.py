"""KuliTekan living-whiteboard mixin (single-version, delta-capable).

Merged into KuliTekanVault via multiple inheritance.
Provides: board_set, board_set_file, board_patch, board_get, list_boards.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from pathlib import Path
from typing import Any

from .tokenizer import count_tokens
from ._constants import (
    BOARD_SNAPSHOT_KEEP,
    redact_secrets_text,
)


class _BoardMixin:
    def board_set_file(
        self,
        name: str,
        path: str | Path,
        note: str = "",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Update a whiteboard directly from a file on disk without re-sending the full draft in chat."""
        content, _ = self._read_bounded_file(path)
        return self.board_set(name=name, content=content, note=note, timestamp=timestamp)

    def board_patch(
        self,
        name: str,
        old_text: str,
        new_text: str,
        note: str = "",
        replace_all: bool = False,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Apply a targeted replacement atomically (the read and the write share one lock)."""
        with self._write_lock():
            return self._board_patch_unlocked(
                name=name,
                old_text=old_text,
                new_text=new_text,
                note=note,
                replace_all=replace_all,
                timestamp=timestamp,
            )

    def _board_patch_unlocked(
        self,
        name: str,
        old_text: str,
        new_text: str,
        note: str = "",
        replace_all: bool = False,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Apply a targeted text replacement to an existing whiteboard without re-sending the full draft."""
        if not old_text:
            raise ValueError("old_text must be non-empty for board patch.")
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "default"
        path = self.boards_dir / f"{slug}.json"
        if not path.exists():
            raise FileNotFoundError(f"Whiteboard '{name}' does not exist.")
        board = json.loads(path.read_text(encoding="utf-8"))
        current = str(board["current_content"])
        count = current.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in whiteboard '{slug}'.")
        if count > 1 and not replace_all:
            raise ValueError(
                f"old_text matched {count} times in whiteboard '{slug}'; include more context or pass replace_all=true."
            )
        updated = current.replace(old_text, new_text) if replace_all else current.replace(old_text, new_text, 1)
        return self._board_set_unlocked(name=slug, content=updated, note=note or "patched", timestamp=timestamp)

    def board_set(
        self,
        name: str,
        content: str,
        note: str = "",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Store or update a whiteboard atomically (lock held across read-modify-write)."""
        with self._write_lock():
            return self._board_set_unlocked(name=name, content=content, note=note, timestamp=timestamp)

    def _board_set_unlocked(
        self,
        name: str,
        content: str,
        note: str = "",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Store or update a single-version living artifact so old drafts don't stack in chat."""
        if self.redact_secrets:
            content, _ = redact_secrets_text(content)
        now = timestamp if timestamp is not None else time.time()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "default"
        path = self.boards_dir / f"{slug}.json"
        new_tokens = count_tokens(content)

        prev_content: str | None = None
        snapshots: dict[str, str] = {}
        if path.exists():
            board = json.loads(path.read_text(encoding="utf-8"))

            prev_content = board["current_content"]
            prev_version = int(board["version"])
            prev_tokens: int = board["current_tokens"]
            version = prev_version + 1
            snapshots = dict(board.get("snapshots") or {})
            snapshots[str(prev_version)] = prev_content
            keep_keys = sorted(snapshots.keys(), key=int)[-BOARD_SNAPSHOT_KEEP:]
            snapshots = {k: snapshots[k] for k in keep_keys}
            diff_lines = list(
                difflib.unified_diff(
                    prev_content.splitlines(),
                    content.splitlines(),
                    fromfile=f"v{version - 1}",
                    tofile=f"v{version}",
                    lineterm="",
                    n=1,
                )
            )
            added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
            removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
            delta_summary = f"+{added}/-{removed} lines vs v{version - 1}"
            avoided_tokens = 0 if content == prev_content else prev_tokens  # No savings on identical re-writes
            history = board.get("history", [])
            history.append(
                {
                    "version": version - 1,
                    "tokens": prev_tokens,
                    "note": board.get("note", ""),
                    "archived_at": now,
                }
            )
        else:
            version = 1
            delta_summary = "initial revision"
            avoided_tokens = 0
            history = []

        record = {
            "name": slug,
            "version": version,
            "updated_at": now,
            "note": note,
            "current_tokens": new_tokens,
            "line_count": len(content.splitlines()),
            "delta_summary": delta_summary,
            "current_content": content,
            "previous_content": prev_content,
            "snapshots": snapshots,
            "history": history[-15:],
        }
        self._atomic_write(path, json.dumps(record, indent=2, ensure_ascii=False))

        receipt = (
            f"[KULITEKAN:BOARD {slug} v{version} | {record['line_count']} lines "
            f"| {new_tokens} tok | {delta_summary}]"
            + (f"\nNote: {note}" if note else "")
        )

        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = now
            ledger["board_updates"] += 1
            ledger["board_tokens_avoided"] += avoided_tokens

        return {
            "name": slug,
            "version": version,
            "tokens": new_tokens,
            "avoided_tokens": avoided_tokens,
            "delta_summary": delta_summary,
            "receipt": receipt,
        }

    def board_get(self, name: str, since_version: int | None = None) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "default"
        path = self.boards_dir / f"{slug}.json"
        if not path.exists():
            raise KeyError(f"Whiteboard '{slug}' not found.")
        board = json.loads(path.read_text(encoding="utf-8"))
        if since_version is not None:
            rendered = self._board_delta(slug, board, int(since_version))
        else:
            rendered = (
                f"[KULITEKAN:BOARD {slug} v{board['version']} (latest) | {board['line_count']} lines]\n"
                f"{board['current_content']}"
            )
        spent = count_tokens(rendered)
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = time.time()
            ledger["board_tokens_spent"] = int(ledger.get("board_tokens_spent", 0)) + spent
        return rendered

    def _board_delta(self, slug: str, board: dict[str, Any], since_version: int) -> str:
        """Return only what changed since v<since_version>, up to BOARD_SNAPSHOT_KEEP versions back.

        Falls back to the full latest state when `since_version` is older than the retained
        snapshot window or when the diff itself is not smaller than the full artifact.
        """
        current = int(board["version"])
        if since_version >= current:
            return f"[KULITEKAN:BOARD {slug} v{current} | no changes since v{since_version}]"
        snapshots: dict[str, str] = dict(board.get("snapshots") or {})
        base_content = snapshots.get(str(since_version))
        if base_content is None and since_version == current - 1:
            base_content = board.get("previous_content")
        if base_content is None:
            avail = sorted(int(k) for k in snapshots.keys()) if snapshots else (
                [current - 1] if board.get("previous_content") is not None else []
            )
            avail_str = f"v{avail[0]}..v{avail[-1]}" if len(avail) > 1 else (f"v{avail[0]}" if avail else "none")
            return (
                f"[KULITEKAN:BOARD {slug} v{current} | FULL STATE (delta available for {avail_str})]\n"
                f"{board['current_content']}"
            )
        diff_lines = [
            ln
            for ln in difflib.unified_diff(
                base_content.splitlines(),
                board["current_content"].splitlines(),
                fromfile=f"v{since_version}",
                tofile=f"v{current}",
                lineterm="",
                n=1,
            )
            if not ln.startswith(("---", "+++"))
        ]
        if not diff_lines:
            return f"[KULITEKAN:BOARD {slug} v{current} | no textual delta vs v{since_version}]"
        diff_text = "\n".join(diff_lines)
        if count_tokens(diff_text) >= count_tokens(board["current_content"]):
            return (
                f"[KULITEKAN:BOARD {slug} v{current} (latest, full state smaller than delta) "
                f"| {board['line_count']} lines]\n{board['current_content']}"
            )
        added = sum(1 for ln in diff_lines if ln.startswith("+"))
        removed = sum(1 for ln in diff_lines if ln.startswith("-"))
        return (
            f"[KULITEKAN:BOARD {slug} v{current} | DELTA v{since_version} -> v{current} "
            f"(+{added}/-{removed} lines vs v{since_version} | full latest: board_get {slug})]\n"
            + diff_text
        )

    def list_boards(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.boards_dir.glob("*.json")):
            try:
                b = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "name": b["name"],
                        "version": b["version"],
                        "line_count": b["line_count"],
                        "current_tokens": b["current_tokens"],
                        "delta_summary": b["delta_summary"],
                        "note": b.get("note", ""),
                    }
                )
            except Exception:
                continue
        return out
