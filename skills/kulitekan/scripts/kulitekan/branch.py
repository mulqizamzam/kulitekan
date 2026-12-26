"""KuliTekan clean-room trial-and-error quarantine mixin.

Merged into KuliTekanVault via multiple inheritance.
Provides: branch_start, branch_note, branch_resolve, list_branches.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from .tokenizer import count_tokens
from ._constants import redact_secrets_text


class _BranchMixin:
    def branch_start(self, name: str, goal: str, timestamp: float | None = None) -> str:
        """Start (or reset) a clean-room branch, atomically."""
        with self._write_lock():
            return self._branch_start_unlocked(name=name, goal=goal, timestamp=timestamp)

    def _branch_start_unlocked(self, name: str, goal: str, timestamp: float | None = None) -> str:
        now = timestamp if timestamp is not None else time.time()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "exp"
        path = self.branches_dir / f"{slug}.json"
        record = {
            "name": slug,
            "goal": goal,
            "status": "active",
            "started_at": now,
            "attempts": [],
            "resolution": None,
            "archive_slot_id": None,
        }
        self._atomic_write(path, json.dumps(record, indent=2, ensure_ascii=False))
        return f"[KULITEKAN:BRANCH {slug} STARTED | goal={goal}]"

    def branch_note(self, name: str, attempt: str, timestamp: float | None = None) -> str:
        """Quarantine a failed attempt, atomically and with the vault's redaction policy."""
        with self._write_lock():
            return self._branch_note_unlocked(name=name, attempt=attempt, timestamp=timestamp)

    def _branch_note_unlocked(self, name: str, attempt: str, timestamp: float | None = None) -> str:
        now = timestamp if timestamp is not None else time.time()
        if self.redact_secrets:
            attempt, _ = redact_secrets_text(attempt)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "exp"
        path = self.branches_dir / f"{slug}.json"
        if not path.exists():
            self._branch_start_unlocked(slug, goal="ad-hoc exploration", timestamp=now)
        rec = json.loads(path.read_text(encoding="utf-8"))
        tok = count_tokens(attempt)
        rec["attempts"].append({"step": len(rec["attempts"]) + 1, "text": attempt, "tokens": tok, "at": now})
        self._atomic_write(path, json.dumps(rec, indent=2, ensure_ascii=False))
        return f"[KULITEKAN:BRANCH {slug} attempt #{len(rec['attempts'])} logged ({tok} tok quarantined)]"

    def branch_resolve(
        self,
        name: str,
        conclusion: str,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Collapse exploratory attempts into one verified conclusion, atomically."""
        with self._write_lock():
            return self._branch_resolve_unlocked(name=name, conclusion=conclusion, timestamp=timestamp)

    def _branch_resolve_unlocked(
        self,
        name: str,
        conclusion: str,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Collapse all failed exploratory attempts into a single verified conclusion."""
        now = timestamp if timestamp is not None else time.time()
        if self.redact_secrets:
            conclusion, _ = redact_secrets_text(conclusion)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower() or "exp"
        path = self.branches_dir / f"{slug}.json"
        if not path.exists():
            self._branch_start_unlocked(slug, goal="direct resolution", timestamp=now)
        rec = json.loads(path.read_text(encoding="utf-8"))

        attempts_blob = "\n\n".join(
            f"--- Attempt #{a['step']} ---\n{a['text']}" for a in rec.get("attempts", [])
        )
        attempts_tokens = sum(int(a.get("tokens", 0)) for a in rec.get("attempts", []))

        archive_slot = None
        if attempts_blob.strip():
            # Archive raw dead-end attempts in vault without counting them twice as main-context ingest.
            sha = hashlib.sha256(attempts_blob.encode("utf-8", errors="replace")).hexdigest()
            # 12 hex chars, not 8: an 8-char prefix collides after ~77k blobs and the old code
            # silently reused whatever slot was already there, so a branch could restore
            # another branch's attempts.
            archive_slot = f"s_{sha[:12]}"
            slot_path = self.slots_dir / f"{archive_slot}.json"
            if slot_path.exists():
                try:
                    existing = json.loads(slot_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
                if existing.get("sha256") != sha:
                    raise ValueError(
                        f"Vault slot id collision on {archive_slot}; refusing to overwrite a "
                        "different payload. Re-run the resolve."
                    )
            else:
                lines, has_trailing_newline = self._split_lines_exact(attempts_blob)
                self._atomic_write(
                    slot_path,
                    json.dumps(
                        {
                            "slot_id": archive_slot,
                            "label": f"branch:{slug}:attempts",
                            "sha256": sha,
                            "content_type": "document",
                            "created_at": now,
                            "line_count": len(lines),
                            "raw_tokens": attempts_tokens,
                            "has_trailing_newline": has_trailing_newline,
                            "lines": lines,
                        },
                        ensure_ascii=False,
                    ),
                )

        already_resolved = rec.get("status") == "resolved"
        rec["status"] = "resolved"
        rec["resolved_at"] = now
        rec["resolution"] = conclusion
        rec["archive_slot_id"] = archive_slot
        self._atomic_write(path, json.dumps(rec, indent=2, ensure_ascii=False))

        conclusion_tokens = count_tokens(conclusion)
        quarantined_net = 0 if already_resolved else max(0, attempts_tokens - conclusion_tokens)

        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = now
            if not already_resolved:
                ledger["branches_resolved"] += 1
                ledger["branch_tokens_quarantined"] += quarantined_net
                ledger["branch_tokens_spent"] = int(ledger.get("branch_tokens_spent", 0)) + conclusion_tokens

        ref_note = f" | raw attempts archived in `{archive_slot}`" if archive_slot else ""
        summary = (
            f"[KULITEKAN:BRANCH {slug} RESOLVED | collapsed {len(rec['attempts'])} attempts "
            f"({attempts_tokens} -> {conclusion_tokens} tok){ref_note}]\n"
            f"Verified Conclusion: {conclusion}"
        )
        return {
            "name": slug,
            "attempts_count": len(rec["attempts"]),
            "attempts_tokens": attempts_tokens,
            "conclusion_tokens": conclusion_tokens,
            "quarantined_tokens": quarantined_net,
            "archive_slot_id": archive_slot,
            "summary": summary,
        }

    def list_branches(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.branches_dir.glob("*.json")):
            try:
                b = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "name": b["name"],
                        "goal": b["goal"],
                        "status": b["status"],
                        "attempts": len(b.get("attempts", [])),
                        "resolution": b.get("resolution"),
                        "archive_slot_id": b.get("archive_slot_id"),
                    }
                )
            except Exception:
                continue
        return out
