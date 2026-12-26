"""KuliTekan telemetry / housekeeping mixin.

Merged into KuliTekanVault via multiple inheritance.
Provides: prune, _compact_label_index, mark_api_activity, stats,
budget, export_handoff_capsule.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .tokenizer import count_tokens, tokenizer_backend
from ._constants import (
    MAX_FOLD_BYTES,
    MAX_UNFOLD_LINES,
    DEFAULT_MAX_VAULT_BYTES,
)


class _TelemetryMixin:
    def prune(
        self,
        max_age_days: float | None = None,
        keep_newest: int | None = None,
        max_bytes: int | None = None,
        dry_run: bool = False,
        exclude_slot_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Delete stale vault slots so the on-disk store cannot grow without bound.

        An unbounded vault is the failure mode that looks fine for a week and then
        eats gigabytes: every fold stores the full raw lines as JSON.
        """
        if max_age_days is None and keep_newest is None and max_bytes is None:
            raise ValueError("Provide max_age_days, keep_newest, and/or max_bytes; refusing to delete everything.")
        now = time.time()
        cutoff = now - max_age_days * 86400 if max_age_days is not None else None

        with self._write_lock():
            # Slots a branch still points at are not garbage: prune used to delete the archive
            # of a resolved branch, leaving list_branches() and the handoff capsule advertising
            # a slot id that raises KeyError.
            referenced: set[str] = set()
            for branch_path in self.branches_dir.glob("*.json"):
                try:
                    branch_id = json.loads(branch_path.read_text(encoding="utf-8")).get("archive_slot_id")
                except Exception:
                    continue
                if branch_id:
                    referenced.add(str(branch_id))
            excluded = set(exclude_slot_ids or set()) | referenced

            entries: list[tuple[float, Path, int]] = []
            for path in self.slots_dir.glob("s_*.json"):
                try:
                    st = path.stat()
                    entries.append((st.st_mtime, path, st.st_size))
                except OSError:
                    continue
            entries.sort(key=lambda e: e[0])

            victims: list[tuple[float, Path, int]] = []
            if keep_newest is not None and keep_newest >= 0 and len(entries) > keep_newest:
                for entry in entries[: len(entries) - keep_newest]:
                    if entry[1].stem not in excluded:
                        victims.append(entry)
            if cutoff is not None:
                for entry in entries:
                    if entry[0] < cutoff and entry not in victims and entry[1].stem not in excluded:
                        victims.append(entry)
            if max_bytes is not None and max_bytes >= 0:
                remaining_bytes = sum(e[2] for e in entries if e not in victims)
                for entry in entries:
                    if remaining_bytes <= max_bytes:
                        break
                    if entry in victims or entry[1].stem in excluded:
                        continue
                    victims.append(entry)
                    remaining_bytes -= entry[2]

            freed = sum(v[2] for v in victims)
            labels_pruned = 0
            if not dry_run:
                for _, victim_path, _ in victims:
                    try:
                        victim_path.unlink()
                    except OSError:
                        pass
                labels_pruned = self._compact_label_index()

        return {
            "slots_before": len(entries),
            "slots_removed": len(victims),
            "slots_remaining": len(entries) - len(victims),
            "bytes_freed": freed,
            "labels_pruned": labels_pruned,
            "referenced_kept": len(referenced & {e[1].stem for e in entries}),
            "dry_run": dry_run,
        }

    def _compact_label_index(self) -> int:
        """Drop label index entries whose slot file no longer exists (caller holds the lock)."""
        if not self._label_index_path.exists():
            return 0
        index = self._load_label_index()
        if not isinstance(index, dict):
            return 0
        kept = {
            label: entry
            for label, entry in index.items()
            if isinstance(entry, dict) and (self.slots_dir / f"{entry.get('slot_id', '')}.json").exists()
        }
        removed = len(index) - len(kept)
        if removed:
            self._atomic_write(self._label_index_path, json.dumps(kept))
        return removed

    def mark_api_activity(self, timestamp: float | None = None) -> None:
        """Record that the PROVIDER was called (not just that the vault was used).

        The cache scheduler needs "when was the API last hit". Tracking only vault usage
        made a 6-minute chat with no fold look like a cold cache, so `kulitekan_checkpoint`
        advised compacting into a cache that was still hot.
        """
        with self._ledger_update() as ledger:
            ledger["last_api_call_at"] = timestamp if timestamp is not None else time.time()

    def stats(self) -> dict[str, Any]:
        ledger = self._load_ledger()
        raw_in = int(ledger["raw_tokens_ingested"])
        emitted = int(ledger["folded_tokens_emitted"])
        unfold_spent = int(ledger["unfold_tokens_spent"])
        search_spent = int(ledger.get("search_tokens_spent", 0))
        board_avoided = int(ledger["board_tokens_avoided"])
        board_spent = int(ledger.get("board_tokens_spent", 0))
        branch_quarantined = int(ledger["branch_tokens_quarantined"])
        branch_spent = int(ledger.get("branch_tokens_spent", 0))

        fold_net_saved = raw_in - (emitted + unfold_spent + search_spent)
        total_baseline_equivalent = raw_in + board_avoided + branch_quarantined + branch_spent
        total_kulitekan_footprint = emitted + unfold_spent + search_spent + board_spent + branch_spent
        total_net_saved = fold_net_saved + board_avoided - board_spent + branch_quarantined
        pct_saved = (
            (total_net_saved / total_baseline_equivalent) * 100.0
            if total_baseline_equivalent > 0
            else 0.0
        )

        slot_files = sorted(self.slots_dir.glob("s_*.json"))
        vault_bytes = 0
        oldest_age_s = 0.0
        now_ts = time.time()
        for sp in slot_files:
            try:
                st = sp.stat()
                vault_bytes += st.st_size
                oldest_age_s = max(oldest_age_s, now_ts - st.st_mtime)
            except OSError:
                continue

        return {
            "vault_dir": str(self.root),
            "tokenizer": ledger.get("tokenizer", tokenizer_backend()),
            "vault_bytes": vault_bytes,
            "oldest_slot_age_seconds": round(oldest_age_s, 1),
            "caps": {
                "max_fold_bytes": MAX_FOLD_BYTES,
                "max_unfold_lines": MAX_UNFOLD_LINES,
                "max_vault_bytes": self.max_vault_bytes,
            },
            "auto_pruned_slots": int(ledger.get("auto_pruned_slots", 0)),
            "seconds_since_last_turn": round(max(0.0, time.time() - float(ledger["last_turn_at"])), 1),
            "last_turn_at": float(ledger["last_turn_at"]),
            "last_api_call_at": float(ledger.get("last_api_call_at") or 0.0),
            "slots_stored": len(list(self.slots_dir.glob("s_*.json"))),
            "active_boards": len(list(self.boards_dir.glob("*.json"))),
            "branches_tracked": len(list(self.branches_dir.glob("*.json"))),
            "folds_count": int(ledger["folds_count"]),
            "cached_ref_folds": int(ledger.get("cached_ref_folds", 0)),
            "delta_folds_count": int(ledger.get("delta_folds_count", 0)),
            "unfolds_count": int(ledger["unfolds_count"]),
            "searches_count": int(ledger["searches_count"]),
            "raw_tokens_ingested": raw_in,
            "folded_tokens_emitted": emitted,
            "unfold_tokens_spent": unfold_spent,
            "search_tokens_spent": search_spent,
            "fold_net_saved": fold_net_saved,
            "board_tokens_avoided": board_avoided,
            "board_tokens_spent": board_spent,
            "branch_tokens_quarantined": branch_quarantined,
            "branch_tokens_spent": branch_spent,
            "total_baseline_equivalent_tokens": total_baseline_equivalent,
            "total_kulitekan_footprint_tokens": total_kulitekan_footprint,
            "total_net_tokens_saved": total_net_saved,
            "net_reduction_pct": round(pct_saved, 2),
            "accounting_note": (
                "Single-fold deltas: raw tokens ingested vs digest+unfold tokens emitted. "
                "It is NOT a session bill — real savings scale with how many turns would have "
                "replayed the payload, so measure session cost with provider usage counters."
            ),
        }

    def budget(
        self,
        window_tokens: int,
        used_tokens: int,
        expected_remaining_turns: int = 8,
    ) -> dict[str, Any]:
        """Proactively report remaining context budget and a concrete next action."""
        window = max(1, int(window_tokens))
        used = max(0, int(used_tokens))
        remaining = max(0, window - used)
        used_pct = round((used / window) * 100.0, 1)
        turns = max(1, int(expected_remaining_turns))

        if used * 100 >= 92 * window:
            status = "CRITICAL"
            action = "checkpoint_now"
        elif used * 100 >= 80 * window:
            status = "HIGH"
            action = "checkpoint_when_cold"
        elif used * 100 >= 60 * window:
            status = "CAUTION"
            action = "fold_new_outputs"
        else:
            status = "OK"
            action = "continue"

        per_fold_budget = max(120, min(600, remaining // max(4, turns)))
        st = self.stats()
        vault_bytes = int(st["vault_bytes"])
        vault_pct = (
            round((vault_bytes / self.max_vault_bytes) * 100.0, 1)
            if self.max_vault_bytes > 0
            else 0.0
        )
        slots = sorted(self.list_slots(), key=lambda s: int(s.get("raw_tokens", 0)), reverse=True)
        largest = [
            {
                "slot_id": s.get("slot_id"),
                "label": s.get("label"),
                "content_type": s.get("content_type"),
                "raw_tokens": s.get("raw_tokens"),
            }
            for s in slots[:3]
        ]
        return {
            "window_tokens": window,
            "used_tokens": used,
            "remaining_tokens": remaining,
            "used_pct": used_pct,
            "status": status,
            "recommended_action": action,
            "per_fold_digest_budget": per_fold_budget,
            "expected_remaining_turns": turns,
            "seconds_since_last_turn": st["seconds_since_last_turn"],
            "vault_bytes": vault_bytes,
            "max_vault_bytes": self.max_vault_bytes,
            "vault_used_pct": vault_pct,
            "prune_recommended": self.max_vault_bytes > 0 and vault_pct >= 85.0,
            "largest_slots": largest,
        }

    def export_handoff_capsule(self) -> str:
        """Build a lossless State Capsule for clean session handoff after cache TTL expiry."""
        boards = self.list_boards()
        branches = self.list_branches()
        slots = self.list_slots()

        parts: list[str] = ["=== KULITEKAN HANDOFF CAPSULE ==="]

        if boards:
            parts.append("\n[1. Active Living Whiteboards (Latest Authoritative State)]")
            for b in boards:
                parts.append(self.board_get(b["name"]))

        resolved = [br for br in branches if br["status"] == "resolved" and br.get("resolution")]
        active_br = [br for br in branches if br["status"] != "resolved"]
        if resolved:
            parts.append("\n[2. Verified Decisions & Resolved Explorations (Dead Ends Stripped)]")
            for br in resolved:
                ref = f" (attempts vault: `{br['archive_slot_id']}`)" if br.get("archive_slot_id") else ""
                parts.append(f"- {br['name']} ({br['goal']}): {br['resolution']}{ref}")
        if active_br:
            parts.append("\n[3. Open Investigations]")
            for br in active_br:
                parts.append(f"- {br['name']}: {br['goal']} ({br['attempts']} attempts logged)")

        if slots:
            parts.append("\n[4. Lossless Vault Index (Unfold Any Line Span On Demand)]")
            for s in slots[:30]:
                parts.append(
                    f"- `{s['slot_id']}`: {s['label']} ({s['content_type']}, "
                    f"{s['line_count']} lines, {s['raw_tokens']} tok)"
                )

        parts.append("\n=== END KULITEKAN CAPSULE ===")
        return "\n".join(parts)
