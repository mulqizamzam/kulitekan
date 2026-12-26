"""KuliTekan fold/ingest/recall/search mixin.

Merged into KuliTekanVault via multiple inheritance.
Provides: fold, fold_file, unfold, unfold_ranges, restore, search,
list_slots, label index, delta-digest helpers, and static text utilities.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .parser import build_structural_digest
from .tokenizer import count_tokens

# Re-export the guard constants here so mixin methods can use them without
# a circular import back into vault.py.
from ._constants import (
    MAX_FOLD_BYTES,
    MAX_UNFOLD_LINES,
    MAX_UNFOLD_LINE_CHARS,
    MAX_SEARCH_LINE_CHARS,
    MAX_REGEX_LINE_CHARS,
    MAX_SEARCH_SECONDS,
    DEFAULT_FOCUS_MAX_LINES,
    SLOT_ID_RE,
    FoldResult,
    _has_nested_quantifier,
    redact_secrets_text,
)


class _FoldMixin:
    # ------------------------------------------------------------------
    # Static text helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_lines_exact(content: str) -> tuple[list[str], bool]:
        """Split `content` strictly on '\\n' so Unicode separators (U+2028/U+0085),
        CRLF ('\\r\\n'), and trailing newlines survive byte-for-byte on `restore()`."""
        has_trailing_newline = content.endswith("\n")
        core = content[:-1] if has_trailing_newline else content
        if core == "" and not has_trailing_newline:
            return [], False
        return core.split("\n"), has_trailing_newline

    @staticmethod
    def _display_line(line: str) -> str:
        """Strip a single trailing '\\r' when displaying CRLF lines in unfold/search."""
        return line[:-1] if line.endswith("\r") else line

    @staticmethod
    def _capped_line(line: str) -> str:
        """Display a stored line, capped like `unfold` does.

        `unfold_ranges` used to display raw lines, so a batch request could dump a
        10 MB single-line JSON blob while `unfold` capped it at MAX_UNFOLD_LINE_CHARS.
        """
        shown = _FoldMixin._display_line(line)
        if len(shown) > MAX_UNFOLD_LINE_CHARS:
            return f"{shown[:MAX_UNFOLD_LINE_CHARS]}... [{len(shown)} chars; use unfold with char range]"
        return shown

    @staticmethod
    def _read_bounded_file(file_path: str | Path, max_bytes: int = MAX_FOLD_BYTES) -> tuple[str, Path]:
        """Read a UTF-8 text file after checking existence and byte ceiling on disk."""
        fp = Path(file_path).expanduser()
        if not fp.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if not fp.is_file():
            raise IsADirectoryError(f"Expected a file path, got: {file_path}")
        size = fp.stat().st_size
        if size > max_bytes:
            raise ValueError(
                f"File '{fp.name}' is {size / 1048576:.1f} MiB, above the {max_bytes // 1048576} MiB fold "
                "ceiling. Split it (e.g. `kulitekan run -- head -n 50000 file.log`) or raise MAX_FOLD_BYTES."
            )
        return fp.read_bytes().decode("utf-8", errors="replace"), fp

    @staticmethod
    def _match_windows(
        lines: list[str],
        query: str,
        context_lines: int = 2,
        max_matches: int = 12,
        max_lines: int | None = None,
    ) -> tuple[list[int], list[str], bool, bool]:
        """Return (hit_indices, rendered_blocks, timed_out, lines_capped) with a ReDoS wall-clock guard."""
        n_lines = len(lines)
        if len(query) > 500:
            raise ValueError("Search query longer than 500 characters; narrow the pattern.")
        if _has_nested_quantifier(query):
            raise ValueError(
                "Search query nests a quantifier or alternation inside a repeated group "
                "(for example `(a+)+` or `(a|aa)+`), which can backtrack for minutes in Python's "
                "regex engine. Drop the outer quantifier, or search for a literal substring."
            )
        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        query_lower = query.lower()
        hit_indices: list[int] = []
        timed_out = False
        started = time.monotonic()
        for i, ln in enumerate(lines):
            if len(ln) > MAX_REGEX_LINE_CHARS:
                matched = query_lower in ln.lower()
            else:
                matched = bool(pattern.search(ln))
            if matched:
                hit_indices.append(i)
            if ((i & 0x7) == 0x7 or len(ln) > 2048) and time.monotonic() - started > MAX_SEARCH_SECONDS:
                timed_out = True
                break

        if not hit_indices:
            return hit_indices, [], timed_out, False

        shown = hit_indices[:max_matches]
        windows: list[tuple[int, int]] = []
        for idx in shown:
            ws = max(0, idx - context_lines)
            we = min(n_lines - 1, idx + context_lines)
            if windows and ws <= windows[-1][1] + 1:
                windows[-1] = (windows[-1][0], max(windows[-1][1], we))
            else:
                windows.append((ws, we))

        blocks: list[str] = []
        emitted = 0
        lines_capped = False
        for ws, we in windows:
            if max_lines is not None and emitted >= max_lines:
                lines_capped = True
                break
            chunk: list[str] = []
            for k in range(ws, we + 1):
                if max_lines is not None and emitted >= max_lines:
                    lines_capped = True
                    break
                ln_raw = _FoldMixin._display_line(lines[k])
                if len(ln_raw) > MAX_REGEX_LINE_CHARS:
                    idx_pos = ln_raw.lower().find(query_lower)
                    match_pos = idx_pos if idx_pos >= 0 else None
                else:
                    m = pattern.search(ln_raw)
                    match_pos = m.start() if m else None
                if len(ln_raw) > MAX_SEARCH_LINE_CHARS:
                    if match_pos is not None:
                        c0 = max(0, match_pos - MAX_SEARCH_LINE_CHARS // 2)
                        c1 = min(len(ln_raw), c0 + MAX_SEARCH_LINE_CHARS)
                        prefix = "..." if c0 > 0 else ""
                        suffix = "..." if c1 < len(ln_raw) else ""
                        ln_show = f"{prefix}{ln_raw[c0:c1]}{suffix} [chars {c0}-{c1} of {len(ln_raw)}]"
                    else:
                        ln_show = f"{ln_raw[:MAX_SEARCH_LINE_CHARS]}... [{len(ln_raw)} chars]"
                else:
                    ln_show = ln_raw
                chunk.append(f"{'>' if m else ' '}L{k + 1}: {ln_show}")
                emitted += 1
            if chunk:
                blocks.append("\n".join(chunk))

        return hit_indices, blocks, timed_out, lines_capped

    # ------------------------------------------------------------------
    # Label index (delta-digest support)
    # ------------------------------------------------------------------

    @property
    def _label_index_path(self) -> Path:
        return self.root / "labels.json"

    def _load_label_index(self) -> dict[str, Any]:
        try:
            return json.loads(self._label_index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _remember_label(self, label: str, slot_id: str) -> None:
        if not label or label.startswith("branch:"):
            return
        with self._ledger_update() as ledger:  # reuse the lock; index write is cheap
            index = self._load_label_index()
            index[label] = {"slot_id": slot_id, "updated_at": ledger.get("last_turn_at", time.time())}
            self._atomic_write(self._label_index_path, json.dumps(index))

    def _previous_slot_for_label(self, label: str) -> dict[str, Any] | None:
        entry = self._load_label_index().get(label)
        if not entry:
            return None
        path = self.slots_dir / f"{entry.get('slot_id', '')}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _delta_outline(prev_lines: list[str], new_lines: list[str], prev_slot: str, max_items: int = 12) -> tuple[str, int, int]:
        """Return (outline_block, changed_line_count, unchanged_line_count).

        A re-read of a 900-line file where 4 lines moved should not pay for a 900-line
        outline: content addressing already knows the old body, so the digest only has to
        describe what changed and point at the spans that did not.
        """
        sm = difflib.SequenceMatcher(None, prev_lines, new_lines, autojunk=False)
        changed = 0
        unchanged = 0
        spans: list[str] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                unchanged += i2 - i1
                continue
            added = j2 - j1      # lines present in the NEW text
            removed = i2 - i1    # lines that existed only in the PREVIOUS text
            changed += added + removed
            if len(spans) < max_items and (added or removed):
                if added and j1 < len(new_lines):
                    sample = new_lines[j1].strip()[:88]
                    span_start, span_end = j1 + 1, max(j1 + 1, j2)
                else:  # pure deletion: nothing on the new side, point at the gap
                    sample = f"- {prev_lines[i1].strip()[:86]}" if i1 < len(prev_lines) else ""
                    span_start = min(max(1, j1), max(1, len(new_lines)))
                    span_end = span_start
                spans.append(
                    f"  [L{span_start}-L{span_end}] {tag} +{added}/-{removed} lines | {sample}"
                )
        if not spans:
            return "", 0, unchanged
        head = (
            f"Changed vs `{prev_slot}` ({changed} line edits, {unchanged} unchanged):"
        )
        return "\n".join([head, *spans]), changed, unchanged

    # ------------------------------------------------------------------
    # Slot I/O
    # ------------------------------------------------------------------

    def _read_slot(self, slot_id: str) -> dict[str, Any]:
        clean = slot_id.strip()
        if not clean.startswith("s_"):
            clean = f"s_{clean}"
        # Reject anything that is not a plain content hash: blocks `../` traversal and
        # keeps the vault directory the only place slots can come from.
        if not SLOT_ID_RE.match(clean):
            raise ValueError(f"Invalid slot id {slot_id!r}; expected the form s_<hex> as shown in the digest.")
        path = self.slots_dir / f"{clean}.json"
        if not path.exists():
            raise KeyError(f"KuliTekan vault slot '{clean}' not found in {self.slots_dir}")
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Public fold / recall / search API
    # ------------------------------------------------------------------

    def fold_file(
        self,
        path: str | Path,
        label: str | None = None,
        max_outline_items: int = 26,
        timestamp: float | None = None,
        budget_tokens: int | None = None,
        focus: str | None = None,
        focus_context: int = 3,
        focus_max_lines: int = DEFAULT_FOCUS_MAX_LINES,
        redact_secrets: bool | None = None,
    ) -> FoldResult:
        """Read a file directly from disk and fold it so raw bytes never enter tool-call arguments."""
        content, fp = self._read_bounded_file(path)
        return self.fold(
            content=content,
            label=label or fp.name,
            max_outline_items=max_outline_items,
            timestamp=timestamp,
            budget_tokens=budget_tokens,
            focus=focus,
            focus_context=focus_context,
            focus_max_lines=focus_max_lines,
            redact_secrets=redact_secrets,
        )

    def fold(
        self,
        content: str,
        label: str = "payload",
        max_outline_items: int = 26,
        timestamp: float | None = None,
        budget_tokens: int | None = None,
        focus: str | None = None,
        focus_context: int = 3,
        focus_max_lines: int = DEFAULT_FOCUS_MAX_LINES,
        redact_secrets: bool | None = None,
        allow_cached_ref: bool = True,
    ) -> FoldResult:
        """Fold `content` into a lossless vault slot and return a line-indexed structural map."""
        now = timestamp if timestamp is not None else time.time()
        if not content:
            return FoldResult("inline", False, "inline", 0, 0, 0, 0, False, content)
        n_bytes = len(content.encode("utf-8", errors="replace"))
        if n_bytes > MAX_FOLD_BYTES:
            raise ValueError(
                f"Payload is {n_bytes / 1048576:.1f} MiB, above the {MAX_FOLD_BYTES // 1048576} MiB fold "
                "ceiling. Split it (e.g. `kulitekan run -- head -n 50000 file.log`) or raise MAX_FOLD_BYTES."
            )
        do_redact = self.redact_secrets if redact_secrets is None else bool(redact_secrets)
        redacted_count = 0
        if do_redact:
            content, redacted_count = redact_secrets_text(content)

        raw_tokens = count_tokens(content)
        raw_lines, has_trailing_newline = self._split_lines_exact(content)
        raw_n_lines = len(raw_lines)

        # Small payloads pass through untouched; NEVER skip bulky <=12-line payloads
        # (such as minified JSON or single-line API/MCP responses).
        short_line_token_cap = max(self.min_fold_tokens * 2, 240)
        if raw_tokens <= self.min_fold_tokens or (raw_n_lines <= 12 and raw_tokens <= short_line_token_cap):
            with self._ledger_update() as ledger:
                ledger["last_turn_at"] = now
            return FoldResult(
                slot_id="inline",
                folded=False,
                content_type="inline",
                line_count=raw_n_lines,
                raw_tokens=raw_tokens,
                emitted_tokens=raw_tokens,
                saved_tokens=0,
                deduplicated=False,
                rendered=content,
            )

        # Minified JSON (<=3 lines): pretty-print for structural digest/unfold/search while
        # keeping exact `raw_content` on disk so `restore()` stays 100% byte-identical.
        minified_pretty = False
        digest_text = content
        lines = raw_lines
        n_lines = raw_n_lines
        if raw_n_lines <= 3 and content.lstrip().startswith(("{", "[")):
            try:
                parsed_json = json.loads(content)
                pretty = json.dumps(parsed_json, indent=2, ensure_ascii=False)
                pretty_lines = pretty.split("\n")
                if len(pretty_lines) > raw_n_lines:
                    minified_pretty = True
                    digest_text = pretty
                    lines = pretty_lines
                    n_lines = len(lines)
            except Exception:
                pass

        sha = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
        slot_id = f"s_{sha[:12]}"
        slot_path = self.slots_dir / f"{slot_id}.json"
        dedup = slot_path.exists()

        digest = build_structural_digest(digest_text, source_hint=label, max_outline_items=max_outline_items)

        if dedup and allow_cached_ref:
            header = (
                f"[KULITEKAN:{slot_id} (cached-ref) | label={label} | type={digest.content_type} "
                f"| {n_lines} lines | {raw_tokens} raw tok]"
            )
            body = (
                f"{header}\n"
                f"Cached in `{slot_id}` — `kulitekan unfold {slot_id} <start>-<end>` "
                f"| `kulitekan search {slot_id} \"<q>\"`"
            )
        else:
            # Candidate 1: full structural outline (optionally shrunk to a token budget).
            def _full_body(items: int) -> str:
                d = digest if items >= max_outline_items else build_structural_digest(
                    digest_text, source_hint=label, max_outline_items=items
                )
                return (
                    f"[KULITEKAN:{slot_id} | label={label} | type={digest.content_type} | {n_lines} lines]\n"
                    + "\n".join(d.summary_lines)
                    + f"\nRecall: `kulitekan unfold {slot_id} <start>-<end>` "
                    + f"| `kulitekan search {slot_id} \"<q>\"`"
                )

            candidates: list[str] = [_full_body(max_outline_items)]
            if budget_tokens and count_tokens(candidates[0]) > budget_tokens:
                ladder = [i for i in (13, 7, 3, 1, 0) if i < max_outline_items]
                for items in ladder:
                    cand = _full_body(items)
                    if count_tokens(cand) <= budget_tokens:
                        candidates[0] = cand
                        break
                else:
                    candidates[0] = _full_body(0)
                if count_tokens(candidates[0]) > budget_tokens:
                    # The header + recall footer is the irreducible floor; say so instead of lying.
                    candidates[0] = candidates[0].replace(
                        f"| {n_lines} lines]",
                        f"| {n_lines} lines | budget {budget_tokens} exceeded: floor is "
                        f"{count_tokens(candidates[0])} tok]",
                        1,
                    )

            # Candidate 2: delta digest — the payload is mostly a re-read of a known slot.
            prev_slot = self._previous_slot_for_label(label)
            if prev_slot and prev_slot.get("lines") and prev_slot.get("slot_id") != slot_id:
                delta_block, changed, unchanged = self._delta_outline(
                    prev_slot["lines"], lines, prev_slot["slot_id"]
                )
                if delta_block and unchanged >= 0.5 * max(1, n_lines) and changed:
                    candidates.append(
                        f"[KULITEKAN:{slot_id} | label={label} | type={digest.content_type} | {n_lines} lines]\n"
                        f"{delta_block}\n"
                        f"Unchanged lines are already indexed in `{prev_slot['slot_id']}`; new/changed lines "
                        f"live in `{slot_id}`. Unfold either slot with `kulitekan unfold <slot> <start>-<end>`."
                    )

            body = min(candidates, key=count_tokens)
            if budget_tokens:
                budgeted = [c for c in candidates if count_tokens(c) <= budget_tokens]
                body = budgeted[0] if budgeted else min(candidates, key=count_tokens)

        emitted_tokens = count_tokens(body)
        # Safety check: if structural map is somehow not smaller than raw, return raw inline
        # WITHOUT persisting a slot that would only ever be a duplicate.
        if emitted_tokens >= raw_tokens:
            with self._ledger_update() as ledger:
                ledger["last_turn_at"] = now
            return FoldResult(
                slot_id="inline",
                folded=False,
                content_type=digest.content_type,
                line_count=n_lines,
                raw_tokens=raw_tokens,
                emitted_tokens=raw_tokens,
                saved_tokens=0,
                deduplicated=False,
                rendered=content,
            )

        saved = raw_tokens - emitted_tokens
        pct = (saved / raw_tokens) * 100.0 if raw_tokens else 0.0
        final_rendered = body.replace(
            f"| {n_lines} lines]",
            f"| {n_lines} lines | {raw_tokens} -> {emitted_tokens} tok (-{pct:.1f}%)]",
            1,
        )

        # Optional single-shot focus slice: inline top matching verbatim lines right inside
        # the fold reply to avoid a second unfold round-trip when the target is already known.
        if focus and focus.strip():
            hits, blocks, timed_out, capped = self._match_windows(
                lines,
                focus.strip(),
                context_lines=max(0, focus_context),
                max_matches=8,
                max_lines=max(1, min(focus_max_lines, MAX_UNFOLD_LINES)),
            )
            if hits and blocks:
                suffix = " (capped)" if capped else ""
                if timed_out:
                    suffix += " (partial: timeout)"
                focus_block = (
                    f"\n[KULITEKAN:FOCUS {slot_id} | query={focus.strip()!r} | {len(hits)} matches{suffix}]\n"
                    + "\n---\n".join(blocks)
                )
            else:
                focus_block = f"\n[KULITEKAN:FOCUS {slot_id} | query={focus.strip()!r} | 0 matches]"
            candidate_with_focus = final_rendered + focus_block
            if count_tokens(candidate_with_focus) < raw_tokens:
                final_rendered = candidate_with_focus

        emitted_tokens = count_tokens(final_rendered)
        saved = max(0, raw_tokens - emitted_tokens)
        # The header was rendered before the optional focus slice was appended, so it
        # reported a token count the user never received. Re-stamp it with the real one.
        if focus and focus.strip():
            pct_final = (saved / raw_tokens) * 100.0 if raw_tokens else 0.0
            final_rendered = re.sub(
                r"\| \d+ lines \| \d+ -> \d+ tok \(-[\d.]+%\)\]",
                f"| {n_lines} lines | {raw_tokens} -> {emitted_tokens} tok (-{pct_final:.1f}%)]",
                final_rendered,
                count=1,
            )

        with self._write_lock():
            if not dedup or not slot_path.exists():
                record: dict[str, Any] = {
                    "slot_id": slot_id,
                    "label": label,
                    "sha256": sha,
                    "content_type": digest.content_type,
                    "created_at": now,
                    "line_count": n_lines,
                    "raw_tokens": raw_tokens,
                    "has_trailing_newline": has_trailing_newline,
                    "lines": lines,
                }
                if minified_pretty:
                    record["minified_pretty"] = True
                    record["raw_content"] = content
                if redacted_count:
                    record["redacted_secrets"] = redacted_count
                self._atomic_write(slot_path, json.dumps(record, ensure_ascii=False))
            else:
                try:
                    os.utime(slot_path, None)
                except OSError:
                    pass

        auto_pruned = 0
        if not dedup and self.max_vault_bytes > 0:
            total_bytes = sum(
                p.stat().st_size for p in self.slots_dir.glob("s_*.json") if p.exists()
            )
            if total_bytes > self.max_vault_bytes:
                pr = self.prune(max_bytes=self.max_vault_bytes, exclude_slot_ids={slot_id})
                auto_pruned = int(pr["slots_removed"])

        is_cached_ref = bool(dedup and allow_cached_ref)
        self._remember_label(label, slot_id)
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = now
            ledger["folds_count"] += 1
            if is_cached_ref:
                ledger["cached_ref_folds"] = int(ledger.get("cached_ref_folds", 0)) + 1
            else:
                ledger["raw_tokens_ingested"] += raw_tokens
            ledger["folded_tokens_emitted"] += emitted_tokens
            if auto_pruned:
                ledger["auto_pruned_slots"] = int(ledger.get("auto_pruned_slots", 0)) + auto_pruned
            if body.startswith(f"[KULITEKAN:{slot_id} |") and "Changed vs" in body:
                ledger["delta_folds_count"] = int(ledger.get("delta_folds_count", 0)) + 1

        return FoldResult(
            slot_id=slot_id,
            folded=True,
            content_type=digest.content_type,
            line_count=n_lines,
            raw_tokens=raw_tokens,
            emitted_tokens=emitted_tokens,
            saved_tokens=saved,
            deduplicated=dedup,
            rendered=final_rendered,
            auto_pruned=auto_pruned,
        )

    def unfold(
        self,
        slot_id: str,
        start_line: int = 1,
        end_line: int | None = None,
        timestamp: float | None = None,
        max_lines: int = MAX_UNFOLD_LINES,
        char_start: int | None = None,
        char_end: int | None = None,
    ) -> str:
        """Retrieve exact 1-based verbatim lines (or character slice on long lines) from a slot."""
        slot = self._read_slot(slot_id)
        lines: list[str] = slot["lines"]
        n_lines = len(lines)

        s = max(1, start_line)
        e = min(n_lines, end_line if end_line is not None else min(n_lines, s + 79))
        if s > e:
            s = max(1, min(s, n_lines))
            e = s
        truncated = False
        if max_lines and e - s + 1 > max_lines:
            e = s + max_lines - 1
            truncated = True

        char_notes: list[str] = []
        sliced: list[str] = []
        for idx in range(s, e + 1):
            ln = self._display_line(lines[idx - 1])
            if char_start is not None or char_end is not None:
                cs = max(0, int(char_start or 0))
                ce = min(len(ln), int(char_end)) if char_end is not None else min(len(ln), cs + MAX_UNFOLD_LINE_CHARS)
                if ce < cs:
                    ce = cs
                sliced.append(f"L{idx}[{cs}:{ce}/{len(ln)}]: {ln[cs:ce]}")
            elif len(ln) > MAX_UNFOLD_LINE_CHARS:
                sliced.append(f"L{idx}[0:{MAX_UNFOLD_LINE_CHARS}/{len(ln)}]: {ln[:MAX_UNFOLD_LINE_CHARS]}")
                char_notes.append(
                    f"[L{idx} has {len(ln)} chars; page with char_start={MAX_UNFOLD_LINE_CHARS} char_end={min(len(ln), MAX_UNFOLD_LINE_CHARS * 2)}]"
                )
            else:
                sliced.append(f"L{idx}: {ln}")

        footer = (
            f"\n[truncated at {max_lines} lines: continue with `kulitekan unfold {slot_id} {e + 1}-{min(n_lines, e + max_lines)}`]"
            if truncated
            else ""
        )
        if char_notes:
            footer += "\n" + "\n".join(char_notes[:4])
        out = (
            f"[KULITEKAN:UNFOLD {slot_id} ({slot['label']}) | L{s}-L{e} of {n_lines}]\n"
            + "\n".join(sliced)
            + footer
        )

        spent = count_tokens(out)
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = timestamp if timestamp is not None else time.time()
            ledger["unfolds_count"] += 1
            ledger["unfold_tokens_spent"] += spent
        return out

    def unfold_ranges(
        self,
        slot_id: str,
        ranges: list[tuple[int, int | None]],
        timestamp: float | None = None,
        max_lines: int = MAX_UNFOLD_LINES,
    ) -> str:
        """Retrieve multiple non-contiguous 1-based line ranges in a single call (bounded by max_lines)."""
        if not ranges:
            raise ValueError("Provide at least one (start_line, end_line) range.")
        if len(ranges) == 1:
            return self.unfold(slot_id, ranges[0][0], ranges[0][1], timestamp=timestamp, max_lines=max_lines)

        slot = self._read_slot(slot_id)
        lines: list[str] = slot["lines"]
        n_lines = len(lines)

        # Normalize, sort, and merge overlapping/adjacent intervals.
        norm: list[tuple[int, int]] = []
        for raw_s, raw_e in ranges:
            s = max(1, int(raw_s))
            e = min(n_lines, int(raw_e) if raw_e is not None else min(n_lines, s + 79))
            if s > e:
                s = max(1, min(s, n_lines))
                e = s
            norm.append((s, e))
        norm.sort()
        merged: list[tuple[int, int]] = []
        for s, e in norm:
            if merged and s <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        blocks: list[str] = []
        total_emitted = 0
        truncated = False
        shown_spans: list[str] = []
        for s, e in merged:
            if max_lines and total_emitted >= max_lines:
                truncated = True
                break
            rem = (max_lines - total_emitted) if max_lines else (e - s + 1)
            eff_e = min(e, s + rem - 1)
            if eff_e < e:
                truncated = True
            blocks.append(
                "\n".join(f"L{idx}: {self._capped_line(lines[idx - 1])}" for idx in range(s, eff_e + 1))
            )
            shown_spans.append(f"L{s}-L{eff_e}")
            total_emitted += eff_e - s + 1

        footer = f"\n[truncated at {max_lines} total lines across batch]" if truncated else ""
        out = (
            f"[KULITEKAN:UNFOLD {slot_id} ({slot['label']}) | {', '.join(shown_spans)} of {n_lines}]\n"
            + "\n---\n".join(blocks)
            + footer
        )
        spent = count_tokens(out)
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = timestamp if timestamp is not None else time.time()
            ledger["unfolds_count"] += 1
            ledger["unfold_tokens_spent"] += spent
        return out

    def restore(self, slot_id: str) -> str:
        """Reconstruct the exact original UTF-8 text of a vaulted slot (byte-for-byte
        preserving minified JSON, CRLF, trailing newline, and Unicode separators).

        Caveat: a slot folded with secret redaction enabled stores the redacted text, so
        restore returns that redacted text, not the original secrets.
        """
        slot = self._read_slot(slot_id)
        if "raw_content" in slot:
            return str(slot["raw_content"])
        lines: list[str] = slot["lines"]
        trailing = "\n" if slot.get("has_trailing_newline", False) else ""
        return "\n".join(lines) + trailing

    def search(
        self,
        slot_id: str,
        query: str,
        context_lines: int = 2,
        max_matches: int = 12,
        timestamp: float | None = None,
    ) -> str:
        """Search verbatim content inside a slot (regex or case-insensitive substring)."""
        slot = self._read_slot(slot_id)
        lines: list[str] = slot["lines"]
        n_lines = len(lines)

        hit_indices, blocks, timed_out, _ = self._match_windows(
            lines, query, context_lines=context_lines, max_matches=max_matches
        )

        timeout_note = ""
        if timed_out:
            timeout_note = (
                f"\n[search stopped after {MAX_SEARCH_SECONDS:.1f}s on a pathological pattern; "
                f"partial results only — simplify the regex or narrow the slot]"
            )
        if not hit_indices:
            out = f"[KULITEKAN:SEARCH {slot_id} | query={query!r} | 0 matches across {n_lines} lines]"
        else:
            more = (
                f"\n... (+{len(hit_indices) - max_matches} additional matches omitted)"
                if len(hit_indices) > max_matches
                else ""
            )
            out = (
                f"[KULITEKAN:SEARCH {slot_id} ({slot['label']}) | query={query!r} "
                f"| {len(hit_indices)} matches]\n"
                + "\n---\n".join(blocks)
                + more
            )

        spent = count_tokens(out + timeout_note)
        with self._ledger_update() as ledger:
            ledger["last_turn_at"] = timestamp if timestamp is not None else time.time()
            ledger["searches_count"] += 1
            ledger["search_tokens_spent"] = int(ledger.get("search_tokens_spent", 0)) + spent
        return out + timeout_note

    def list_slots(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in sorted(self.slots_dir.glob("s_*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "slot_id": data["slot_id"],
                        "label": data["label"],
                        "content_type": data["content_type"],
                        "line_count": data["line_count"],
                        "raw_tokens": data["raw_tokens"],
                    }
                )
            except Exception:
                continue
        return items
