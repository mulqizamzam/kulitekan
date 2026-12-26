"""Shared guard constants and text utilities for the KuliTekan vault.

Imported by ``vault.py`` and every mixin module.  Keeping these here (rather
than in ``vault.py``) breaks the circular import that would otherwise arise
when the mixins are composed back into ``KuliTekanVault``.
"""

from __future__ import annotations

import re
from typing import Any

try:
    import re._parser as _re_parser  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import sre_parse as _re_parser  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------
MAX_FOLD_BYTES = 8 * 1024 * 1024          # single payload ceiling (8 MiB)
MAX_UNFOLD_LINES = 500                   # one unfold reply ceiling
MAX_UNFOLD_LINE_CHARS = 4000             # cap single ultra-long line
MAX_SEARCH_LINE_CHARS = 360              # window around match on ultra-long lines
MAX_REGEX_LINE_CHARS = 65536             # fall back to literal search above 64 KiB
MAX_SEARCH_SECONDS = 2.0                 # ReDoS / pathological-regex wall clock
DEFAULT_MAX_VAULT_BYTES = 50 * 1024 * 1024  # auto-prune threshold (50 MiB; 0 disables)
DEFAULT_FOCUS_MAX_LINES = 40             # bounded inline snippet for single-shot focus folding

BOARD_SNAPSHOT_KEEP = 3                  # retain last N prior board generations for delta views
SLOT_ID_RE = re.compile(r"^s_[0-9a-f]{8,64}$")

# ---------------------------------------------------------------------------
# ReDoS guard
# ---------------------------------------------------------------------------

def _has_nested_quantifier(pattern: str) -> bool:
    """Inspect regex AST via ``re._parser``/``sre_parse`` for nested repeats or repeated branches."""
    try:
        parsed = _re_parser.parse(pattern)
    except re.error:
        return False

    repeat_ops = {_re_parser.MAX_REPEAT, _re_parser.MIN_REPEAT}
    possessive = getattr(_re_parser, "POSSESSIVE_REPEAT", None)
    if possessive is not None:
        repeat_ops.add(possessive)
    atomic_op = getattr(_re_parser, "ATOMIC_GROUP", None)

    def _walk(subpat: Any, in_repeat: bool) -> bool:
        for op, av in subpat:
            if op in repeat_ops:
                _min_c, max_c, inner = av
                if in_repeat:
                    return True
                is_multi = max_c == _re_parser.MAXREPEAT or max_c > 1
                if _walk(inner, in_repeat or is_multi):
                    return True
            elif op == _re_parser.BRANCH:
                if in_repeat:
                    return True
                for branch in av[1]:
                    if _walk(branch, in_repeat):
                        return True
            elif op == _re_parser.SUBPATTERN:
                if _walk(av[3], in_repeat):
                    return True
            elif op in (_re_parser.ASSERT, _re_parser.ASSERT_NOT):
                if _walk(av[1], in_repeat):
                    return True
            elif atomic_op is not None and op == atomic_op:
                if _walk(av, in_repeat):
                    return True
        return False

    return _walk(parsed, False)

# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: list[tuple[str, "re.Pattern[str]"]] = [
    ("PEM_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("PYPI_TOKEN", re.compile(r"\bpypi-[A-Za-z0-9_\-]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{16,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._\-]{20,}")),
]


def redact_secrets_text(text: str) -> tuple[str, int]:
    """Mask common high-confidence API keys / private keys before persisting to disk.

    Returns ``(redacted_text, replacement_count)``.
    """
    total = 0
    out = text
    for kind, pat in _SECRET_PATTERNS:
        if kind == "BEARER_TOKEN":
            out, n = pat.subn(r"\1[REDACTED:BEARER_TOKEN]", out)
        else:
            out, n = pat.subn(f"[REDACTED:{kind}]", out)
        total += n
    return out, total


from dataclasses import dataclass


@dataclass
class FoldResult:
    slot_id: str
    folded: bool
    content_type: str
    line_count: int
    raw_tokens: int
    emitted_tokens: int
    saved_tokens: int
    deduplicated: bool
    rendered: str
    auto_pruned: int = 0
