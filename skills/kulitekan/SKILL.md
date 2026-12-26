---
name: kulitekan
description: >-
  Lossless byte-exact context folding, single-version whiteboards, branch quarantine,
  and 5-minute prompt-cache-aware compaction for large logs, diffs, JSON, test output,
  and MCP payloads (>1k tokens). Preserves 100% reasoning and answer quality.
license: MIT
metadata:
  author: mulqizamzam
  version: "0.9.9"
  tags: "Context Engineering, Token Optimization, Prompt Caching, MCP, Lossless Folding"
---

# KuliTekan

Shrink `O(N^2)` input context replay on bulky files, logs, diffs, test runs, and JSON without losing a single byte (byte-exact UTF-8) or degrading reasoning.

## Rules

1. **Full thinking & clear prose:** Never shorten internal reasoning or dumb down explanations.
2. **When to use vs skip:** Fold bulky payloads (>1k tokens: logs, diffs, pytest/build output, large code/JSON, minified API blobs). Read tiny files (<1k tokens) directly so tool overhead does not exceed savings.
3. **Zero blind guessing:** A digest is a line-indexed X-Ray map, not the data. Always `unfold` or `search` exact lines before editing or answering.
4. **Zero-ingress MCP:** Always pass `path` (not raw `content`) to `kulitekan_fold` and `kulitekan_board(set)` when on disk. Pass `focus="<regex>"` to inline matching lines in the same round-trip.
5. **Secrets hygiene:** Add `.kulitekan/` to `.gitignore`. Pass `redact_secrets=true` / `--redact` (or `KULITEKAN_REDACT_SECRETS=1`) when folding logs or `.env` files that may contain keys.

## Tool Resolution

- **MCP (preferred when attached):** `kulitekan_fold`, `kulitekan_unfold`, `kulitekan_search`, `kulitekan_board`, `kulitekan_branch`, `kulitekan_checkpoint`, `kulitekan_budget`, `kulitekan_stats`, `kulitekan_prune`.
- **CLI fallback:** `kulitekan <cmd>` or `python "<skill_dir>/scripts/kulitekan_run.py" <cmd>`.

## The 4 Folds

- **Fold 1 (Ingress Folding):**
  - Commands: `kulitekan run -- <cmd>` (add `--focus` or `--redact` as needed).
  - Files: `kulitekan_fold(path=..., focus=...)` or `kulitekan fold <path> --focus "<regex>"`. Minified JSON is auto-pretty-indexed for browsing while `kulitekan restore <slot_id>` recovers exact original bytes.
  - Re-reading a file: reuse the same `label` to emit a smaller delta digest.
  - Recall: `kulitekan_unfold(slot_id, start_line, end_line)` (or `ranges=[[10,25],[180,210]]`, or `char_start`/`char_end` on ultra-long lines), `kulitekan_search(slot_id, query)`, `kulitekan restore <slot_id>`.
- **Fold 2 (Single Living Whiteboard):** `kulitekan_board(action="set", name=..., path=...)` or `action="patch"` (`old_text`/`new_text`); read deltas with `action="get", since_version=<v-1>`.
- **Fold 3 (Clean-Room Branching):** `kulitekan_branch` (`start` / `note` / `resolve`) archives dead-end attempts for handoff capsules. Note: does not delete prior linear chat turns (use a subagent or `kulitekan_checkpoint` for that).
- **Fold 4 (5-Minute Prompt-Cache Scheduler):** Call `kulitekan_checkpoint(active_context_tokens, reclaimable_tokens, provider)` before `/compact`. Hold while cache is hot unless bloat beats break-even $R^*$; emit `handoff_capsule` when cold or high payoff. See [references/cache-math.md](./references/cache-math.md).

## Zero-Touch Modes & Limits

- **MCP Proxy:** `kulitekan proxy -- <server-cmd>` auto-folds bulky downstream `tools/call` responses (>400 tok).
- **Hooks:** `kulitekan hook snippet --client claude-code` emits PreCompact/Stop hooks that fold bulky turn outputs automatically.
- **Hard limits:** `fold` max 8 MiB; `unfold` max 500 lines (4,000 chars/line unless `char_start`/`char_end` passed); `search` rejects a nested quantifier like `(a+)+` and enforces a 2s budget on the scan; prune with `kulitekan_prune`.
- **Reporting:** Quote savings only from `kulitekan_stats` (state tokenizer; non-OpenAI counts are estimates).
