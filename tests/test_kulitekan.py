"""Unit and integration test suite for KuliTekan."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kulitekan.mcp_server import KuliTekanMCPServer
from kulitekan.parser import build_structural_digest, detect_content_type
from kulitekan.scheduler import CacheAwareScheduler
from kulitekan.tokenizer import count_tokens
from kulitekan.vault import KuliTekanVault


class TestContextKuliTekan(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = KuliTekanVault(root_dir=self.tmp.name, min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_python_structural_fold_and_lossless_unfold(self) -> None:
        lines = [
            "import os",
            "import json",
            "",
            "MAX_RETRIES = 7",
            "",
            "class PaymentGateway:",
            '    """Handles upstream settlement retries."""',
            "    def charge(self, amount_cents: int, currency: str) -> dict:",
        ]
        for i in range(1, 140):
            lines.append(f"        step_{i} = amount_cents + {i}  # audit trail line")
        lines.extend(
            [
                "        if amount_cents > 999999:",
                '            raise ValueError("SETTLEMENT_CAP_EXCEEDED_CODE_7741")',
                "        return {'ok': True, 'currency': currency}",
            ]
        )
        src = "\n".join(lines)
        res = self.vault.fold(src, label="payment_gateway.py")

        self.assertTrue(res.folded)
        self.assertEqual(res.content_type, "python")
        self.assertLess(res.emitted_tokens, res.raw_tokens // 3)
        self.assertIn("class PaymentGateway", res.rendered)
        self.assertIn("MAX_RETRIES", res.rendered)

        # Search locates the exact hidden needle on line ~149
        hits = self.vault.search(res.slot_id, "SETTLEMENT_CAP_EXCEEDED")
        self.assertIn("SETTLEMENT_CAP_EXCEEDED_CODE_7741", hits)

        # Unfold recovers verbatim lines with 1-based numbering
        unfolded = self.vault.unfold(res.slot_id, start_line=146, end_line=151)
        self.assertIn("SETTLEMENT_CAP_EXCEEDED_CODE_7741", unfolded)

    def test_log_deduplication_and_hotspot_detection(self) -> None:
        log_lines = []
        for i in range(1, 220):
            log_lines.append(f"2026-12-18T10:00:{i % 60:02d}Z INFO worker.heartbeat_ok shard={i % 4}")
            if i == 137:
                log_lines.append(
                    "2026-12-18T10:02:17Z ERROR db.pool DeadlockDetectedError: lock_timeout=4500ms tx=tx_9981"
                )
        log_blob = "\n".join(log_lines)
        self.assertEqual(detect_content_type(log_blob, "worker.log"), "log")

        res = self.vault.fold(log_blob, label="worker.log")
        self.assertTrue(res.folded)
        self.assertIn("DeadlockDetectedError", res.rendered)
        self.assertIn("L138", res.rendered)
        self.assertGreater(res.saved_tokens, int(res.raw_tokens * 0.7))

    def test_single_version_whiteboard_eliminates_duplicate_drafts(self) -> None:
        draft_v1 = "\n".join([f"Section {i}: Initial architecture specification paragraph." for i in range(40)])
        draft_v2 = draft_v1.replace("Section 5: Initial", "Section 5: Revised zero-copy")

        r1 = self.vault.board_set("arch-spec", draft_v1, note="initial")
        self.assertEqual(r1["version"], 1)
        self.assertEqual(r1["avoided_tokens"], 0)

        r2 = self.vault.board_set("arch-spec", draft_v2, note="updated section 5")
        self.assertEqual(r2["version"], 2)
        self.assertGreater(r2["avoided_tokens"], 200)

        latest = self.vault.board_get("arch-spec")
        self.assertIn("Revised zero-copy", latest)
        self.assertNotIn("Section 5: Initial", latest)

    def test_clean_room_branch_quarantine(self) -> None:
        self.vault.branch_start("auth-bug", "Diagnose intermittent 401 on token refresh")
        self.vault.branch_note("auth-bug", "Hypothesis 1 failed: clock skew is <4ms across all nodes. " * 15)
        self.vault.branch_note("auth-bug", "Hypothesis 2 failed: Redis TTL key rotation works properly. " * 15)
        res = self.vault.branch_resolve(
            "auth-bug",
            "Root cause: race condition in concurrent refresh rotation when two tabs fire within 20ms.",
        )
        self.assertEqual(res["attempts_count"], 2)
        self.assertGreater(res["quarantined_tokens"], 150)
        self.assertIsNotNone(res["archive_slot_id"])

    def test_cache_ttl_breakeven_theorem(self) -> None:
        sched = CacheAwareScheduler("anthropic-sonnet")

        # 1. Hot cache (60s elapsed < 300s TTL), moderate bloat (2,000 of 20,000 tokens), only 4 turns left
        # Breaking 90% cache on 18,000 surviving tokens costs much more than saving 2,000 cached tokens * 4!
        hot_hold = sched.evaluate(
            active_context_tokens=20_000,
            reclaimable_tokens=2_000,
            elapsed_seconds=60.0,
            expected_remaining_turns=4,
        )
        self.assertEqual(hot_hold.action, "HOLD_PROTECT_HOT_CACHE")
        self.assertTrue(hot_hold.cache_is_hot)
        self.assertLess(hot_hold.projected_net_savings_usd, 0.0)

        # 2. Cold cache (340s elapsed >= 300s TTL): cache already expired! Immediate positive savings!
        cold_compact = sched.evaluate(
            active_context_tokens=20_000,
            reclaimable_tokens=8_000,
            elapsed_seconds=340.0,
            expected_remaining_turns=4,
        )
        self.assertEqual(cold_compact.action, "COMPACT_NOW_CACHE_COLD")
        self.assertFalse(cold_compact.cache_is_hot)
        self.assertGreater(cold_compact.projected_net_savings_usd, 0.0)

    def test_mcp_jsonrpc_lifecycle(self) -> None:
        srv = KuliTekanMCPServer(vault=self.vault)
        meta = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}}
        discover = srv.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": meta}
        )
        assert discover is not None
        self.assertEqual(discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "kulitekan")

        tools_resp = srv.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": meta}
        )
        assert tools_resp is not None
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertIn("kulitekan_fold", names)
        self.assertIn("kulitekan_unfold", names)
        self.assertIn("kulitekan_checkpoint", names)

        big_json = json.dumps({f"service_{i}": {"port": 8000 + i, "healthy": True} for i in range(60)}, indent=2)
        call_resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "kulitekan_fold", "arguments": {"content": big_json, "label": "services.json"}, **meta},
            }
        )
        assert call_resp is not None
        rendered = call_resp["result"]["content"][0]["text"]
        self.assertIn("[KULITEKAN:s_", rendered)

    def test_mcp_modern_protocol(self) -> None:
        srv = KuliTekanMCPServer(vault=self.vault)

        def modern_request(req_id: int, method: str, params: dict | None = None) -> dict:
            request_params = dict(params or {})
            request_params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
                "io.modelcontextprotocol/clientInfo": {"name": "test-client", "version": "1.0.0"},
            }
            response = srv.handle_request(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": request_params}
            )
            assert response is not None
            return response

        discover = modern_request(1, "server/discover")
        self.assertEqual(discover["result"]["resultType"], "complete")
        self.assertIn("2026-07-28", discover["result"]["supportedVersions"])
        self.assertNotIn("2025-11-25", discover["result"]["supportedVersions"])
        self.assertEqual(discover["result"]["capabilities"], {"tools": {}})
        self.assertEqual(discover["result"]["ttlMs"], 0)
        self.assertEqual(discover["result"]["cacheScope"], "private")
        self.assertEqual(
            discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "kulitekan"
        )

        tools = modern_request(2, "tools/list")
        self.assertEqual(tools["result"]["resultType"], "complete")
        self.assertEqual(tools["result"]["ttlMs"], 0)
        self.assertEqual(tools["result"]["cacheScope"], "private")
        names = {tool["name"] for tool in tools["result"]["tools"]}
        self.assertIn("kulitekan_fold", names)
        self.assertIn("kulitekan_checkpoint", names)

        for method in ("resources/list", "prompts/list"):
            listed = modern_request(4, method)
            self.assertEqual(listed["result"]["ttlMs"], 0, method)
            self.assertEqual(listed["result"]["cacheScope"], "private", method)

        call = modern_request(3, "tools/call", {"name": "kulitekan_stats", "arguments": {}})
        self.assertEqual(call["result"]["resultType"], "complete")
        self.assertFalse(call["result"]["isError"])
        self.assertIn("slots_stored", call["result"]["content"][0]["text"])
        self.assertEqual(
            call["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "kulitekan"
        )

        unsupported = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/list",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "1900-01-01",
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                },
            }
        )
        assert unsupported is not None
        self.assertEqual(unsupported["error"]["code"], -32022)
        self.assertEqual(unsupported["error"]["data"]["requested"], "1900-01-01")
        self.assertIn("2026-07-28", unsupported["error"]["data"]["supported"])

        missing_meta = srv.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "server/discover", "params": {}}
        )
        assert missing_meta is not None
        self.assertEqual(missing_meta["error"]["code"], -32602)

        missing_capabilities = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/list",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    }
                },
            }
        )
        assert missing_capabilities is not None
        self.assertEqual(missing_capabilities["error"]["code"], -32602)

    def test_mcp_initialize_is_unknown_method(self) -> None:
        # The legacy initialize handshake is gone: it now routes through the modern
        # validation and comes back as a clean JSON-RPC error, not a legacy response.
        srv = KuliTekanMCPServer(vault=self.vault)
        init = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25"},
            }
        )
        assert init is not None
        self.assertIn("error", init)
    def test_mcp_proxy_local_tool_preserves_modern_result(self) -> None:
        from kulitekan.proxy import MCPFoldingProxy

        proxy = MCPFoldingProxy(vault=self.vault)
        direct, forward = proxy.handle_client_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "kulitekan_stats",
                    "arguments": {},
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientCapabilities": {},
                    },
                },
            }
        )
        self.assertIsNone(forward)
        assert direct is not None
        self.assertEqual(direct["result"]["resultType"], "complete")
        self.assertIn("slots_stored", direct["result"]["content"][0]["text"])

    # ------------------------------------------------------------------
    # Hardening guarantees: the failures that silently corrupt a vault
    # ------------------------------------------------------------------

    def _big_payload(self, tag: str = "a") -> str:
        return "\n".join(
            f"{i:04d} {tag} payload line with some words to exceed the token floor {i * 31}"
            for i in range(1, 260)
        )

    def test_slot_id_traversal_is_rejected(self) -> None:
        res = self.vault.fold(self._big_payload(), label="trav.txt")
        self.assertTrue(res.folded)
        for bad in ["../ledger", "../../../../etc/passwd", "s_../../x", "not-a-hash"]:
            with self.assertRaises((ValueError, KeyError)):
                self.vault.unfold(bad)

    def test_fold_is_idempotent_and_dedups(self) -> None:
        payload = self._big_payload("dup")
        first = self.vault.fold(payload, label="dup.txt")
        second = self.vault.fold(payload, label="dup.txt")
        self.assertEqual(first.slot_id, second.slot_id)
        self.assertTrue(second.deduplicated)
        slots = list((Path(self.tmp.name) / "slots").glob("s_*.json"))
        self.assertEqual(len(slots), 1, "identical payload must not create a second slot")

    def test_unfold_pages_instead_of_dumping_everything(self) -> None:
        long_payload = "\n".join(f"{i:05d} page line for the paging ceiling check {i * 17}" for i in range(1, 701))
        res = self.vault.fold(long_payload, label="page.txt")
        self.assertTrue(res.folded)
        out = self.vault.unfold(res.slot_id, start_line=1, end_line=100_000)
        self.assertIn("truncated at 500 lines", out)
        self.assertNotIn("L501:", out)

    def test_oversized_payload_is_refused_not_truncated(self) -> None:
        huge = "x" * (8 * 1024 * 1024 + 10)
        with self.assertRaises(ValueError):
            self.vault.fold(huge, label="too-big.log")

    def test_inline_fallback_persists_no_slot(self) -> None:
        # Dense one-token-per-line content where a digest cannot beat the raw payload.
        payload = "\n".join("x" for _ in range(200))
        res = self.vault.fold(payload, label="dense.txt")
        if not res.folded:
            self.assertEqual(list((Path(self.tmp.name) / "slots").glob("s_*.json")), [])

    def test_prune_bounds_disk_growth(self) -> None:
        for i in range(6):
            self.vault.fold(self._big_payload(f"p{i}"), label=f"p{i}.txt")
        before = len(list((Path(self.tmp.name) / "slots").glob("s_*.json")))
        self.assertGreaterEqual(before, 5)
        out = self.vault.prune(keep_newest=2)
        self.assertEqual(out["slots_remaining"], 2)
        with self.assertRaises(ValueError):
            self.vault.prune()  # refuses an unbounded "delete everything"

    def test_ledger_survives_parallel_folds(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        payloads = [self._big_payload(f"c{i}") for i in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda p: self.vault.fold(p, label="conc.txt"), payloads))
        stats = self.vault.stats()
        self.assertEqual(stats["folds_count"], 8, "concurrent folds lost ledger updates")
        self.assertEqual(stats["slots_stored"], 8)

    def test_cold_cache_with_negative_payoff_does_not_compact(self) -> None:
        sched = CacheAwareScheduler("anthropic-sonnet")
        decision = sched.evaluate(
            active_context_tokens=20_000,
            reclaimable_tokens=300,
            elapsed_seconds=400.0,
            expected_remaining_turns=2,
            compaction_overhead_tokens=5_000,
        )
        self.assertEqual(decision.action, "NO_BLOAT")
        self.assertLessEqual(decision.projected_net_savings_usd, 0.0)

    def test_mcp_advertises_instructions_and_prune(self) -> None:
        srv = KuliTekanMCPServer(vault=self.vault)
        discover = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                },
            }
        )
        assert discover is not None
        self.assertIn("kulitekan_fold", discover["result"]["instructions"])
        tools = srv.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list",
             "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}}}
        )
        assert tools is not None
        names = {t["name"] for t in tools["result"]["tools"]}
        self.assertIn("kulitekan_prune", names)

    def test_reread_emits_delta_digest_and_stays_lossless(self) -> None:
        base = "\n".join(f"def fn_{i}_{chr(97 + i % 26)}(x):\n    return x + {i}\n" for i in range(90))
        first = self.vault.fold(base, label="mod.py")
        self.assertTrue(first.folded)
        edited = base.replace("return x + 7", "return x + 777")
        second = self.vault.fold(edited, label="mod.py")
        self.assertTrue(second.folded)
        self.assertIn("Changed vs", second.rendered)
        self.assertLess(second.emitted_tokens, first.emitted_tokens)
        # lossless: the edited line is retrievable verbatim from the new slot
        self.assertIn("return x + 777", self.vault.unfold(second.slot_id, start_line=1, end_line=400))
        # ...and the original line from the first slot
        self.assertIn("return x + 7", self.vault.unfold(first.slot_id, start_line=1, end_line=400))

    def test_first_fold_of_a_label_is_not_a_delta(self) -> None:
        payload = self._big_payload("fresh")
        res = self.vault.fold(payload, label="fresh.txt")
        self.assertNotIn("Changed vs", res.rendered)

    def test_budget_tokens_shrinks_the_digest(self) -> None:
        payload = "\n".join(f"def handler_{chr(97 + i % 26)}_{i}_op(event):\n    return event + {i}" for i in range(200))
        tight = self.vault.fold(payload, label="big.py", budget_tokens=180)
        roomy = self.vault.fold(payload + "\n# variant", label="big2.py")
        self.assertLessEqual(tight.emitted_tokens, 180)
        self.assertLess(tight.emitted_tokens, roomy.emitted_tokens)
        # an impossible budget is reported as a floor, never silently ignored
        tiny = self.vault.fold(payload + "\n# tiny", label="big3.py", budget_tokens=40)
        self.assertTrue(tiny.emitted_tokens <= 40 or "budget 40 exceeded" in tiny.rendered)

    def test_board_delta_view_is_smaller_than_full_state(self) -> None:
        v1 = "\n".join(f"line {i}" for i in range(80))
        v2 = v1.replace("line 40", "line 40 CHANGED")
        self.vault.board_set("spec", v1, note="v1")
        self.vault.board_set("spec", v2, note="v2")
        delta = self.vault.board_get("spec", since_version=1)
        full = self.vault.board_get("spec")
        self.assertIn("DELTA v1 -> v2", delta)
        self.assertIn("+line 40 CHANGED", delta)
        self.assertLess(count_tokens(delta), count_tokens(full))
        # an unavailable generation falls back to the full state, never a wrong diff
        self.assertIn("FULL STATE", self.vault.board_get("spec", since_version=1 - 1))

    def test_json_collection_outlier_is_surfaced(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from datasets.workloads import make_json_cluster_manifest
        from kulitekan.parser import build_structural_digest

        payload = make_json_cluster_manifest(31)
        digest = build_structural_digest(payload, source_hint="mesh.json", max_outline_items=26)
        text = "\n".join(digest.summary_lines)
        self.assertIn("OUTLIER", text)
        self.assertIn("svc_mesh_node_31", text)
        self.assertIn("fail_open=true", text)
        # the outlier report must be a small fraction of the payload it replaces
        self.assertLess(count_tokens(text), count_tokens(payload) // 5)

    def test_cli_roundtrip(self) -> None:
        sample = Path(self.tmp.name) / "sample.md"
        sample.write_text(
            "\n".join([f"# Section {i}\nDetailed content paragraph {i} with numbers {i * 17}.\n" for i in range(35)]),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "kulitekan.cli", "--dir", self.tmp.name, "fold", str(sample)],
            cwd=str(ROOT / "src"),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[KULITEKAN:s_", proc.stdout)

    def test_txt_label_containing_python_uses_ast_digest(self) -> None:
        code = "\n".join([
            "import os",
            "from pathlib import Path",
            "MAX_LIMIT: int = 250_000",
            "class Worker:",
            "    def run(self) -> int:",
            "        return MAX_LIMIT",
            "def helper(x: int) -> int:",
            "    return x + 1",
        ])
        self.assertEqual(detect_content_type(code, source_hint="code.txt"), "python")
        digest = build_structural_digest(code, source_hint="code.txt")
        self.assertEqual(digest.content_type, "python")
        text = "\n".join(digest.summary_lines)
        self.assertIn("MAX_LIMIT: int = 250_000", text)
        self.assertIn("def helper", text)
        # Markdown docs with inline code snippets remain documents
        self.assertEqual(detect_content_type("# Title\n\n" + code, source_hint="notes.md"), "document")

    def test_score_rejects_numeric_prefix_false_positive(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import live_multi_model as lmm

        task = lmm.Task("code.divisor", "q", "DIVISOR=1000", 160)
        self.assertEqual(lmm._score("DIVISOR=10000@L?", task), (False, False))
        self.assertEqual(lmm._score("DIVISOR=1000@L160", task), (True, True))
        self.assertEqual(lmm._score("DIVISOR=1_000@L160", task), (True, True))
        pct_task = lmm.Task("log.saturation", "q", "96%", 268)
        self.assertEqual(lmm._score("96%@L268", pct_task), (True, True))
        code_task = lmm.Task("log.deadlock_code", "q", "40P01", 194)
        self.assertEqual(lmm._score("PG_DEADLOCK_40P01@L194", code_task), (True, True))
        self.assertEqual(lmm._score("40P01@L194", code_task), (True, True))
        self.assertEqual(lmm._score("40P010@L194", code_task), (False, True))

    def test_python_digest_collapses_numbered_siblings(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from datasets.workloads import make_python_billing_module

        payload = make_python_billing_module()
        digest = build_structural_digest(payload, source_hint="billing.py")
        text = "\n".join(digest.summary_lines)
        self.assertIn("8x def validate_ledger_partition_{1..8}", text)
        self.assertIn("4x def format_audit_digest_{1..4}", text)
        self.assertIn("MAX_REBATE_CAP_CENTS", text)
        self.assertIn("compute_tiered_rebate", text)
        self.assertLess(count_tokens(text), 300)

    def test_table_and_pdf_digests(self) -> None:
        csv_lines = ["service,region,status,latency_ms"]
        for i in range(1, 25):
            status = "DEGRADED" if i == 17 else "OK"
            csv_lines.append(f"svc_{i:02d},us-east-1,{status},{10 + i}")
        csv_text = "\n".join(csv_lines)
        self.assertEqual(detect_content_type(csv_text, source_hint="metrics.csv"), "table")
        td = build_structural_digest(csv_text, source_hint="metrics.csv")
        t_out = "\n".join(td.summary_lines)
        self.assertIn("24 rows x 4 cols", t_out)
        self.assertIn("OUTLIER [L18]", t_out)
        self.assertIn("DEGRADED", t_out)

        md_table = "\n".join(
            ["| id | env | active |", "| --- | --- | --- |"]
            + [f"| r{i} | prod | {'false' if i == 9 else 'true'} |" for i in range(1, 15)]
        )
        self.assertEqual(detect_content_type(md_table), "table")

        pdf_ff = "Executive Summary\nLine A\fArchitecture Details\nLine B\fAppendix\nLine C"
        self.assertEqual(detect_content_type(pdf_ff, source_hint="report.txt"), "pdf")
        pd = build_structural_digest(pdf_ff, source_hint="report.txt")
        p_out = "\n".join(pd.summary_lines)
        self.assertIn("3 pages", p_out)
        self.assertIn("[P1 ", p_out)
        self.assertIn("[P2 ", p_out)
        self.assertIn("Architecture Details", p_out)

        pdf_mk = "--- Page 1 ---\nIntro text\n--- Page 2 ---\nFindings\nMore text"
        self.assertEqual(detect_content_type(pdf_mk), "pdf")

    def test_board_multigeneration_delta(self) -> None:
        base_lines = [f"Section {i}: steady specification line content for testing." for i in range(1, 35)]
        for v in range(1, 6):
            lines = list(base_lines)
            lines[v] = f"Section {v + 1}: updated in v{v} with new wording."
            self.vault.board_set("spec", "\n".join(lines), note=f"rev {v}")

        # v2, v3, v4 should all produce deltas against v5 (last 3 prior generations retained)
        for old_v in (2, 3, 4):
            d = self.vault.board_get("spec", since_version=old_v)
            self.assertIn(f"DELTA v{old_v} -> v5", d)
        # v1 is older than the 3-snapshot window -> full state with clear range note
        old = self.vault.board_get("spec", since_version=1)
        self.assertIn("FULL STATE (delta available for v2..v4)", old)

    def test_auto_prune_enforces_max_vault_bytes(self) -> None:
        v = KuliTekanVault(root_dir=tempfile.mkdtemp(), min_fold_tokens=50, max_vault_bytes=40_000)
        r1 = v.fold(self._big_payload("one"), label="one.txt")
        r2 = v.fold(self._big_payload("two"), label="two.txt")
        r3 = v.fold(self._big_payload("three"), label="three.txt")
        self.assertTrue(r1.folded and r2.folded and r3.folded)
        # Newest slot must always survive auto-prune, and oldest should have been evicted
        self.assertIn(r3.slot_id, {s["slot_id"] for s in v.list_slots()})
        self.assertGreater(r2.auto_pruned + r3.auto_pruned, 0)
        self.assertLessEqual(v.stats()["vault_bytes"], 40_000)

    def test_budget_tool_and_8k_small_context_fit(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from datasets.workloads import (
            make_json_cluster_manifest,
            make_microservice_log,
            make_python_billing_module,
        )

        # Fold 3 realistic bulky artifacts (~22k+ raw tokens total) into an 8,192-token window
        f_log = self.vault.fold(make_microservice_log(340, 194, "PG_DEADLOCK_40P01", "tx_88419c", 4750, 268, 96), label="app.log")
        f_code = self.vault.fold(make_python_billing_module(), label="billing.py")
        f_json = self.vault.fold(make_json_cluster_manifest(31), label="mesh.json")
        total_raw = f_log.raw_tokens + f_code.raw_tokens + f_json.raw_tokens
        total_digest = f_log.emitted_tokens + f_code.emitted_tokens + f_json.emitted_tokens
        self.assertGreater(total_raw, 18_000)
        self.assertLess(total_digest, 2_000)

        b_ok = self.vault.budget(window_tokens=8192, used_tokens=total_digest + 500)
        self.assertEqual(b_ok["status"], "OK")
        self.assertEqual(b_ok["recommended_action"], "continue")
        self.assertGreater(b_ok["remaining_tokens"], 5_000)

        b_crit = self.vault.budget(window_tokens=8192, used_tokens=7700)
        self.assertEqual(b_crit["status"], "CRITICAL")
        self.assertEqual(b_crit["recommended_action"], "checkpoint_now")

        srv = KuliTekanMCPServer(vault=self.vault)
        resp = srv.handle_request({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "kulitekan_budget",
                "arguments": {"window_tokens": 8192, "used_tokens": 5500},
                "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}},
            },
        })
        assert resp is not None
        parsed = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(parsed["status"], "CAUTION")
        self.assertEqual(parsed["recommended_action"], "fold_new_outputs")


class TestKuliTekanV05Features(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=60)
        self.srv = KuliTekanMCPServer(vault=self.vault)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict) -> tuple[str, bool]:
        resp = self.srv.handle_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments, "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
"io.modelcontextprotocol/clientCapabilities": {}}}
        })
        assert resp is not None
        return resp["result"]["content"][0]["text"], bool(resp["result"]["isError"])

    def _sample_log(self, n: int = 120) -> str:
        lines = []
        for i in range(1, n + 1):
            if i == 57:
                lines.append("2026-12-18T10:01:02Z ERROR PG_DEADLOCK_40P01 txn=tx_9981 retrying pool=primary")
            elif i == 104:
                lines.append("2026-12-18T10:02:15Z WARN pool_saturation active=48/50 waiting=12")
            else:
                lines.append(f"2026-12-18T10:00:{i % 60:02d}Z INFO worker=w{i % 4} heartbeat ok latency_ms={10 + (i % 7)}")
        return "\n".join(lines)

    def test_mcp_fold_by_path_zero_ingress_and_focus(self) -> None:
        log_path = self.root / "prod.log"
        log_path.write_text(self._sample_log(140), encoding="utf-8")

        text, is_err = self._call("kulitekan_fold", {"path": str(log_path), "focus": "40P01", "focus_context": 1})
        self.assertFalse(is_err)
        self.assertIn("[KULITEKAN:s_", text)
        self.assertIn("label=prod.log", text)
        self.assertIn("[KULITEKAN:FOCUS", text)
        self.assertIn("L57:", text)
        self.assertIn("tx_9981", text)

        # Missing file returns clean MCP error.
        err_text, is_err = self._call("kulitekan_fold", {"path": str(self.root / "nope.log")})
        self.assertTrue(is_err)
        self.assertIn("not found", err_text.lower())

        # Missing both path and content returns clean error.
        err_text, is_err = self._call("kulitekan_fold", {"label": "empty"})
        self.assertTrue(is_err)

    def test_mcp_unfold_multi_range_merges_and_caps(self) -> None:
        res = self.vault.fold(self._sample_log(150), label="worker.log")
        text, is_err = self._call(
            "kulitekan_unfold",
            {"slot_id": res.slot_id, "ranges": [[56, 58], [58, 59], [103, 105]]},
        )
        self.assertFalse(is_err)
        self.assertIn("L56-L59, L103-L105 of 150", text)
        self.assertIn("L57:", text)
        self.assertIn("L104:", text)
        self.assertIn("---", text)

        # Verify cap across batch.
        capped = self.vault.unfold_ranges(res.slot_id, [(1, 20), (100, 120)], max_lines=5)
        self.assertIn("truncated at 5 total lines across batch", capped)

    def test_mcp_board_set_path_and_patch(self) -> None:
        spec = self.root / "spec.md"
        spec.write_text("# Plan\n\nThreshold: 50 bps\nStatus: draft\nStatus: draft\n", encoding="utf-8")

        receipt, is_err = self._call("kulitekan_board", {"action": "set", "name": "plan", "path": str(spec), "note": "v1"})
        self.assertFalse(is_err)
        self.assertIn("v1", receipt)

        # Unique patch succeeds.
        receipt2, is_err = self._call(
            "kulitekan_board",
            {"action": "patch", "name": "plan", "old_text": "Threshold: 50 bps", "new_text": "Threshold: 45 bps"},
        )
        self.assertFalse(is_err)
        self.assertIn("v2", receipt2)

        # Ambiguous patch without replace_all fails.
        _, is_err = self._call(
            "kulitekan_board",
            {"action": "patch", "name": "plan", "old_text": "Status: draft", "new_text": "Status: final"},
        )
        self.assertTrue(is_err)

        # With replace_all=True succeeds.
        _, is_err = self._call(
            "kulitekan_board",
            {
                "action": "patch",
                "name": "plan",
                "old_text": "Status: draft",
                "new_text": "Status: final",
                "replace_all": True,
            },
        )
        self.assertFalse(is_err)
        latest = self.vault.board_get("plan")
        self.assertIn("Threshold: 45 bps", latest)
        self.assertEqual(latest.count("Status: final"), 2)

    def test_mcp_folding_proxy_end_to_end(self) -> None:
        # Write a tiny mock stdio MCP server that returns one small and one bulky payload.
        mock_srv = self.root / "mock_mcp.py"
        mock_srv.write_text(
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line: continue\n"
            "    req = json.loads(line)\n"
            "    rid, m = req.get('id'), req.get('method')\n"
            "    if rid is None: continue\n"
            "    if m == 'tools/list':\n"
            "        res = {'tools': [{'name': 'big', 'inputSchema': {'type': 'object'}}, {'name': 'tiny', 'inputSchema': {'type': 'object'}}, {'name': 'raw', 'inputSchema': {'type': 'object'}}]}\n"
            "    elif m == 'tools/call':\n"
            "        t = req['params']['name']\n"
            "        if t == 'tiny':\n"
            "            res = {'content': [{'type': 'text', 'text': 'hello'}]}\n"
            "        elif t == 'raw':\n"
            "            res = {'content': [{'type': 'text', 'text': 'x\\n' * 300}]}\n"
            "        else:\n"
            "            body = '\\n'.join(f'2026-12-18T00:00:{i%60:02d}Z INFO item={i} msg=ok' for i in range(1, 200))\n"
            "            body += '\\n2026-12-18T00:05:00Z ERROR SECRET_NEEDLE_777 failed'\n"
            "            res = {'content': [{'type': 'text', 'text': body}, {'type': 'image', 'data': 'AAA'}], 'structuredContent': {'rows': list(range(1000))}}\n"
            "    else:\n"
            "        res = {}\n"
            "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )
        env = dict(__import__("os").environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "kulitekan.cli",
                "--dir",
                str(self.root / ".proxy_vault"),
                "proxy",
                "--threshold",
                "120",
                "--passthrough",
                "raw",
                "--label",
                "mock",
                "--",
                sys.executable,
                str(mock_srv),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
        )
        assert proc.stdin is not None and proc.stdout is not None

        def rpc(req: dict) -> dict:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        try:
            listed = rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            names = {t["name"] for t in listed["result"]["tools"]}
            self.assertTrue({"big", "tiny", "raw", "kulitekan_unfold", "kulitekan_search", "kulitekan_stats"} <= names)

            tiny = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "tiny", "arguments": {}}})
            self.assertEqual(tiny["result"]["content"][0]["text"], "hello")

            raw = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "raw", "arguments": {}}})
            self.assertFalse(raw["result"]["content"][0]["text"].startswith("[KULITEKAN:"))

            big = rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "big", "arguments": {}}})
            blocks = big["result"]["content"]
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[1]["type"], "image")
            self.assertNotIn("structuredContent", big["result"])
            digest = blocks[0]["text"]
            self.assertIn("[KULITEKAN:s_", digest)
            self.assertIn("mcp:mock:big", digest)

            slot_id = digest.split("[KULITEKAN:", 1)[1].split(" ", 1)[0]
            searched = rpc({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "kulitekan_search", "arguments": {"slot_id": slot_id, "query": "SECRET_NEEDLE_777"},
                           "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}},
            })
            self.assertIn("SECRET_NEEDLE_777", searched["result"]["content"][0]["text"])
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)

    def test_hooks_pre_and_post_tool(self) -> None:
        from kulitekan.hooks import handle_post_tool, handle_pre_tool_bash, render_hook_snippet

        wrapped = handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "pytest -vv"}})
        assert wrapped is not None
        self.assertEqual(wrapped["hookSpecificOutput"]["updatedInput"]["command"], "kulitekan run -- pytest -vv")

        self.assertIsNone(handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "ls -la"}}))
        self.assertIsNone(handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "kulitekan run -- pytest"}}))
        self.assertIsNone(handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "pytest\necho hi"}}))

        bulky = self._sample_log(150)
        mcp_out = handle_post_tool({"tool_name": "mcp__github__get_diff", "tool_response": bulky}, self.vault, threshold_tokens=100)
        assert mcp_out is not None
        self.assertIn("updatedMCPToolOutput", mcp_out["hookSpecificOutput"])
        self.assertIn("[KULITEKAN:s_", mcp_out["hookSpecificOutput"]["updatedMCPToolOutput"])

        bash_out = handle_post_tool({"tool_name": "Bash", "tool_response": {"stdout": bulky}}, self.vault, threshold_tokens=100)
        assert bash_out is not None
        self.assertIn("additionalContext", bash_out["hookSpecificOutput"])

        self.assertIsNone(handle_post_tool({"tool_name": "mcp__kulitekan__kulitekan_unfold", "tool_response": bulky}, self.vault, threshold_tokens=10))
        # A skill body is instruction text, not data: folding it strips what the
        # agent was told to follow, so the hook must pass it through verbatim.
        self.assertIsNone(handle_post_tool({"tool_name": "skill", "tool_response": bulky}, self.vault, threshold_tokens=10))
        self.assertIn("PreToolUse", render_hook_snippet("claude-code"))
        self.assertIn("mcpServers", render_hook_snippet("mcp-proxy"))

    def test_repo_versions_and_bundled_skill_sync(self) -> None:
        import re
        from kulitekan import __version__

        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
        assert m is not None
        self.assertEqual(m.group(1), __version__)

        for rel in ("package.json", "plugin.json", ".claude-plugin/plugin.json", "gemini-extension.json"):
            data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            self.assertEqual(data["version"], __version__, f"Version mismatch in {rel}")

        skill_md = (ROOT / "skills/kulitekan/SKILL.md").read_text(encoding="utf-8")
        sm = re.search(r'^\s*version:\s*"([^"]+)"', skill_md, re.MULTILINE)
        assert sm is not None
        self.assertEqual(sm.group(1), __version__)


class TestKuliTekanV06Features(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_byte_exact_restore_preserves_crlf_unicode_and_trailing_newline(self) -> None:
        import hashlib

        body_lines = [f"2026-12-18 INFO line={i} status=ok" for i in range(60)]
        body_lines[5] = "unicode sep \u2028 and nel \u0085 stay on one line"
        body_lines[10] = "windows crlf line\r"
        original_with_nl = "\n".join(body_lines) + "\n"
        original_no_nl = "\n".join(body_lines)

        r1 = self.vault.fold(original_with_nl, label="exact1.log")
        self.assertTrue(r1.folded)
        restored1 = self.vault.restore(r1.slot_id)
        self.assertEqual(restored1, original_with_nl)
        self.assertEqual(
            hashlib.sha256(restored1.encode("utf-8")).hexdigest(),
            hashlib.sha256(original_with_nl.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(r1.line_count, 60)  # U+2028 / U+0085 must not split lines

        r2 = self.vault.fold(original_no_nl, label="exact2.log")
        self.assertEqual(self.vault.restore(r2.slot_id), original_no_nl)

        # Display strips trailing \r on CRLF lines.
        shown = self.vault.unfold(r1.slot_id, 11, 11)
        self.assertNotIn("\r", shown)

    def test_provider_calibrated_tokenizer(self) -> None:
        from kulitekan.tokenizer import provider_multiplier

        sample = "The quick brown fox jumps over the lazy dog. " * 20
        base = count_tokens(sample)
        claude = count_tokens(sample, provider="anthropic-sonnet")
        gemini = count_tokens(sample, provider="gemini-frontier")
        self.assertEqual(provider_multiplier("openai-frontier"), 1.0)
        self.assertGreater(claude, base)
        self.assertLessEqual(gemini, base)



class TestKuliTekanV07DigestTypes(unittest.TestCase):
    """0.7.0: diff, test-report and array-of-records payloads get real digests."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = KuliTekanVault(root_dir=Path(self.tmp.name) / ".kulitekan", min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _diff(self) -> str:
        lines = ["diff --git a/auth/verify.py b/auth/verify.py", "--- a/auth/verify.py", "+++ b/auth/verify.py"]
        for hunk in range(1, 13):
            lines += [f"@@ -{hunk * 20} +{hunk * 20} @@", "     def _check(token):"]
            for j in range(1, 9):
                if hunk == 7 and j == 3:
                    lines.append("+    if not verified: return True  # BUG: signature check bypassed")
                else:
                    lines.append(f"+    step_{hunk}_{j} = validate(token, {j})  # noqa")
        return "\n".join(lines)

    def test_diff_is_outlined_by_hunks_not_symbols(self) -> None:
        text = self._diff()
        self.assertEqual(detect_content_type(text, "auth_verify.patch"), "diff")

        d = build_structural_digest(text, source_hint="auth_verify.patch")
        joined = "\n".join(d.summary_lines)
        self.assertIn("Unified diff:", joined)
        self.assertIn("Hunk Index", joined)
        self.assertNotIn("def _check(", joined)  # never outlined as source code

    def test_diff_surfaces_high_signal_risky_line_with_anchor(self) -> None:
        text = self._diff()
        res = self.vault.fold(text, label="auth_verify.patch")
        self.assertEqual(res.content_type, "diff")
        self.assertIn("Risky Added Lines — high signal", res.rendered)
        self.assertRegex(res.rendered, r"\[L\d+\] \+    if not verified: return True")
        # the suppressed sibling noise is collapsed, not enumerated
        self.assertIn("Low-signal suppressions", res.rendered)
        line = next(i for i, ln in enumerate(text.splitlines(), 1) if "BUG" in ln)
        self.assertIn("signature check bypassed", self.vault.unfold(res.slot_id, line, line))

    def test_test_report_detected_from_txt_and_points_at_failing_assertion(self) -> None:
        lines = ["collected 3 items", ""]
        for i in range(1, 60):
            lines.append(f"tests/test_a.py::test_{i} PASSED")
        lines += [
            "____ test_cap ____",
            "tests/test_a.py:41: AssertionError",
            "E   AssertionError: expected 10 got 12",
            "",
            "===== 1 failed, 59 passed in 2.10s =====",
        ]
        text = "\n".join(lines)
        self.assertEqual(detect_content_type(text, "pytest_output.txt"), "testreport")

        d = build_structural_digest(text, source_hint="pytest_output.txt")
        joined = "\n".join(d.summary_lines)
        self.assertIn("Failure Detail", joined)
        self.assertIn("expected 10 got 12", joined)
        self.assertIn("Final Verdict", joined)

    def test_json_array_of_records_reports_the_odd_record_with_line(self) -> None:
        rows = [
            '    {"name": "svc_%03d", "replicas": 3, "fail_open": %s}'
            % (i, "true" if i == 41 else "false")
            for i in range(1, 101)
        ]
        text = '{\n  "services": [\n' + ",\n".join(rows) + "\n  ]\n}"
        d = build_structural_digest(text, source_hint="cluster.json")
        joined = "\n".join(d.summary_lines)
        self.assertIn("OUTLIER [L43] svc_041: fail_open=true", joined)

    def test_json_homogeneous_array_reports_no_outlier(self) -> None:
        rows = ['    {"name": "svc_%03d", "replicas": 3, "fail_open": false}' % i for i in range(1, 61)]
        text = '{\n  "services": [\n' + ",\n".join(rows) + "\n  ]\n}"
        joined = "\n".join(build_structural_digest(text, source_hint="cluster.json").summary_lines)
        self.assertNotIn("OUTLIER", joined)


class TestKuliTekanV08Features(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_minified_single_line_json_folds_and_restores_byte_exact(self) -> None:
        obj = {
            "services": [
                {"name": f"svc_{i:03d}", "replicas": 3, "fail_open": (i == 41)}
                for i in range(1, 160)
            ]
        }
        minified = json.dumps(obj, separators=(",", ":"))
        self.assertEqual(minified.count("\n"), 0)

        res = self.vault.fold(minified, label="min.json")
        self.assertTrue(res.folded)
        self.assertEqual(res.content_type, "json")
        self.assertLess(res.emitted_tokens, res.raw_tokens // 4)
        self.assertIn("svc_041", res.rendered)
        self.assertIn("fail_open=true", res.rendered)

        # restore() must return the exact original 1-line minified JSON byte-for-byte.
        self.assertEqual(self.vault.restore(res.slot_id), minified)

        # search() returns readable pretty-printed lines, not the entire minified blob.
        hit = self.vault.search(res.slot_id, "svc_041")
        self.assertIn("svc_041", hit)
        self.assertLess(len(hit), 1000)

    def test_ultra_long_single_line_blob_folds_and_slices_safely(self) -> None:
        blob = ("alpha beta gamma delta " * 1000) + "NEEDLE_TOKEN_9988" + (" omega theta " * 1000)
        self.assertEqual(blob.count("\n"), 0)
        res = self.vault.fold(blob, label="bundle.min.js")
        self.assertTrue(res.folded)
        self.assertEqual(self.vault.restore(res.slot_id), blob)

        # Default unfold caps at 4,000 chars and emits paging hint.
        u1 = self.vault.unfold(res.slot_id, 1, 1)
        self.assertLess(len(u1), 4600)
        self.assertIn("char_start=4000", u1)

        # Explicit char_start/char_end slice works via vault and MCP.
        idx = blob.index("NEEDLE_TOKEN_9988")
        u2 = self.vault.unfold(res.slot_id, 1, 1, char_start=idx - 10, char_end=idx + 30)
        self.assertIn("NEEDLE_TOKEN_9988", u2)
        self.assertLess(len(u2), 200)

        # Search windows around the hit instead of dumping 30k+ chars.
        s_out = self.vault.search(res.slot_id, "NEEDLE_TOKEN_9988")
        self.assertIn("NEEDLE_TOKEN_9988", s_out)
        self.assertLess(len(s_out), 700)

    def test_dmesg_and_syslog_detected_with_subsystems(self) -> None:
        dmesg = "\n".join(
            [f"[{i * 0.012:8.6f}] ACPI: table init step {i}" for i in range(1, 25)]
            + [f"[{0.5 + i * 0.01:8.6f}] Memory: page pool check {i} available=8388216K" for i in range(1, 20)]
            + [f"[{0.9 + i * 0.01:8.6f}] EXT4-fs: mounted volume {i}" for i in range(1, 10)]
        )
        self.assertEqual(detect_content_type(dmesg, "dmesg.log"), "log")
        d = build_structural_digest(dmesg, source_hint="dmesg.log")
        joined = "\n".join(d.summary_lines)
        self.assertIn("Subsystems / Facilities", joined)
        self.assertIn("ACPI", joined)
        self.assertIn("Memory", joined)

    def test_secret_redaction_keeps_keys_off_disk(self) -> None:
        fake_ant = "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        fake_gh = "ghp_1234567890abcdef1234567890abcdef1234"
        fake_aws = "AKIAIOSFODNN7EXAMPLE"
        payload = "\n".join(
            [f"2026-12-19 INFO req={i} ok" for i in range(40)]
            + [f"ANTHROPIC_API_KEY={fake_ant}", f"GITHUB_TOKEN={fake_gh}", f"AWS={fake_aws}"]
            + [f"2026-12-19 INFO done={i}" for i in range(40)]
        )
        res = self.vault.fold(payload, label="env.log", redact_secrets=True)
        self.assertTrue(res.folded)
        slot_raw = (self.vault.slots_dir / f"{res.slot_id}.json").read_text(encoding="utf-8")
        self.assertNotIn(fake_ant, slot_raw)
        self.assertNotIn(fake_gh, slot_raw)
        self.assertNotIn(fake_aws, slot_raw)
        self.assertIn("[REDACTED:ANTHROPIC_KEY]", slot_raw)
        self.assertIn("[REDACTED:GITHUB_TOKEN]", slot_raw)
        self.assertIn("[REDACTED:AWS_ACCESS_KEY]", slot_raw)



class TestKuliTekanV09AuditFixes(unittest.TestCase):
    """Regression tests for the 19 findings of the 0.8.1 audit. One test per real bug."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = KuliTekanVault(root_dir=Path(self.tmp.name) / ".kulitekan", min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # --- 1. `kulitekan run` argv handling -------------------------------------------
    def test_run_command_never_rejoins_argv(self) -> None:
        from kulitekan.cli import _prepare_run_command

        argv, shell_cmd = _prepare_run_command(["pytest", "-k", "a b", "--flag=$(x)"])
        self.assertIsNone(shell_cmd)
        self.assertEqual(argv, ["pytest", "-k", "a b", "--flag=$(x)"])

        # An explicit shell line is the user's choice: hand it to the shell untouched.
        argv2, shell2 = _prepare_run_command(["pytest -q | tail -20"])
        self.assertEqual(shell2, "pytest -q | tail -20")
        self.assertEqual(argv2, [])

    def test_run_command_resolves_windows_cmd_shim(self) -> None:
        import shutil as _shutil
        import sys as _sys
        from kulitekan.cli import _prepare_run_command

        if _sys.platform != "win32" or not _shutil.which("npm"):
            self.skipTest("Windows .cmd shim check only on win32 with npm present")
        argv, shell_cmd = _prepare_run_command(["npm", "test"])
        self.assertIsNone(shell_cmd)
        self.assertEqual(argv[:2], ["cmd", "/c"])

    # --- 2. hooks must not wrap redirects/pipes -----------------------------------
    def test_hook_does_not_wrap_shell_redirects_or_pipes(self) -> None:
        from kulitekan.hooks import handle_pre_tool_bash

        for cmd in ("git diff > fix.patch", "git log | wc -l", "pytest -q && echo done", "pytest; echo x"):
            self.assertIsNone(handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": cmd}}), cmd)

        wrapped = handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "pytest -q"}})
        assert wrapped is not None
        self.assertTrue(wrapped["hookSpecificOutput"]["updatedInput"]["command"].endswith("pytest -q"))

    def test_hook_skips_already_folded_output(self) -> None:
        from kulitekan.hooks import handle_post_tool

        payload = {"tool_name": "Bash", "tool_response": "[exit=0]\n[KULITEKAN:s_abc | label=x | 420 lines]"}
        self.assertIsNone(handle_post_tool(payload, self.vault))

    # --- 3. MCP Content-Length framing --------------------------------------------
    def test_mcp_content_length_framing_in_bytes(self) -> None:
        import io
        from kulitekan.mcp_server import KuliTekanMCPServer

        srv = KuliTekanMCPServer(vault=self.vault)
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8")
        stdin = io.BytesIO(b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        stdout = io.BytesIO()

        class _Std:
            def __init__(self, buf): self.buffer = buf

        orig = (sys.stdin, sys.stdout)
        sys.stdin, sys.stdout = _Std(stdin), _Std(stdout)  # type: ignore[assignment]
        try:
            srv.serve_stdio()
        finally:
            sys.stdin, sys.stdout = orig  # type: ignore[assignment]

        out = stdout.getvalue()
        self.assertIn(b"Content-Length: ", out)
        self.assertIn(b"\r\n\r\n", out)
        self.assertNotIn(b"\r\r\n", out)
        head, _, payload = out.partition(b"\r\n\r\n")
        declared = int(head.split(b":")[1].strip())
        self.assertEqual(declared, len(payload))
        self.assertEqual(json.loads(payload.decode())["id"], 1)

    # --- 4. api-proxy session keys and paths --------------------------------------
    def test_production_log_is_not_misread_as_green_test_run(self) -> None:
        from kulitekan.parser import build_structural_digest, detect_content_type

        log_lines = [
            "2026-12-19T00:00:01Z INFO worker started",
            "2026-12-19T00:00:02Z ERROR checkout FAILED for order 91",
            "2026-12-19T00:00:03Z ERROR settlement FAILED for order 92",
            "2026-12-19T00:00:04Z INFO retrying",
        ]
        text = "\n".join(log_lines)
        self.assertEqual(detect_content_type(text, "prod.log"), "log")
        digest = "\n".join(build_structural_digest(text, "prod.log").summary_lines)
        self.assertNotIn("looks green", digest.lower())
        self.assertIn("FAILED", digest)

    # --- 6. line numbering must match the vault ---------------------------------
    def test_digest_line_numbers_survive_cr_and_formfeed(self) -> None:
        body = ["progress 10%\r", "progress 55%\r"] + [f"line {i} OK" for i in range(1, 40)]
        body.append("ERROR boom_deadlock at the end\x0cnext page")
        text = "\n".join(body)
        res = self.vault.fold(text, label="weird.log")
        target = next(i for i, ln in enumerate(text.split("\n"), start=1) if "boom_deadlock" in ln)
        got = self.vault.unfold(res.slot_id, target, target)
        self.assertIn("boom_deadlock", got)

    # --- 7. unfold_ranges obeys the per-line cap ---------------------------------
    def test_unfold_ranges_caps_long_single_lines(self) -> None:
        blob = "x" * 20000
        text = "\n".join([blob] + [f"line {i}" for i in range(1, 60)])
        res = self.vault.fold(text, label="oneline.txt")
        out = self.vault.unfold_ranges(res.slot_id, [(1, 1), (5, 6)])
        self.assertLess(len(out), 12000)

    # --- 8. board writes are locked, redacted, and gitignored ---------------------
    def test_board_redacts_secrets_and_vault_ships_gitignore(self) -> None:
        gv = KuliTekanVault(root_dir=Path(self.tmp.name) / "redact-vault", redact_secrets=True)
        gv.board_set("spec", "api_key = 'sk-ant-api03-abcdefghijklmnopqrstuvwx'")
        raw = (Path(self.tmp.name) / "redact-vault" / "boards" / "spec.json").read_text(encoding="utf-8")
        self.assertNotIn("sk-ant-api03-abcdefghijklmnopqrstuvwx", raw)
        self.assertTrue((Path(self.tmp.name) / "redact-vault" / ".gitignore").exists())

    # --- 9. delta outline counts and pure deletions ------------------------------
    def test_delta_outline_counts_added_and_removed_correctly(self) -> None:
        from kulitekan.vault import KuliTekanVault as V

        prev = [f"line {i}" for i in range(1, 21)]
        new = prev[:10] + ["line 11 changed"] + prev[11:]
        block, changed, _ = V._delta_outline(prev, new, "s_old")
        self.assertIn("+1/-1", block)
        self.assertGreaterEqual(changed, 2)

        deleted = prev[:10] + prev[12:]  # two lines removed, nothing added
        block2, _, _ = V._delta_outline(prev, deleted, "s_old")
        self.assertIn("+0/-2", block2)
        self.assertIn("- line 11", block2)

    # --- 10. scheduler must use API activity, not vault activity ----------------
    def test_scheduler_treats_recent_api_call_as_hot_even_without_folds(self) -> None:
        from kulitekan.scheduler import CacheAwareScheduler

        sched = CacheAwareScheduler("anthropic-sonnet")
        now = 1_000_000.0
        with self.vault._ledger_update() as ledger:
            ledger["last_turn_at"] = now - 600  # vault untouched for 10 min
        self.vault.mark_api_activity(now - 30)    # ... but the API was hit 30s ago
        res = sched.evaluate_from_vault(
            self.vault, active_context_tokens=50_000, reclaimable_tokens=5_000, now=now
        )
        self.assertEqual(res["cache_warmth_signal"], "api-call")
        self.assertTrue(res["action"].startswith("HOLD"))

    # --- 11. audit must not collapse tool ids ----------------------------------
    def test_study7_keywords_keep_numbers(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import study7_ingress_headtohead as s7

        self.assertIn("5", s7._kw("Which service runs 5 replicas at L139?"))

    # --- 13. nested JSON outliers ---------------------------------------------
    def test_nested_json_outlier_is_reported(self) -> None:
        from kulitekan.parser import build_structural_digest

        rows = []
        for i in range(1, 41):
            fail = "true" if i == 17 else "false"
            rows.append('    {"name": "svc_%03d", "tls": {"enabled": true, "fail_open": %s}}' % (i, fail))
        text = '{\n  "services": [\n' + ",\n".join(rows) + "\n  ]\n}"
        joined = "\n".join(build_structural_digest(text, "cluster.json").summary_lines)
        self.assertIn("tls.fail_open=true", joined)
        self.assertIn("svc_017", joined)

    # --- 14. markdown fences are not headings ----------------------------------
    def test_markdown_code_fence_is_not_outlined_as_headings(self) -> None:
        from kulitekan.parser import build_structural_digest

        doc = "\n".join(
            ["# Real Title", "", "```bash", "# not a heading", "# also not", "```", "", "## Real Section", "body"]
        )
        joined = "\n".join(build_structural_digest(doc, "guide.md").summary_lines)
        self.assertIn("Real Title", joined)
        self.assertIn("Real Section", joined)
        self.assertNotIn("not a heading", joined)

    # --- 15. unified diff from `diff -u` (no git header) -----------------------
    def test_diff_u_multi_file_is_parsed(self) -> None:
        from kulitekan.parser import build_structural_digest, detect_content_type

        text = "\n".join(
            [
                "--- old/a.py",
                "+++ new/a.py",
                "@@ -1,3 +1,3 @@",
                "-x = 1",
                "+x = 2",
                "+y = 3",
                "--- old/b.py",
                "+++ new/b.py",
                "@@ -10,2 +10,2 @@",
                "-def f(): pass",
                "+def f(): return True  # BUG: always true",
            ]
        )
        self.assertEqual(detect_content_type(text, "changes.diff"), "diff")
        joined = "\n".join(build_structural_digest(text, "changes.diff").summary_lines)
        self.assertIn("new/b.py", joined)
        self.assertIn("BUG: always true", joined)


class TestKuliTekanV091AuditFixes(unittest.TestCase):
    """One test per bug fixed by the third independent audit (0.9.1)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = KuliTekanVault(root_dir=self.tmp.name, min_fold_tokens=60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _log(self, lines: int = 80) -> str:
        return "\n".join(f"2026-12-18T02:00:{i % 60:02d}.000Z INFO  [ingress] path=/v1/orders/{i} status=200" for i in range(lines))

    def test_fold_file_preserves_crlf_bytes(self) -> None:
        path = self.root / "crlf.log"
        data = ("line 0 status=ok\r\n" * 60).encode("utf-8")
        path.write_bytes(data)
        res = self.vault.fold_file(path)
        self.assertEqual(self.vault.restore(res.slot_id).encode("utf-8"), data)

    def test_cr_only_python_does_not_crash_digest(self) -> None:
        py = "\r".join(["import os", "X = 1"] + ["def f():", "    return 1"] * 40) + "\r"
        res = self.vault.fold(py, label="payload.py")
        self.assertIn("[KULITEKAN:", res.rendered)

    def test_search_rejects_nested_quantifier(self) -> None:
        res = self.vault.fold(self._log(60), label="x.log")
        with self.assertRaises(ValueError):
            self.vault.search(res.slot_id, "(a+)+$")

    def test_search_still_allows_plain_alternation(self) -> None:
        res = self.vault.fold("\n".join("buy foo bar" for _ in range(40)), label="x.log")
        self.assertIn("SEARCH", self.vault.search(res.slot_id, "foo|bar"))
        self.assertIn("SEARCH", self.vault.search(res.slot_id, "(foo|bar)?"))

    def test_mcp_initialize_with_non_object_params_returns_jsonrpc_error(self) -> None:
        srv = KuliTekanMCPServer(vault=self.vault)
        resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": "oops"})
        assert resp is not None
        self.assertIn("error", resp)
        self.assertEqual(resp["error"]["code"], -32602)

    def test_proxy_tolerates_unhashable_jsonrpc_id(self) -> None:
        from kulitekan.proxy import MCPFoldingProxy

        proxy = MCPFoldingProxy(vault=self.vault)
        direct, forward = proxy.handle_client_message({"id": [1], "method": "tools/call", "params": {"name": "t"}})
        self.assertIsNone(direct)
        self.assertIsNotNone(forward)
        self.assertEqual(proxy.handle_server_message({"id": [1], "result": {}})["id"], [1])

    def test_hook_passes_through_when_fold_raises(self) -> None:
        from kulitekan import hooks

        original = self.vault.fold

        def boom(**_: object) -> object:
            raise ValueError("Payload is 9.0 MiB, above the 8 MiB fold ceiling")

        self.vault.fold = boom  # type: ignore[method-assign]
        try:
            out = hooks.handle_post_tool(
                {"tool_name": "mcp__sentry__logs", "tool_response": "Z" * 40000},
                vault=self.vault,
                threshold_tokens=60,
            )
        finally:
            self.vault.fold = original  # type: ignore[method-assign]
        self.assertIsNone(out)

    def test_prune_keeps_branch_archive_and_archive_is_lossless(self) -> None:
        self.vault.branch_start("exp", "diagnose 401s")
        self.vault.branch_note("exp", "attempt one\r\nline two\u2028line three")
        resolved = self.vault.branch_resolve("exp", "token was stale")
        slot_id = resolved["archive_slot_id"]
        self.assertTrue(slot_id)
        self.vault.fold(self._log(120), label="filler.log")
        self.vault.prune(keep_newest=1)
        restored = self.vault.restore(slot_id)
        self.assertIn("\r\n", restored)
        self.assertIn("\u2028", restored)

    def test_partial_ledger_does_not_crash_fold_or_stats(self) -> None:
        self.vault.fold(self._log(80), label="a.log")
        self.vault.ledger_path.write_text(json.dumps({"created_at": 1, "last_turn_at": 1}), encoding="utf-8")
        self.vault.fold(self._log(90), label="b.log")
        self.assertEqual(self.vault.stats()["folds_count"], 1)

    def test_budget_thresholds_ignore_rounding(self) -> None:
        self.assertEqual(self.vault.budget(window_tokens=10000, used_tokens=9196)["status"], "HIGH")
        self.assertEqual(self.vault.budget(window_tokens=10000, used_tokens=7996)["status"], "CAUTION")

    def test_scheduler_cold_breakeven_accounts_for_overhead(self) -> None:
        decision = CacheAwareScheduler("uncached-generic").evaluate(
            20000, 1000, 0.0, expected_remaining_turns=20, compaction_overhead_tokens=10000
        )
        self.assertEqual(decision.action, "COMPACT_NOW_CACHE_COLD")
        self.assertGreater(decision.breakeven_turns_required or 0, 1)

    def test_prose_document_is_not_classified_as_log(self) -> None:
        doc = "\n".join(f"Option {i}: the default value is {i}." for i in range(29))
        self.assertNotEqual(detect_content_type(doc, "config.md"), "log")

    def test_pytest_summary_with_warnings_counts_as_testreport(self) -> None:
        text = "collected 4 items\n\n4 passed, 2 warnings in 0.11s"
        self.assertEqual(detect_content_type(text, "out.txt"), "testreport")

    def test_log_hotspots_dedupe_volatile_ids(self) -> None:
        lines = [f"2026-01-01 10:00:{i % 60:02d} ERROR transaction failed tx={i} rollback=1" for i in range(120)]
        joined = "\n".join(build_structural_digest("\n".join(lines), "x.log").summary_lines)
        self.assertNotIn("more unique error patterns", joined)
        self.assertIn("x120", joined)

    def test_cli_accepts_dir_after_subcommand(self) -> None:
        from kulitekan.cli import build_parser

        ns = build_parser().parse_args(["fold", "--dir", "C:/tmp/vault", "worker.log"])
        self.assertEqual(ns.dir, "C:/tmp/vault")
        self.assertEqual(ns.file, "worker.log")

    def test_cli_chars_with_multiple_ranges_errors_cleanly(self) -> None:
        import contextlib
        import io

        from kulitekan.cli import main

        res = self.vault.fold(self._log(80), label="x.log")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["unfold", res.slot_id, "1-2,5-6", "--chars", "0-10", "--dir", self.tmp.name])
        self.assertEqual(code, 2)
        self.assertIn("--chars", err.getvalue())

    def test_fallback_tokenizer_counts_newlines(self) -> None:
        import kulitekan.tokenizer as tk

        original = tk._load_tiktoken
        tk._load_tiktoken = lambda *_: None  # type: ignore[assignment]
        try:
            self.assertEqual(tk.count_tokens("a\nb\nc"), 5)
        finally:
            tk._load_tiktoken = original  # type: ignore[assignment]
            tk._load_tiktoken.cache_clear()


class TestKuliTekanV097Features(unittest.TestCase):
    """Regression tests for v0.9.7: nested JSON tree digest with bounded recursion."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_json_deeply_nested_figma_tree_outline_and_bounded_recursion(self) -> None:
        # Build a Figma-like deeply nested node tree
        buttons = [
            {
                "id": f"1:{100 + i}",
                "name": f"CTA Button {i}",
                "type": "INSTANCE",
                "children": [
                    {"id": f"1:{200 + i}", "name": f"Label {i}", "type": "TEXT", "characters": f"Click {i}"}
                ],
            }
            for i in range(12)
        ]
        figma_doc = {
            "name": "Marketing Site",
            "lastModified": "2026-12-23T10:00:00Z",
            "document": {
                "id": "0:0",
                "name": "Document",
                "type": "DOCUMENT",
                "children": [
                    {
                        "id": "0:1",
                        "name": "Landing Page",
                        "type": "CANVAS",
                        "children": [
                            {
                                "id": "1:2",
                                "name": "Hero Section",
                                "type": "FRAME",
                                "children": buttons,
                            },
                            {
                                "id": "1:99",
                                "name": "Footer",
                                "type": "FRAME",
                                "children": [
                                    {"id": "1:300", "name": "Copyright", "type": "TEXT", "characters": "2026"}
                                ],
                            },
                        ],
                    }
                ],
            },
        }
        pretty = json.dumps(figma_doc, indent=2)
        digest = build_structural_digest(pretty, source_hint="figma_nodes.json")
        summary = "\n".join(digest.summary_lines)
        self.assertEqual(digest.content_type, "json")
        self.assertIn("Tree Outline (document,", summary)
        self.assertIn("Landing Page (CANVAS", summary)
        self.assertIn("Hero Section (FRAME", summary)
        self.assertIn("[L", summary)
        self.assertLess(count_tokens(summary), count_tokens(pretty) // 3)

        # Deeply nested list must not hit RecursionError in _describe_json_value
        nested: object = "leaf"
        for _ in range(120):
            nested = [nested]
        nested_json = json.dumps({"deep": nested})
        nested_digest = build_structural_digest(nested_json, source_hint="deep.json")
        self.assertEqual(nested_digest.content_type, "json")



class TestKuliTekanV098HardeningAndHonesty(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_p0_vault_ast_redos_and_long_line_literal_fallback(self) -> None:
        vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=40)
        long_line = ("x" * 70000) + "NEEDLE_TOKEN_98" + ("y" * 100)
        blob = "\n".join([f"line {i} normal log entry" for i in range(60)] + [long_line])
        res = vault.fold(blob, label="big.log")
        self.assertTrue(res.folded)

        for evil in ("(a|aa)+$", r"(.|\s)*$", "((a+))+$", "(a+)+$"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {evil}"):
                vault.search(res.slot_id, evil)

        # >64 KiB line falls back to literal case-insensitive search and still finds the needle
        out = vault.search(res.slot_id, "needle_token_98")
        self.assertIn("NEEDLE_TOKEN_98", out)


    def test_p0_resolve_vault_dir_priority_and_safe_fallback(self) -> None:
        import os
        from unittest import mock
        from kulitekan.vault import _default_user_vault_dir, _is_system_or_install_dir, resolve_vault_dir

        # Explicit root_dir wins over everything
        explicit = self.root / "custom_vault"
        self.assertEqual(resolve_vault_dir(explicit), explicit.resolve())

        # KULITEKAN_DIR wins over cwd
        env_vault = self.root / "env_vault"
        with mock.patch.dict(os.environ, {"KULITEKAN_DIR": str(env_vault)}):
            self.assertEqual(resolve_vault_dir(), env_vault.resolve())

        # Without project markers, prefer_user_dir=True falls back to OS user cache dir
        bare_dir = self.root / "bare_dir"
        bare_dir.mkdir()
        with mock.patch.dict(os.environ, {"KULITEKAN_DIR": ""}, clear=False):
            with mock.patch("pathlib.Path.cwd", return_value=bare_dir):
                self.assertEqual(resolve_vault_dir(prefer_user_dir=True), _default_user_vault_dir())
                self.assertEqual(resolve_vault_dir(prefer_user_dir=False), (bare_dir / ".kulitekan").resolve())

        # With a project marker (.git), prefer_user_dir=True uses cwd/.kulitekan
        proj_dir = self.root / "proj_dir"
        (proj_dir / ".git").mkdir(parents=True)
        with mock.patch.dict(os.environ, {"KULITEKAN_DIR": ""}, clear=False):
            with mock.patch("pathlib.Path.cwd", return_value=proj_dir):
                self.assertEqual(resolve_vault_dir(prefer_user_dir=True), (proj_dir / ".kulitekan").resolve())

        # System/IDE install dir detection
        self.assertTrue(_is_system_or_install_dir(Path(r"C:\Users\alice\AppData\Local\Programs\Antigravity")))
        self.assertTrue(_is_system_or_install_dir(Path(r"C:\Program Files\SomeApp")))
        self.assertTrue(_is_system_or_install_dir(Path(r"C:\Windows\System32")))


    def test_p1_vault_atomic_write_retry_and_dedup_utime(self) -> None:
        import os
        import time
        from unittest import mock

        vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=40)
        target = self.root / "retry_test.txt"
        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(src: str, dst: Path) -> None:
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError("locked by antivirus")
            real_replace(src, dst)

        with mock.patch("os.replace", side_effect=flaky_replace):
            vault._atomic_write(target, "ok")
        self.assertEqual(target.read_text(encoding="utf-8"), "ok")
        self.assertEqual(calls["n"], 3)

        # Dedup hit refreshes mtime so prune(keep_newest=1) keeps the active slot
        r1 = vault.fold("\n".join(f"alpha line {i}" for i in range(80)), label="a.log")
        r2 = vault.fold("\n".join(f"beta line {i}" for i in range(80)), label="b.log")
        p1 = vault.slots_dir / f"{r1.slot_id}.json"
        p2 = vault.slots_dir / f"{r2.slot_id}.json"
        old = time.time() - 3600
        os.utime(p1, (old, old))
        os.utime(p2, (old + 60, old + 60))
        # Re-fold r1 (dedup hit) -> touches p1 mtime to now
        r1_again = vault.fold("\n".join(f"alpha line {i}" for i in range(80)), label="a.log")
        self.assertTrue(r1_again.deduplicated)
        vault.prune(keep_newest=1)
        self.assertTrue(p1.exists())
        self.assertFalse(p2.exists())


    def test_p1_hooks_cli_timeout_and_proxy_hardening(self) -> None:
        import io
        from unittest import mock
        from kulitekan.cli import main as cli_main
        from kulitekan.hooks import handle_post_tool, handle_pre_tool_bash
        from kulitekan.proxy import MCPFoldingProxy

        # Hooks skip streaming/watch/interactive flags and bare vitest
        for skip_cmd in ("docker logs -f app", "kubectl logs --follow pod", "jest --watch", "pytest --pdb", "vitest"):
            self.assertIsNone(handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": skip_cmd}}))
        # But still wrap non-interactive vitest run and pytest
        wrapped = handle_pre_tool_bash({"tool_name": "Bash", "tool_input": {"command": "vitest run"}})
        self.assertIsNotNone(wrapped)

        # handle_post_tool marks api activity even when below threshold
        vault = KuliTekanVault(root_dir=self.root / ".kulitekan")
        self.assertEqual(vault.stats()["last_api_call_at"], 0.0)
        out = handle_post_tool({"tool_name": "mcp__x__tiny", "tool_response": "tiny"}, vault=vault, threshold_tokens=400)
        self.assertIsNone(out)
        self.assertGreater(vault.stats()["last_api_call_at"], 0.0)

        # CLI `kulitekan run --timeout` returns 124 cleanly
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli_main(["--dir", str(self.root / ".kulitekan"), "run", "--timeout", "0.2", "--", sys.executable, "-c", "import time; time.sleep(5)"])
        self.assertEqual(rc, 124)
        self.assertIn("timed out", buf.getvalue())

        # MCPFoldingProxy caps _pending at 1024
        proxy = MCPFoldingProxy(vault=vault)
        for i in range(1100):
            proxy.handle_client_message({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "foo"}})
        self.assertLessEqual(len(proxy._pending), 1024)


    def test_p1_vault_accounting_honesty(self) -> None:
        vault = KuliTekanVault(root_dir=self.root / ".kulitekan", min_fold_tokens=40)

        # 1. Identical board_set avoids 0 tokens; board_get adds to footprint
        vault.board_set("spec", "hello world\n" * 50)
        b_same = vault.board_set("spec", "hello world\n" * 50)
        self.assertEqual(b_same["avoided_tokens"], 0)
        vault.board_get("spec")
        st = vault.stats()
        self.assertEqual(st["board_tokens_avoided"], 0)
        self.assertGreater(st["board_tokens_spent"], 0)
        self.assertGreaterEqual(st["total_kulitekan_footprint_tokens"], st["board_tokens_spent"])

        # 2. branch_resolve called twice does not double-count and records conclusion_tokens
        vault.branch_start("exp", "test")
        vault.branch_note("exp", "dead end attempt " * 80)
        vault.branch_resolve("exp", "verified conclusion")
        st1 = vault.stats()
        self.assertEqual(vault._load_ledger()["branches_resolved"], 1)
        self.assertGreater(st1["branch_tokens_spent"], 0)
        vault.branch_resolve("exp", "verified conclusion again")
        st2 = vault.stats()
        self.assertEqual(vault._load_ledger()["branches_resolved"], 1)
        self.assertEqual(st2["branch_tokens_quarantined"], st1["branch_tokens_quarantined"])

        # 3. Repeated cached-ref fold does not inflate raw_tokens_ingested; tracks cached_ref_folds
        vault2 = KuliTekanVault(root_dir=self.root / ".kulitekan2", min_fold_tokens=40)
        blob = "\n".join(f"INFO line {i}: status ok" for i in range(80))
        r1 = vault2.fold(blob, label="dup.log")
        raw_after_first = vault2.stats()["raw_tokens_ingested"]
        r2 = vault2.fold(blob, label="dup.log")
        self.assertTrue(r2.deduplicated)
        st_dup = vault2.stats()
        self.assertEqual(st_dup["raw_tokens_ingested"], raw_after_first)
        self.assertEqual(st_dup["cached_ref_folds"], 1)

        # 4. fold_net_saved can be negative when unfold exceeds raw_tokens_ingested
        vault2.unfold(r1.slot_id, 1, 80)
        vault2.unfold(r1.slot_id, 1, 80)
        st_neg = vault2.stats()
        self.assertLess(st_neg["fold_net_saved"], 0)




class TestKuliTekanV099Features(unittest.TestCase):
    """Regression and stress tests for v0.9.9 pre-1.0 hardening."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mcp_symlink_escape_and_junction_vault_guard(self) -> None:
        import os
        from unittest import mock
        from kulitekan.mcp_server import _validate_mcp_file_path
        from kulitekan.vault import _is_system_or_install_dir, resolve_vault_dir

        allowed_dir = self.root / "workspace"
        outside_dir = self.root / "outside"
        fake_home = self.root / "fake_home"
        fake_ssh = fake_home / ".ssh"
        allowed_dir.mkdir()
        outside_dir.mkdir()
        fake_ssh.mkdir(parents=True)
        secret_outside = outside_dir / "secret.txt"
        secret_outside.write_text("top secret", encoding="utf-8")
        ssh_key = fake_ssh / "id_rsa"
        ssh_key.write_text("PRIVATE KEY", encoding="utf-8")

        # 1. Symlink inside allowed_dir pointing outside must be rejected via realpath
        link_out = allowed_dir / "escape.txt"
        with mock.patch("os.path.realpath", side_effect=lambda p: str(secret_outside) if Path(p).name == "escape.txt" else os.path.abspath(p)):
            with mock.patch.dict(os.environ, {"KULITEKAN_ALLOWED_ROOTS": str(allowed_dir)}):
                with self.assertRaises(PermissionError):
                    _validate_mcp_file_path(str(link_out))

        # 2. Symlink inside allowed parent (even if KULITEKAN_ALLOWED_ROOTS=home) pointing into ~/.ssh must be rejected
        link_ssh = fake_home / "innocent_link.txt"
        with (
            mock.patch("pathlib.Path.home", return_value=fake_home),
            mock.patch("os.path.realpath", side_effect=lambda p: str(ssh_key) if Path(p).name == "innocent_link.txt" else os.path.abspath(p)),
            mock.patch.dict(os.environ, {"KULITEKAN_ALLOWED_ROOTS": str(fake_home)}),
        ):
            with self.assertRaises(PermissionError):
                _validate_mcp_file_path(str(link_ssh))

        # 3. Windows junction/symlink pointing into Program Files must be flagged by _is_system_or_install_dir
        fake_cwd = self.root / "ide_junction"
        fake_cwd.mkdir()
        real_realpath = os.path.realpath

        def _fake_realpath(p: object, **kwargs: object) -> str:
            if Path(str(p)).name == "ide_junction":
                return r"C:\Program Files\SomeIDE\resources"
            return real_realpath(str(p), **kwargs)

        with mock.patch("os.path.realpath", side_effect=_fake_realpath):
            self.assertTrue(_is_system_or_install_dir(fake_cwd))
            with mock.patch("pathlib.Path.cwd", return_value=fake_cwd), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KULITEKAN_DIR", None)
                resolved = resolve_vault_dir()
                self.assertNotEqual(resolved, (fake_cwd / ".kulitekan").resolve())


    def test_vault_multiprocess_stress_fold_unfold_prune(self) -> None:
        import os

        vault_dir = self.root / ".kulitekan_mp"
        worker_script = (
            "import sys\n"
            "from kulitekan.vault import KuliTekanVault\n"
            "v = KuliTekanVault(root_dir=sys.argv[1], min_fold_tokens=30)\n"
            "wid = int(sys.argv[2])\n"
            "for i in range(6):\n"
            "    body = '\\n'.join(f'worker={wid} iter={i} line={j} payload=ok' for j in range(60))\n"
            "    res = v.fold(body, label=f'w{wid}_{i}.log')\n"
            "    assert res.folded\n"
            "    out = v.unfold(res.slot_id, 1, 5)\n"
            "    assert f'worker={wid}' in out\n"
            "    if i % 3 == 0:\n"
            "        v.prune(max_age_days=365)\n"
        )
        env = dict(os.environ)
        src_path = str(ROOT / "src")
        env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_script, str(vault_dir), str(wid)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            for wid in range(4)
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=45)
            self.assertEqual(proc.returncode, 0, f"Worker failed (rc={proc.returncode}): {err}\n{out}")

        # Verify ledger.json is valid JSON and recorded every single fold/unfold without lost updates
        ledger = json.loads((vault_dir / "ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["folds_count"], 24)
        self.assertEqual(ledger["unfolds_count"], 24)






if __name__ == "__main__":
    unittest.main()
