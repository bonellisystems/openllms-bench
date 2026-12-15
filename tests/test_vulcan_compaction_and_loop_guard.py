#!/usr/bin/env python3
"""Unit & E2E tests for sticky epoch_stride hysteresis, separate keep_recent_reasoning_turns,
and opt-in reasoning --loop-guard in openllms-bench/benchmarks/{context_compaction,vulcan_proxy}.py.

Directly reproduces and verifies the fix for the 20-turn 32K thinking storm KV-thrash bug.
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import context_compaction as CC  # noqa: E402
import vulcan_proxy as VP  # noqa: E402


def _make_turn(
    turn_idx: int,
    *,
    reasoning_chars: int = 1_500,
    repetitive_reasoning: bool = False,
    tool_chars: int = 2_400,
) -> list[dict]:
    tc_id = f"call_t_{turn_idx:04d}"
    if repetitive_reasoning:
        prefix = f"Initial analysis for turn {turn_idx}: checking module invariants and edge cases.\n"
        loop_unit = (
            "Wait let me double check the exact alignment offset before deciding which branch to edit next.\n"
        )
        tail = f"\nConclusion for turn {turn_idx}: invoke run_command to verify.\n"
        reps = max(1, (reasoning_chars - len(prefix) - len(tail)) // len(loop_unit))
        rc = prefix + (loop_unit * reps) + tail
    else:
        # High-diversity non-repetitive reasoning text (~reasoning_chars)
        chunks = []
        k = 0
        cur_len = 0
        while cur_len < reasoning_chars:
            line = f"Turn {turn_idx} step {k:04d}: verifying invariant alpha_{turn_idx}_{k} against beta_{k * 7 + turn_idx}.\n"
            chunks.append(line)
            cur_len += len(line)
            k += 1
        rc = "".join(chunks)[:reasoning_chars]

    tool_line = f"turn={turn_idx} file=src/mod_{turn_idx}.py status=ok detail="
    tool_body = (tool_line + ("a" * max(0, tool_chars - len(tool_line))))[:tool_chars]
    return [
        {
            "role": "assistant",
            "content": f"Executing step {turn_idx}.",
            "reasoning_content": rc,
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "run_command", "arguments": json.dumps({"cmd": f"test_{turn_idx}"})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": tc_id,
            "name": "run_command",
            "content": json.dumps({"exit_code": 0, "stdout": tool_body, "stderr": ""}),
        },
    ]


class _TestHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestCompactionThinkingStormFix(unittest.TestCase):
    def test_20_turn_32k_thinking_storm_after_warmup_advances_at_most_twice_and_stays_kv_hot(self):
        """Reproduce the live bug: 40 normal turns followed by a 20-turn 32K-token thinking storm."""
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(
            trigger_tokens=180_000,
            trigger_tool_msgs=80,
            keep_recent_turns=25,
            keep_recent_reasoning_turns=4,
            epoch_stride=12,
            max_emergency_tokens=450_000,
        )

        msgs: list[dict] = [
            {"role": "system", "content": "You are a systems engineer."},
            {"role": "user", "content": "Diagnose and resolve the test failure."},
        ]
        # 40 normal warmup turns (~2K tokens each -> ~80K tokens)
        for i in range(40):
            msgs.extend(_make_turn(i, reasoning_chars=2_000, tool_chars=2_400))

        # Run 20 consecutive 32K-token (~112,000-char) thinking-storm turns
        prev_out: list[dict] | None = None
        epoch_turns: list[int] = []
        kv_stable_turns = 0
        storm_est_tokens_after: list[int] = []

        for s in range(20):
            turn_id = 40 + s
            msgs.extend(_make_turn(turn_id, reasoning_chars=112_000, tool_chars=2_400))
            res = tracker.compact(msgs, cfg, cid="storm-conv-1")

            # Strict 1-to-1 structural & tool_call_id integrity on EVERY single turn
            self.assertEqual(CC.verify_tool_call_integrity(msgs, res.messages), [])
            storm_est_tokens_after.append(res.est_tokens_after)

            if res.epoch_advanced:
                epoch_turns.append(turn_id)
            elif prev_out is not None:
                # Between epochs, the entire prior prefix MUST remain 100% byte-identical!
                self.assertEqual(
                    json.dumps(res.messages[: len(prev_out)], sort_keys=True),
                    json.dumps(prev_out, sort_keys=True),
                    f"KV prefix drifted on non-epoch storm turn {turn_id}!",
                )
                kv_stable_turns += 1

            # Verify turns between keep_recent_reasoning_turns..keep_recent_turns keep tool outputs & answers intact!
            tool_cutoff = CC.compute_protected_cutoff(msgs, cfg.keep_recent_turns)
            for idx in range(tool_cutoff, len(msgs)):
                if msgs[idx]["role"] == "tool":
                    self.assertEqual(res.messages[idx]["content"], msgs[idx]["content"])
                elif msgs[idx]["role"] == "assistant":
                    self.assertEqual(res.messages[idx]["content"], msgs[idx]["content"])
                    self.assertEqual(res.messages[idx]["tool_calls"], msgs[idx]["tool_calls"])

            prev_out = res.messages

        # Core assertions: <= 2 epoch rollovers (NOT 15+!), high KV stability, bounded context!
        self.assertLessEqual(
            len(epoch_turns),
            2,
            f"Expected <= 2 watermark advances over 20-turn 32K storm, got {len(epoch_turns)} at turns {epoch_turns}",
        )
        self.assertEqual(tracker.stats["epochs_advanced"], len(epoch_turns))
        self.assertGreaterEqual(kv_stable_turns, 17, f"Expected >=17/19 KV-hot turns, got {kv_stable_turns}")
        # Raw 20 * 32K + 80K would be ~720K+ tokens; compacted context must stay strictly bounded!
        self.assertLess(max(storm_est_tokens_after), 460_000)
        self.assertLess(storm_est_tokens_after[-1], 380_000)

        # Confirm reasoning_content was stripped in the 4..25 window while tool outputs stayed verbatim!
        final_res = tracker.compact(msgs, cfg, cid="storm-conv-1")
        self.assertGreater(final_res.reasoning_watermark_idx, final_res.watermark_idx)
        stripped_in_mid = sum(
            1
            for idx in range(final_res.watermark_idx, final_res.reasoning_watermark_idx)
            if final_res.messages[idx]["role"] == "assistant" and "reasoning_content" not in final_res.messages[idx]
        )
        self.assertGreater(stripped_in_mid, 0)

    def test_20_turn_32k_thinking_storm_from_turn_zero_bounds_context_under_keep_recent_25(self):
        """Even when total turns < keep_recent_turns (25), reasoning watermark bounds 32K storm with <= 2 advances."""
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(
            trigger_tokens=180_000,
            keep_recent_turns=25,
            keep_recent_reasoning_turns=4,
            epoch_stride=12,
            max_emergency_tokens=450_000,
        )
        msgs: list[dict] = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Solve task."},
        ]
        prev_out: list[dict] | None = None
        advances = 0
        max_est = 0
        for i in range(20):
            msgs.extend(_make_turn(i, reasoning_chars=112_000, tool_chars=1_000))
            res = tracker.compact(msgs, cfg, cid="storm-zero")
            self.assertEqual(CC.verify_tool_call_integrity(msgs, res.messages), [])
            max_est = max(max_est, res.est_tokens_after)
            if res.epoch_advanced:
                advances += 1
            elif prev_out is not None:
                self.assertEqual(
                    json.dumps(res.messages[: len(prev_out)], sort_keys=True),
                    json.dumps(prev_out, sort_keys=True),
                )
            # Tool outputs stay 100% untouched since < 25 turns
            for idx, m in enumerate(msgs):
                if m["role"] == "tool":
                    self.assertEqual(res.messages[idx]["content"], m["content"])
            prev_out = res.messages

        self.assertGreaterEqual(advances, 1)
        self.assertLessEqual(advances, 2, f"Too many epoch rollovers: {advances}")
        self.assertLess(max_est, 460_000)

    def test_emergency_escape_hatch_never_thrashes_every_turn_under_extreme_150k_turns(self):
        tracker = CC.CompactionTracker()
        cfg = CC.CompactionConfig(
            trigger_tokens=180_000,
            keep_recent_turns=25,
            keep_recent_reasoning_turns=4,
            epoch_stride=12,
            max_emergency_tokens=450_000,
        )
        msgs: list[dict] = [
            {"role": "system", "content": "Sys."},
            {"role": "user", "content": "Task."},
        ]
        advances = 0
        for i in range(15):
            # Pathological 150K-token (~525K-char) turns: even 4 turns > 450K!
            msgs.extend(_make_turn(i, reasoning_chars=525_000, tool_chars=500))
            res = tracker.compact(msgs, cfg, cid="extreme-storm")
            if res.epoch_advanced:
                advances += 1
        # Must NOT fire on every turn (which would be 11+ advances); anti-thrash floor spaces rollovers >= 3 turns apart
        self.assertLessEqual(advances, 4, f"Emergency hatch thrashed with {advances} rollovers in 15 turns")
        self.assertGreaterEqual(tracker.stats["emergency_rollovers"], 1)


class TestReasoningLoopGuardAndProxyE2E(unittest.TestCase):
    def test_sanitize_looping_reasoning_elides_loops_and_preserves_normal_reasoning(self):
        # 1. Normal diverse 25K-char reasoning -> 100% untouched!
        normal_turn = _make_turn(1, reasoning_chars=25_000, repetitive_reasoning=False)[0]
        clean_n, did_n, info_n = CC.sanitize_looping_reasoning(normal_turn["reasoning_content"])
        self.assertFalse(did_n)
        self.assertEqual(clean_n, normal_turn["reasoning_content"])
        self.assertEqual(info_n["chars_saved"], 0)

        # 2. Repetitive 112K-char (32K-token) line-loop storm -> elided by >90%, deterministic!
        loop_turn = _make_turn(2, reasoning_chars=112_000, repetitive_reasoning=True)[0]
        clean_l1, did_l1, info_l1 = CC.sanitize_looping_reasoning(loop_turn["reasoning_content"])
        clean_l2, did_l2, _ = CC.sanitize_looping_reasoning(loop_turn["reasoning_content"])
        self.assertTrue(did_l1 and did_l2)
        self.assertEqual(clean_l1, clean_l2, "Sanitizer MUST be 100% deterministic for KV cache!")
        self.assertLess(len(clean_l1), 6_000)
        self.assertGreater(info_l1["chars_saved"], 100_000)
        self.assertIn("Initial analysis for turn 2", clean_l1)
        self.assertIn("Conclusion for turn 2", clean_l1)

        # 3. Single-line inline n-gram repetition storm (no newlines!)
        inline_loop = (
            "Start checking alpha beta gamma delta. "
            + ("wait maybe the register value needs another check right now here ") * 1_500
            + "Final action: patch line 42."
        )
        clean_i, did_i, info_i = CC.sanitize_looping_reasoning(inline_loop)
        self.assertTrue(did_i)
        self.assertEqual(info_i["reason"], "repeated_ngram")
        self.assertLess(len(clean_i), 6_000)
        self.assertIn("Final action: patch line 42.", clean_i)

    def test_vulcan_proxy_loop_guard_default_off_and_active_with_flag_or_anti_thrash(self):
        loop_rc = _make_turn(0, reasoning_chars=112_000, repetitive_reasoning=True)[0]["reasoning_content"]
        seen_upstream: list[dict] = []

        class _MockLoopingUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                seen_upstream.append(body)
                out = json.dumps({
                    "id": f"resp-{len(seen_upstream)}",
                    "object": "chat.completion",
                    "model": body.get("model", "qwen4-35b-a3b"),
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": loop_rc,
                            "tool_calls": [{
                                "id": f"call_up_{len(seen_upstream)}",
                                "type": "function",
                                "function": {"name": "run_command", "arguments": '{"cmd":"pytest"}'},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 32000, "total_tokens": 33000},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        up = _TestHTTPServer(("127.0.0.1", 0), _MockLoopingUpstream)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()

        def _post(port: int, payload: dict) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                return r.status, json.loads(r.read().decode("utf-8"))
            finally:
                conn.close()

        # Case A: Default OFF -> raw 112K reasoning is cached & re-injected verbatim
        cache_off = VP.ReasoningCache()
        psrv_off = _TestHTTPServer(("127.0.0.1", 0), VP.make_handler(f"http://127.0.0.1:{up_port}", cache_off))
        threading.Thread(target=psrv_off.serve_forever, daemon=True).start()

        # Case B: --anti-thrash active (automatically enables loop_guard!) -> sanitized BEFORE caching!
        cache_at = VP.ReasoningCache()
        tracker_at = CC.CompactionTracker()
        psrv_at = _TestHTTPServer(
            ("127.0.0.1", 0),
            VP.make_handler(
                f"http://127.0.0.1:{up_port}",
                cache_at,
                compactor=tracker_at,
                compact_default=True,
                anti_thrash_default=True,
            ),
        )
        threading.Thread(target=psrv_at.serve_forever, daemon=True).start()

        try:
            tools = [{"type": "function", "function": {"name": "run_command", "parameters": {"type": "object"}}}]
            base_msgs = [
                {"role": "system", "content": "Sys."},
                {"role": "user", "content": "Fix bug."},
            ]

            # Turn 1 + Turn 2 on default-OFF proxy
            seen_upstream.clear()
            st1, r1 = _post(psrv_off.server_address[1], {"model": "qwen4-35b-a3b", "messages": list(base_msgs), "tools": tools})
            self.assertEqual(st1, 200)
            tc1 = r1["choices"][0]["message"]["tool_calls"]
            turn2_msgs = list(base_msgs) + [
                {"role": "assistant", "content": "", "tool_calls": tc1},
                {"role": "tool", "tool_call_id": tc1[0]["id"], "name": "run_command", "content": "ok"},
            ]
            st2, _ = _post(psrv_off.server_address[1], {"model": "qwen4-35b-a3b", "messages": turn2_msgs, "tools": tools})
            self.assertEqual(st2, 200)
            self.assertEqual(len(seen_upstream[1]["messages"][2]["reasoning_content"]), len(loop_rc))
            self.assertEqual(cache_off.stats["loop_guard_sanitized"], 0)

            # Turn 1 + Turn 2 on --anti-thrash proxy (loop_guard automatically active!)
            seen_upstream.clear()
            st3, r3 = _post(psrv_at.server_address[1], {"model": "qwen4-35b-a3b", "messages": list(base_msgs), "tools": tools})
            self.assertEqual(st3, 200)
            tc3 = r3["choices"][0]["message"]["tool_calls"]
            turn2_at = list(base_msgs) + [
                {"role": "assistant", "content": "", "tool_calls": tc3},
                {"role": "tool", "tool_call_id": tc3[0]["id"], "name": "run_command", "content": "ok"},
            ]
            st4, _ = _post(psrv_at.server_address[1], {"model": "qwen4-35b-a3b", "messages": turn2_at, "tools": tools})
            self.assertEqual(st4, 200)
            injected_rc = seen_upstream[1]["messages"][2]["reasoning_content"]
            self.assertLess(len(injected_rc), 6_000, "Looping 32K reasoning must NOT be re-injected verbatim!")
            self.assertIn("repetitive reasoning loop elided", injected_rc)
            self.assertGreaterEqual(cache_at.stats["loop_guard_sanitized"], 1)
            self.assertGreater(cache_at.stats["loop_guard_chars_saved"], 100_000)

            # Verify /health exposes loop_guard_default=True
            conn = http.client.HTTPConnection("127.0.0.1", psrv_at.server_address[1], timeout=5)
            conn.request("GET", "/health")
            health = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertTrue(health["loop_guard_default"])
        finally:
            psrv_off.shutdown(); psrv_off.server_close()
            psrv_at.shutdown(); psrv_at.server_close()
            up.shutdown(); up.server_close()


if __name__ == "__main__":
    unittest.main()
