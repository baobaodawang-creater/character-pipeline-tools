"""Offline and mock-HTTP unit tests for character_pipeline_tools.mcp_guard."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import Mock

from character_pipeline_tools import mcp_guard as mg


def _synthetic_png(width: int, height: int) -> bytes:
    """Build a minimal header-valid PNG byte sequence for png_info checks."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"


def _valid_camera_config() -> dict:
    pose = {
        "position": {"x": 0.0, "y": 1.0, "z": 2.5},
        "rotation": {"x": 0.0, "y": 180.0, "z": 0.0},
        "fov": 45.0,
    }
    return {
        "timeout_seconds": 10,
        "cooldown_seconds": 1.5,
        "capture_projection": "perspective",
        "capture_poses": {view: dict(pose) for view in mg.VIEWS},
    }


class MockMcpServer:
    """In-process loopback HTTP server emulating an MCP JSON-RPC endpoint."""

    def __init__(self, *, fail_tool: bool = False):
        self.fail_tool = fail_tool
        self.calls: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.calls.append(body)
                method = body.get("method")
                req_id = body.get("id")

                if method == "notifications/initialized":
                    self.send_response(202)
                    self.end_headers()
                    return

                if method == "initialize":
                    result = {"protocolVersion": "2025-03-26", "capabilities": {}}
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-test-1")
                    self.end_headers()
                    self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode())
                    return

                if method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "ping_host",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"tag": {"type": "string"}},
                                    "required": ["tag"],
                                },
                            }
                        ]
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode())
                    return

                if method == "tools/call":
                    tool_args = body["params"]["arguments"]
                    result = (
                        {"isError": True, "content": [{"type": "text", "text": "boom"}]}
                        if parent.fail_tool
                        else {"structuredContent": {"echo": tool_args["tag"]}}
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode())
                    return

                self.send_response(404)
                self.end_headers()

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}/mcp"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()


class McpGuardTests(unittest.TestCase):
    def test_atomic_json_and_obj_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "state.json"
            mg.write(p, {"ok": True, "count": 2})
            self.assertEqual(mg.read(p), {"ok": True, "count": 2})
            obj = root / "cube.obj"
            obj.write_text("v 0 0 0\n v 1 0 0\nv 0 1 0\nvt 0 0\nf 1 2 3\n", encoding="utf-8")
            self.assertEqual(mg.obj_count(obj), 3)

    def test_connect_retry_backoff_and_offline_gate(self) -> None:
        mock = Mock()
        mock.connect.side_effect = [TimeoutError("t1"), ConnectionRefusedError("t2"), None]
        delays: list[float] = []
        self.assertIs(mg.connect(lambda: mock, delays.append), mock)
        self.assertEqual(delays, [0.25, 0.5])

        offline = Mock()
        offline.connect.side_effect = ConnectionRefusedError("down")
        with self.assertRaises(mg.Gate) as ctx:
            mg.connect(lambda: offline, lambda _: None)
        self.assertEqual(ctx.exception.code, "MCP_OFFLINE")

    def test_rpc_envelope_json_sse_and_limit(self) -> None:
        sse = b'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\r\n\r\n'
        parsed = mg.rpc_envelope(io.BytesIO(sse), "text/event-stream", 1)
        self.assertEqual(parsed["result"], {"ok": True})

        json_body = b'{"jsonrpc":"2.0","id":2,"result":{"v":1}}'
        self.assertEqual(mg.rpc_envelope(io.BytesIO(json_body), "application/json", 2)["id"], 2)

        with self.assertRaises(mg.Gate) as ctx:
            mg.rpc_envelope(io.BytesIO(b"{}"), "text/plain", 1)
        self.assertEqual(ctx.exception.code, "MCP_CONTENT_TYPE")

    def test_cross_platform_file_lock_contention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_file = Path(td) / "endpoint.lock"
            with mg.locked(lock_file):
                with self.assertRaises(mg.Gate) as ctx:
                    with mg.locked(lock_file):
                        pass
                self.assertEqual(ctx.exception.code, "MCP_LOCK_BUSY")

    def test_mock_http_client_handshake_schema_check_and_error_latch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "test.lock"
            with MockMcpServer() as srv:
                client = mg.Client(
                    {"timeout_seconds": 5, "cooldown_seconds": 0.0},
                    endpoint=srv.endpoint,
                    lock_path=lock_path,
                )
                self.assertEqual(client.session, "sess-test-1")
                res = client.call("ping_host", {"tag": "alpha"})
                self.assertEqual(mg.payload(res), {"echo": "alpha"})
                self.assertFalse(client.latch.exists())

                with self.assertRaises(mg.Gate) as mismatch:
                    client.call("ping_host", {"unexpected": 1})
                self.assertEqual(mismatch.exception.code, "MCP_TOOL_CONTRACT_MISMATCH")

                with self.assertRaises(mg.Gate) as dl:
                    client.call("registry_download", {})
                self.assertEqual(dl.exception.code, "UNBOUNDED_DOWNLOADER")

            with MockMcpServer(fail_tool=True) as failing_srv:
                client2 = mg.Client(
                    {"timeout_seconds": 5, "cooldown_seconds": 0.0},
                    endpoint=failing_srv.endpoint,
                    lock_path=lock_path,
                )
                with self.assertRaises(mg.Gate) as err:
                    client2.call("ping_host", {"tag": "beta"})
                self.assertEqual(err.exception.code, "MCP_TOOL_ERROR")
                self.assertTrue(client2.latch.exists())

                # Subsequent client startup fails closed while latch exists.
                with self.assertRaises(mg.Gate) as uncertain:
                    mg.Client(
                        {"timeout_seconds": 5, "cooldown_seconds": 0.0},
                        endpoint=failing_srv.endpoint,
                        lock_path=lock_path,
                    )
                self.assertEqual(uncertain.exception.code, "MCP_RESULT_UNCERTAIN")

    def test_turntable_capture_validates_png_and_restores_camera(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "renders/qa_turntable").mkdir(parents=True)
            cfg = _valid_camera_config()
            png_b64 = base64.b64encode(_synthetic_png(640, 360)).decode("ascii")
            old_camera = {
                "position": {"x": 1.0, "y": 1.5, "z": 3.0},
                "rotation": {"x": 5.0, "y": 175.0, "z": 0.0},
                "fov": 40.0,
            }
            calls: list[tuple[str, dict]] = []

            class FakeClient:
                def __init__(self, latch_path: Path):
                    self.latch = latch_path

                def call(self, name: str, args: dict, *, heavy: bool = False):
                    calls.append((name, args))
                    if name == "get_camera":
                        return {"structuredContent": old_camera}
                    if name == "capture_view":
                        return {"content": [{"type": "image", "mimeType": "image/png", "data": png_b64}]}
                    return {"structuredContent": {"ok": True}}

            fake = FakeClient(root / "fake.inflight.json")
            manifest_path = mg.capture(
                argparse.Namespace(atom="Person", out_dir="renders/qa_turntable/run1"),
                cfg,
                client=fake,
                workspace_root=root,
            )
            self.assertTrue(manifest_path.is_file())
            manifest = mg.read(manifest_path)
            self.assertEqual(len(manifest["images"]), len(mg.VIEWS))
            self.assertEqual(calls[-1], ("set_camera", old_camera))

    def test_audit_and_download_gate_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "audit.json"
            fixture = Mock()
            fixture.call.return_value = {
                "structuredContent": {
                    "releaseFiles": [
                        {
                            "package": "Demo.Rig.1",
                            "size_bytes": 100,
                            "paid": False,
                            "license": "CC BY",
                            "dependencies": [
                                {
                                    "package": "Demo.Shader.2",
                                    "size_bytes": 200,
                                    "paid": False,
                                    "license": "CC0",
                                    "dependencies": [],
                                }
                            ],
                        }
                    ]
                }
            }
            report = mg.audit(fixture, [1, 2], {"demo.shader.2"})
            self.assertEqual(report["estimated_total_bytes"], 100)
            self.assertEqual(report["missing_count"], 1)
            mg.write(report_path, report)

            for cap, expected_code in [("0.0001", "DOWNLOAD_DENIED"), ("1500", "UNBOUNDED_DOWNLOADER")]:
                with self.assertRaises(mg.Gate) as ctx:
                    mg.download_gate(report_path, cap, {"max_total_mb": 1500})
                self.assertEqual(ctx.exception.code, expected_code)
                self.assertEqual(ctx.exception.exit_code, 3)

    def test_selftest_entrypoint_passes(self) -> None:
        mg.selftest()


if __name__ == "__main__":
    unittest.main()
