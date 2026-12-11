"""Fail-closed local MCP JSON-RPC guard. Python 3.10+, standard library only."""

from __future__ import annotations

import argparse
import base64
import contextlib
from decimal import Decimal, InvalidOperation
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from urllib.parse import urlparse

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ENDPOINT = os.environ.get("PIPELINE_MCP_ENDPOINT", "http://127.0.0.1:8765/mcp")
ENDPOINT_LOCK = Path(tempfile.gettempdir()) / "character-pipeline-mcp-127.0.0.1-8765.lock"
ROOT = Path(os.environ.get("PIPELINE_WORKSPACE_ROOT", "."))
PACKAGE = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[1-9][0-9]*")
VIEWS = ("front", "right", "left", "back", "face")
MAX_RESPONSE = 12_000_000


class Gate(Exception):
    def __init__(self, code, detail=None, exit_code=2):
        self.code, self.detail, self.exit_code = code, detail, exit_code
        super().__init__(code)


def read(path: Path):
    if not path.is_file():
        raise Gate("MISSING_FILE", str(path))
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def write(path: Path, value):
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextlib.contextmanager
def locked(path: Path):
    """Cross-platform non-blocking advisory file lock."""
    with path.open("a+b") as file:
        if os.name == "nt":
            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise Gate("MCP_LOCK_BUSY", str(path)) from exc
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise Gate("MCP_LOCK_BUSY", str(path)) from exc
            try:
                yield
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def connect(factory, sleep=time.sleep):
    for attempt in range(3):
        conn = factory()
        try:
            conn.connect()
            return conn
        except (TimeoutError, ConnectionRefusedError) as exc:
            conn.close()
            if attempt == 2:
                raise Gate("MCP_OFFLINE", str(exc)) from exc
            sleep(0.25 * 2**attempt)
        except BaseException:
            conn.close()
            raise


def _parse_local_endpoint(endpoint: str) -> tuple[str, int, str]:
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise Gate("ENDPOINT_NOT_ALLOWED", endpoint)
    port = parsed.port or 80
    path = parsed.path or "/mcp"
    return parsed.hostname, port, path


class Client:
    def __init__(self, config, *, endpoint: str | None = None, lock_path: Path | None = None):
        target_endpoint = endpoint or config.get("endpoint") or ENDPOINT
        self.host, self.port, self.path = _parse_local_endpoint(target_endpoint)
        base_lock = lock_path or ENDPOINT_LOCK
        self.latch = base_lock.with_suffix(".inflight.json")
        if self.latch.exists():
            raise Gate("MCP_RESULT_UNCERTAIN", str(self.latch))
        self.timeout = config["timeout_seconds"]
        self.cooldown = config["cooldown_seconds"]
        self.session = None
        self.version = "2025-03-26"
        self.seq = 0
        self.tools = {}
        result = self.rpc("initialize", {
            "protocolVersion": self.version,
            "capabilities": {},
            "clientInfo": {"name": "character-pipeline-guard", "version": "1.0"},
        })
        self.version = result.get("protocolVersion")
        if self.version not in {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}:
            raise Gate("MCP_PROTOCOL_UNSUPPORTED", self.version)
        self.rpc("notifications/initialized", {}, notification=True)
        cursor = None
        for _ in range(16):
            listed = self.rpc("tools/list", {"cursor": cursor} if cursor else {})
            for tool in listed["tools"]:
                if tool["name"] in self.tools:
                    raise Gate("MCP_DUPLICATE_TOOL", tool["name"])
                self.tools[tool["name"]] = tool["inputSchema"]
            cursor = listed.get("nextCursor")
            if not cursor:
                break
        else:
            raise Gate("MCP_TOOL_PAGINATION_LIMIT")

    def rpc(self, method, params, *, notification=False, heavy=False):
        self.seq += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            msg["id"] = self.seq
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.version,
            "Connection": "close",
        }
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        body = json.dumps(msg, allow_nan=False).encode()
        conn = connect(lambda: http.client.HTTPConnection(self.host, self.port, timeout=self.timeout))
        try:
            write(self.latch, {"method": method, "tool": params.get("name"), "pid": os.getpid()})
            conn.request("POST", self.path, body, headers)
            response = conn.getresponse()
            if response.status not in ({202, 204} if notification else {200}):
                raise Gate("MCP_HTTP_STATUS", response.status)
            if method == "initialize":
                self.session = response.getheader("Mcp-Session-Id")
            result = None
            if not notification:
                mime = response.getheader("Content-Type", "").split(";")[0].strip()
                envelope = rpc_envelope(response, mime, self.seq)
                if envelope.get("jsonrpc") != "2.0" or type(envelope.get("id")) is not int or envelope["id"] != self.seq:
                    raise Gate("MCP_INVALID_ENVELOPE")
                if "error" in envelope and "result" not in envelope:
                    self.latch.unlink()
                    raise Gate("MCP_RPC_ERROR", envelope["error"])
                result = envelope.get("result")
                if not isinstance(result, dict) or "error" in envelope:
                    raise Gate("MCP_INVALID_RESULT")
            if heavy:
                time.sleep(self.cooldown)
            self.latch.unlink()
            return result
        except (TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
            raise Gate("MCP_RESULT_UNCERTAIN", str(exc)) from exc
        finally:
            conn.close()

    def call(self, name, args, *, heavy=False):
        schema = self.tools.get(name)
        if name == "registry_download":
            raise Gate("UNBOUNDED_DOWNLOADER", name, 3)
        if not isinstance(schema, dict) or schema.get("type") != "object" or (
            set(args) - set(schema.get("properties", {})) or set(schema.get("required", [])) - set(args)
        ):
            raise Gate("MCP_TOOL_CONTRACT_MISMATCH", name)
        result = self.rpc("tools/call", {"name": name, "arguments": args}, heavy=heavy)
        if result.get("isError"):
            # A failed tool may have returned before its host coroutine stopped.
            write(self.latch, {"tool": name, "reason": "tool_error"})
            raise Gate("MCP_TOOL_ERROR", name)
        return result


def rpc_envelope(response, mime, seq):
    if mime == "application/json":
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) <= MAX_RESPONSE:
            return json.loads(raw)
        raise Gate("MCP_RESPONSE_LIMIT")
    if mime != "text/event-stream":
        raise Gate("MCP_CONTENT_TYPE", mime)
    data, remaining = [], MAX_RESPONSE
    deadline = time.monotonic() + 120
    while remaining > 0 and time.monotonic() < deadline:
        line = response.readline(remaining + 1)
        if not line:
            break
        remaining -= len(line)
        if remaining < 0:
            break
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
        elif not line and data:
            obj = json.loads(b"\n".join(data))
            data.clear()
            if isinstance(obj, dict) and obj.get("id") == seq:
                return obj
    raise Gate("MCP_SSE_RESPONSE_MISSING")


def payload(result):
    obj = result.get("structuredContent")
    if isinstance(obj, dict):
        return obj
    blocks = result.get("content", [])
    if len(blocks) == 1 and blocks[0].get("type") == "text":
        try:
            obj = json.loads(blocks[0]["text"])
        except (ValueError, KeyError) as exc:
            raise Gate("REGISTRY_RESPONSE_CONTRACT_UNVERIFIED") from exc
        if isinstance(obj, dict):
            return obj
    raise Gate("REGISTRY_RESPONSE_CONTRACT_UNVERIFIED")


def installed(config):
    root = Path(config["host_root"])
    package_dir = config.get("package_dir", "Packages")
    package_ext = config.get("package_extension", ".zip").casefold()
    directory = root / package_dir
    if not root.is_absolute() or not directory.is_dir():
        raise Gate("HOST_ROOT_INVALID", str(root))
    return {
        p.stem.casefold()
        for p in directory.rglob("*")
        if p.suffix.casefold() == package_ext and p.is_file()
    }


def audit(client, ids, local, *, package_extension: str = ".zip"):
    # Require explicit version, byte count, paid flag, and dependency array.
    # A display-size string or missing paid flag is not evidence of zero bytes or free status.
    items, blockers, reports = {}, [], []
    ext_lower = package_extension.casefold()

    def visit(row):
        if not isinstance(row, dict):
            blockers.append("UNRESOLVED_DEPENDENCY")
            return
        name = row.get("package")
        if name is None:
            filename = row.get("filename")
            if isinstance(filename, str) and filename.casefold().endswith(ext_lower):
                name = filename[: -len(ext_lower)]
        if not isinstance(name, str) or not PACKAGE.fullmatch(name):
            blockers.append("UNVERIFIED_PACKAGE_VERSION")
            return
        key = name.casefold()
        deps = row.get("dependencies")
        size, paid, license_name = row.get("size_bytes"), row.get("paid"), row.get("license")
        entry = {
            "package": name,
            "installed": key in local,
            "size_bytes": size if type(size) is int and size > 0 else None,
            "paid": paid if type(paid) is bool else None,
            "license": license_name if isinstance(license_name, str) and license_name.strip() else None,
        }
        if key in items and items[key] != entry:
            blockers.append("CONFLICTING_METADATA:" + name)
        items[key] = entry
        if not isinstance(deps, list):
            blockers.append("INCOMPLETE_DEPENDENCIES:" + name)
        else:
            for dep in deps:
                visit(dep)

    for resource_id in ids:
        detail = payload(client.call("registry_detail", {"resource_id": resource_id}))
        # Keep raw observations for offline adapter review; no inference from unknown shapes.
        reports.append({"resource_id": resource_id, "detail": detail})
        files = detail.get("releaseFiles")
        if not isinstance(files, list):
            files = detail.get("files")
        if isinstance(files, list) and len(files) == 1:
            visit(files[0])
        else:
            blockers.append(f"NO_UNAMBIGUOUS_RELEASE:{resource_id}")
    missing = [x for x in items.values() if not x["installed"]]
    if any(x["paid"] is None or x["license"] is None for x in items.values()):
        blockers.append("UNKNOWN_PAID_OR_LICENSE")
    if any(x["size_bytes"] is None for x in missing):
        blockers.append("UNKNOWN_DOWNLOAD_BYTES")
    total = sum(x["size_bytes"] or 0 for x in missing) if not blockers else None
    return {
        "schema_version": 1,
        "resources": reports,
        "packages": list(items.values()),
        "paid_or_external": True if any(x["paid"] is True for x in items.values()) else None if blockers else False,
        "missing_count": len(missing) if not blockers else None,
        "estimated_total_bytes": total,
        "estimated_total_mb": total / 1_000_000 if total is not None else None,
        "blockers": sorted(set(blockers)),
    }


def download_gate(path: Path, cli_limit: str, config: dict):
    try:
        report = read(path)
    except Gate as exc:
        raise Gate("DOWNLOAD_AUDIT_REQUIRED", exc.detail, 3) from exc
    try:
        limit = min(Decimal(cli_limit), Decimal(str(config["max_total_mb"])))
        if not limit.is_finite() or limit <= 0:
            raise InvalidOperation()
    except InvalidOperation as exc:
        raise Gate("INVALID_DOWNLOAD_LIMIT", cli_limit, 3) from exc
    packages = report.get("packages", [])
    over = [row for row in packages if not row.get("installed")]
    total = report.get("estimated_total_bytes")
    if (
        report.get("schema_version") != 1
        or report.get("blockers") != []
        or report.get("paid_or_external") is not False
        or type(total) is not int
        or total < 0
        or total >= limit * 1_000_000
    ):
        raise Gate(
            "DOWNLOAD_DENIED",
            {"max_total_mb": str(limit), "packages": over, "blockers": report.get("blockers")},
            3,
        )
    # Fail closed unless an explicit bounded downloader adapter is configured.
    raise Gate("UNBOUNDED_DOWNLOADER", {"packages": over, "estimated_bytes": total}, 3)


def png_info(blob: bytes) -> dict:
    if len(blob) < 33 or blob[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR":
        raise Gate("INVALID_SCREENSHOT_PNG")
    w, h = struct.unpack(">II", blob[16:24])
    return {"width": w, "height": h, "sha256": hashlib.sha256(blob).hexdigest()}


def validate_camera_poses(config: dict) -> dict:
    if config.get("capture_projection") != "perspective":
        raise Gate("ORTHOGRAPHIC_UNSUPPORTED", "set_camera only supports position, rotation and FOV")
    poses = config.get("capture_poses")
    if not isinstance(poses, dict) or set(poses) != set(VIEWS):
        raise Gate("CAMERA_CALIBRATION_REQUIRED", list(VIEWS))
    for pose in poses.values():
        if not isinstance(pose, dict) or set(pose) != {"position", "rotation", "fov"}:
            raise Gate("INVALID_CAMERA_POSE")
        for field in ("position", "rotation"):
            vec = pose[field]
            if (
                not isinstance(vec, dict)
                or set(vec) != {"x", "y", "z"}
                or not all(type(v) in (int, float) and math.isfinite(v) for v in vec.values())
            ):
                raise Gate("INVALID_CAMERA_POSE", field)
        if type(pose["fov"]) not in (int, float) or not 0 < pose["fov"] < 180:
            raise Gate("INVALID_CAMERA_POSE", "fov")
    return poses


def capture(args, config, *, client=None, workspace_root: Path | None = None):
    poses = validate_camera_poses(config)
    root = (workspace_root or ROOT).resolve()
    base = (root / "renders/qa_turntable").resolve()
    dest = (root / args.out_dir).resolve()
    if not dest.is_relative_to(base) or dest == base or dest.exists() or not dest.parent.is_dir():
        raise Gate("INVALID_CAPTURE_DESTINATION", str(dest))
    active_client = client if client is not None else Client(config)
    active_client.call("get_atom_transform", {"uid": args.atom})
    old = payload(active_client.call("get_camera", {}))
    if not {"position", "rotation", "fov"} <= old.keys():
        raise Gate("CAMERA_RESTORE_CONTRACT_UNVERIFIED")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp) / "capture"
        tmp.mkdir()
        images = []
        try:
            for view in VIEWS:
                active_client.call("set_camera", poses[view], heavy=True)
                shot = active_client.call("capture_view", {"width": 640, "height": 360, "return_image": True}, heavy=True)
                blocks = [
                    b
                    for b in shot.get("content", [])
                    if b.get("type") == "image" and b.get("mimeType") == "image/png"
                ]
                if len(blocks) != 1:
                    raise Gate("SCREENSHOT_INLINE_MISSING", view)
                blob = base64.b64decode(blocks[0]["data"], validate=True)
                info = png_info(blob)
                if (info["width"], info["height"]) != (640, 360):
                    raise Gate("SCREENSHOT_SIZE_MISMATCH", info)
                name = view + ".png"
                (tmp / name).write_bytes(blob)
                images.append({"file": name, **info})
        finally:
            if not active_client.latch.exists():
                active_client.call("set_camera", {key: old[key] for key in ("position", "rotation", "fov")}, heavy=True)
        write(tmp / "manifest.json", {"atom": args.atom, "projection": "perspective", "images": images})
        tmp.rename(dest)
    return dest / "manifest.json"


def obj_count(path: Path) -> int:
    with path.open(encoding="utf-8") as file:
        return sum(line.lstrip().split(maxsplit=1)[:1] == ["v"] for line in file)


def check(condition: bool) -> None:
    if not condition:
        raise Gate("SELFTEST_ASSERTION")


def selftest() -> None:
    import io
    from unittest.mock import Mock

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        path = directory / "test.json"
        write(path, {"data": "utf8-ok"})
        check(read(path) == {"data": "utf8-ok"})
        print("PASS JSON atomic round-trip")
        obj = directory / "test.obj"
        obj.write_text("v 0 0 0\n v 1 0 0\nv 0 1 0\nvt 0 0\nf 1 2 3\n", encoding="utf-8")
        check(obj_count(obj) == 3)
        print("PASS OBJ vertex count: 3")
        mock = Mock()
        mock.connect.side_effect = [TimeoutError("synthetic"), TimeoutError("synthetic"), None]
        delays = []
        check(connect(lambda: mock, delays.append) is mock and delays == [0.25, 0.5])
        print("PASS HTTP connect timeout backoff: 0.25s, 0.5s")
        envelope = b'data: {"jsonrpc":"2.0","id":1,"result":{}}\r\n\r\n'
        check(rpc_envelope(io.BytesIO(envelope), "text/event-stream", 1)["result"] == {})
        print("PASS MCP SSE response")
        with locked(directory / "lock"):
            try:
                with locked(directory / "lock"):
                    check(False)
            except Gate as exc:
                check(exc.code == "MCP_LOCK_BUSY")
        print("PASS file lock contention")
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
        report = audit(fixture, [1, 2], {"demo.shader.2"})
        check(report["estimated_total_bytes"] == 100 and report["missing_count"] == 1)
        write(path, report)
        for cap, code in [("0.0001", "DOWNLOAD_DENIED"), ("1500", "UNBOUNDED_DOWNLOADER")]:
            try:
                download_gate(path, cap, {"max_total_mb": 1500})
                check(False)
            except Gate as exc:
                check(exc.code == code and exc.exit_code == 3)
        print("PASS package deduplication and quota fail-closed")
        live_shape = Mock()
        live_shape.call.return_value = {
            "content": [
                {
                    "type": "text",
                    "text": (
                        '{"title":"Sample Rig Asset","files":[{"filename":"Demo.Rig.1.zip",'
                        '"version":"","size":"","download_url":""}]}'
                    ),
                }
            ]
        }
        report = audit(live_shape, [10001], set())
        check(
            report["packages"]
            == [
                {
                    "package": "Demo.Rig.1",
                    "installed": False,
                    "size_bytes": None,
                    "paid": None,
                    "license": None,
                }
            ]
        )
        check(report["resources"][0]["detail"]["title"] == "Sample Rig Asset")
        check(report["estimated_total_bytes"] is None and report["missing_count"] is None)
        check(
            {
                "INCOMPLETE_DEPENDENCIES:Demo.Rig.1",
                "UNKNOWN_PAID_OR_LICENSE",
                "UNKNOWN_DOWNLOAD_BYTES",
            }
            <= set(report["blockers"])
        )
        print("PASS registry filename adapter and incomplete-metadata fail-closed")


def update_gate(state: Path, name: str, status: str, code, evidence=None):
    path = state / "gate_status.json"
    doc = read(path)
    if doc.get("schema_version") != 1 or name not in doc["gates"]:
        raise Gate("GATE_STATE_INVALID", str(path))
    doc["gates"][name] = {"status": status, "code": code, "evidence": evidence}
    write(path, doc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("audit-packages").add_argument("--ids", required=True)
    sub.add_parser("download-approved").add_argument("--max-total-mb", required=True)
    cam = sub.add_parser("capture-turntable")
    cam.add_argument("--atom", required=True)
    cam.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.selftest:
        if args.command:
            parser.error("--selftest cannot be combined with a subcommand")
        selftest()
        return
    if not args.command:
        parser.error("a subcommand or --selftest is required")
    config = read(ROOT / "config/workspace.json")
    if config.get("endpoint") != ENDPOINT:
        raise Gate("ENDPOINT_NOT_ALLOWED")
    for key, low, high in (("timeout_seconds", 1, 300), ("cooldown_seconds", 1.5, 60), ("max_total_mb", 1, 1500)):
        value = config.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise Gate("INVALID_CONFIG_LIMIT", key)
    state = ROOT / "state"
    if not state.is_dir():
        raise Gate("MISSING_STATE_DIRECTORY", str(state))
    key = {"audit-packages": "package_audit", "download-approved": "package_download", "capture-turntable": "capture"}[
        args.command
    ]
    with locked(state / "gate_status.lock"):
        try:
            if args.command == "download-approved":
                download_gate(state / "package_audit_report.json", args.max_total_mb, config)
            elif args.command == "capture-turntable":
                with locked(ENDPOINT_LOCK):
                    path = capture(args, config)
            else:
                if not re.fullmatch(r"[1-9][0-9]{0,9}(?:,[1-9][0-9]{0,9}){0,49}", args.ids):
                    raise Gate("INVALID_RESOURCE_IDS")
                ids = list(dict.fromkeys(map(int, args.ids.split(","))))
                local = installed(config)
                with locked(ENDPOINT_LOCK):
                    report = audit(Client(config), ids, local, package_extension=config.get("package_extension", ".zip"))
                path = state / "package_audit_report.json"
                write(path, report)
                if report["blockers"]:
                    raise Gate("AUDIT_INCOMPLETE", {"report": str(path), "blockers": report["blockers"]})
        except Gate as exc:
            update_gate(
                state,
                key,
                "blocked",
                exc.code,
                exc.detail.get("report") if isinstance(exc.detail, dict) else None,
            )
            raise
        update_gate(state, key, "passed", None, str(path))
        print(json.dumps({"status": "passed", "path": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Gate as exc:
        print(json.dumps({"code": exc.code, "detail": exc.detail}, ensure_ascii=False))
        raise SystemExit(exc.exit_code)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print(json.dumps({"code": "IO_OR_CONTRACT_ERROR", "detail": str(exc)}, ensure_ascii=False))
        raise SystemExit(2)
