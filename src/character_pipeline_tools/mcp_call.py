"""Call a local MCP endpoint serially through the guarded client."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .mcp_guard import Client, ENDPOINT_LOCK, Gate, locked, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool")
    parser.add_argument("--args", default="{}")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--heavy", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--cooldown", type=float, default=1.5)
    args = parser.parse_args()
    if bool(args.tool) == bool(args.batch):
        parser.error("specify exactly one of --tool or --batch")
    if args.batch:
        calls = json.loads(args.batch.read_text(encoding="utf-8"))
    else:
        calls = [{"name": args.tool, "arguments": json.loads(args.args), "heavy": args.heavy}]
    with locked(ENDPOINT_LOCK):
        client = Client({"timeout_seconds": args.timeout, "cooldown_seconds": args.cooldown})
        results = []
        for call in calls:
            result = client.call(call["name"], call.get("arguments", {}), heavy=call.get("heavy", False))
            try:
                results.append(payload(result))
            except Gate:
                results.append(result)
    print(json.dumps(results[0] if args.tool else results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
