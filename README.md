# character-pipeline-tools

Offline Python utilities for 3D character animation retargeting, quaternion loop closure, binary morph/skin-wrap mesh processing, and fail-closed local MCP client orchestration.

This toolkit was extracted from a private working setup built for a Unity-based 3D character simulation application and Blender-interoperable Wavefront OBJ workflows; private data, scene assets, configuration, and domain-specific modules are not included.

Built with AI coding agents in the loop; design, review, and acceptance by the author.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Geometry & Motion Pipeline (stdlib only)"]
        PT["pose_transforms<br/>Unity ZXY Euler/Quat &amp; JSON/ZIP pose cleaner"]
        RL["rotation_loop<br/>SO(3) double-cover closed-loop baker"]
        MR["mocap_retarget<br/>Safe ZIP reader &amp; 9-track mocap retargeter"]
        MP["motion_playlist<br/>Cyclic [P1][T12]... assembler &amp; 2-bone knee IK"]
        MS["morph_split<br/>OBJ + binary morph delta bilateral splitter"]
        SW["skinwrap_mesh<br/>Binary DAZMesh/DAZSkinWrap projection normalizer"]
        PT --> RL --> MR --> MP
    end

    subgraph Bridge["Local Host Bridge Guard (requires live host online)"]
        MG["mcp_guard<br/>File lock, inflight crash latch, JSON-RPC/SSE client"]
        MC["mcp_call<br/>Serial single-call and batch CLI wrapper"]
        MC --> MG
    end
```

## Modules

| Module | What it does |
| --- | --- |
| `pose_transforms` | Converts Unity intrinsic ZXY Euler angles and unit quaternions, strips non-controller storables and physics overrides from JSON or ZIP pose inputs, and applies rigid world-Y yaw rotation and floor translation. |
| `rotation_loop` | Bakes closed-loop quaternion rotation tracks (`XYZW`), resolves `SO(3)` double-cover `-q0` lifts by choosing the minimum-detour long arc, subdivides segments to bound per-step angular change, and validates serialized timeline tracks. |
| `mocap_retarget` | Reads a single validated JSON entry from untrusted ZIP archives (rejecting path traversal, encryption, and oversized entries), retargets nine IK motion tracks onto a target root origin and foot orientation reference, and applies smoothstep pre-roll loop blending. |
| `motion_playlist` | Assembles multi-segment cyclic playlists (`[P1][T12][P2][T23]...[PN][TN1] -> 0`) with world-`+Y` swing-twist yaw alignment, hemisphere-continuous crossfading (`ContinuousBlender`), analytical two-bone knee IK projection (`project_knee`), optional forefoot ground lift, and structural seam validation. |
| `morph_split` | Parses Wavefront OBJ vertex coordinates and little-endian binary morph deltas (`int32 count` + `count * <i3f>`), partitions bilateral deltas strictly across `X = 0`, verifies disjointness and exact additive reconstruction, and writes sibling JSON metadata with SHA-256 digests. |
| `skinwrap_mesh` | Parses `.NET` 7-bit length-prefixed `DynamicStore / DAZMesh / DAZSkinWrap` binary meshes, validates base/UV polygon topology, and applies smoothstep upper-boundary normal-projection normalization while leaving base geometry, UVs, and topology untouched byte-for-byte. |
| `mcp_guard` & `mcp_call` | Fail-closed JSON-RPC 2.0 HTTP/SSE client for a local MCP bridge: cross-platform non-blocking file locking (`fcntl`/`msvcrt`), atomic JSON writes, in-flight crash latch (`MCP_RESULT_UNCERTAIN`), protocol negotiation, schema validation, PNG IHDR checks, camera turntable orchestration with camera restoration, and package dependency/quota gating. |

## Installation

Python 3.10 or newer is required. There are no third-party runtime dependencies (Python standard library only).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you prefer not to install editable mode, run with `PYTHONPATH=src`.

## Commands

| Command | Mode | Description |
| --- | --- | --- |
| `python -m unittest discover -s tests -v` | Offline | Run all unit tests using synthetic geometry, synthetic mocap, and an in-process mock HTTP MCP server. |
| `python -m character_pipeline_tools.mcp_guard --selftest` | Offline | Run the guard module's built-in offline checks (atomic JSON, OBJ vertex count, retry backoff, SSE parsing, file lock contention, audit/quota gating). |
| `python -m character_pipeline_tools.pose_transforms <src> <dst> --yaw 90 --center-xz` | Offline | Strip a pose JSON or ZIP entry to rig controller transforms and apply rigid yaw/offset. |
| `python -m character_pipeline_tools.morph_split --meta <meta.json> --deltas <morph.bin> --obj <mesh.obj> --output-dir <out>` | Offline | Split a bilateral binary morph delta file across `X = 0` and verify exact reconstruction. |
| `python -m character_pipeline_tools.skinwrap_mesh inspect --input <mesh.bin>` | Offline | Validate binary `DAZMesh/DAZSkinWrap` structure and print mesh bounds/counts. |
| `python -m character_pipeline_tools.skinwrap_mesh normalize-edge --input <in.bin> --output <out.bin> --target 0.0002 --fade-width 0.09 --side both` | Offline | Smoothly normalize upper-boundary per-UV normal projection without mutating geometry or UVs. |
| `python -m character_pipeline_tools.mcp_call --tool <name> --args '{}'` | **Requires live host online** | Call a single MCP tool serially through the file lock and in-flight latch. |
| `python -m character_pipeline_tools.mcp_guard capture-turntable --atom Person --out-dir renders/qa_turntable/run1` | **Requires live host online** | Capture multi-view perspective PNGs via MCP and restore the original camera in `finally`. |
| `python -m character_pipeline_tools.mcp_guard audit-packages --ids 1001,1002` | **Requires live host online** | Query package dependency metadata via MCP and write a fail-closed audit report. |

Environment variables for the MCP guard (optional):

- `PIPELINE_MCP_ENDPOINT`: Local HTTP MCP URL (default `http://127.0.0.1:8765/mcp`; restricted to loopback `127.0.0.1` / `localhost`).
- `PIPELINE_WORKSPACE_ROOT`: Workspace directory containing `config/workspace.json` and `state/` (default `.`).

## What Is Tested

The test suite under `tests/` runs completely offline without any external data files or live 3D host:

- `tests/test_pose_transforms.py`: ZXY Euler/quaternion round-trips (including gimbal-lock pitch), controller allowlist stripping, rigid 90-degree Y-axis rotation + XZ centering, and ZIP archive loading.
- `tests/test_rotation_loop.py`: `SO(3)` double-cover 360-degree closed-loop baking (long-arc detour selection + angular subdivision), hemisphere continuity checks, serialized controller validation, and smoothstep interpolation.
- `tests/test_mocap_retarget.py`: Safe ZIP entry loading + path-traversal rejection, 9-track root translation, foot orientation reference retargeting, quaternion hemisphere continuity, and pre-roll loop closure.
- `tests/test_motion_playlist.py`: Multi-segment cyclic playlist assembly, circular-mean yaw alignment, `ContinuousBlender` anti-flip blending past 180 degrees, analytical two-bone knee IK projection, and seam/step-bound validation.
- `tests/test_morph_split.py`: Synthetic OBJ + binary delta round-trip, bilateral X-axis split, exact additive reconstruction under arbitrary weight scaling, midline rejection, and same-directory overwrite refusal.
- `tests/test_skinwrap_mesh.py`: Synthetic `.NET` binary `DAZMesh/DAZSkinWrap` builder, byte-offset verification that only projection floats change, left/right side filtering, determinism, and trailing-byte rejection.
- `tests/test_mcp_guard.py`: Atomic JSON persistence, OBJ vertex counting, exponential connect backoff, JSON/SSE envelope parsing, cross-platform file lock contention, in-process loopback mock HTTP MCP server (handshake, schema validation, `isError` crash latch fail-closed), PNG IHDR validation + camera restoration during turntable capture, and fail-closed dependency/quota gating.

## Known Limitations and Omissions

- **Extracted tooling prototype**: This repository contains standalone offline geometry/motion libraries and the client-side MCP guard extracted from a larger private workflow. It does not bundle any 3D meshes, textures, animation clips, scenes, presets, or host-side runtime plugins.
- **No live host integration tests**: Commands marked **Requires live host online** are verified against an in-process loopback mock HTTP server in `tests/test_mcp_guard.py`, not against a live 3D application process.
- **Blender interoperability**: Mesh utilities read standard Wavefront OBJ vertex coordinates (`v x y z`) compatible with Blender exports; no `bpy` Blender add-on is included.
- **Loopback-only MCP client**: `mcp_guard` intentionally restricts connections to `http://127.0.0.1` / `http://localhost` and fails closed when an `.inflight.json` latch is present after an interrupted call.

## License

MIT — see [LICENSE](LICENSE).
