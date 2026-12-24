"""Offline verifier for ``yoao-format-adapter/stdio-v1`` packages (``yoao-plugin format check``)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

import yoao_plugin_sdk
from yoao_plugin_sdk.format_adapter.stdio import (
    ENV_INPUT_DIR,
    ENV_OUTPUT_DIR,
    FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
    MAX_EXPORT_FILES,
    MAX_EXPORT_MEDIA_LAYOUT,
    MAX_PARSED_ITEMS,
    MAX_STDIO_RECORD_BYTES,
    ExportMediaRef,
    ParsedItem,
    _ExportPathRegistry,
    _reject_json_constant,
    _validate_safe_relative_path,
)
from yoao_plugin_sdk.manifest import (
    FormatAdapterExtensionStdioV1,
    load_manifest_file,
    validate_entrypoint,
    validate_package_icon_file,
)

_PYTHON_HEAD_RE = re.compile(r"^python(?:3(?:\.\d+)?)?$")
_SYNTHETIC_TASK_ID = "11111111-1111-4111-8111-111111111111"


class FormatCheckStepV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: StrictStr
    status: Literal["passed", "failed", "skipped"]
    detail: StrictStr = ""
    evidence: dict[str, Any] = Field(default_factory=dict)


class FormatCheckReportV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/stdio-v1"] = FORMAT_ADAPTER_PROTOCOL_STDIO_V1
    package_dir: StrictStr
    format_id: StrictStr | None = None
    passed: StrictBool
    checks: dict[str, FormatCheckStepV1]


def _resolve_entrypoint_command(entrypoint: list[str]) -> list[str]:
    validate_entrypoint(entrypoint)
    head = entrypoint[0]
    if _PYTHON_HEAD_RE.fullmatch(head.lower()):
        return [sys.executable, *entrypoint[1:]]
    resolved = shutil.which(head)
    if resolved is None:
        raise FileNotFoundError(f"entrypoint executable not found on PATH: {head!r}")
    return [resolved, *entrypoint[1:]]


def _build_subprocess_env(
    package_dir: Path,
    *,
    input_dir: Path,
    output_dir: Path,
) -> dict[str, str]:
    env = dict(os.environ)
    env[ENV_INPUT_DIR] = str(input_dir)
    env[ENV_OUTPUT_DIR] = str(output_dir)
    env["PYTHONUNBUFFERED"] = "1"

    python_paths: list[str] = []
    src_dir = package_dir / "src"
    if src_dir.is_dir():
        python_paths.append(str(src_dir))
    python_paths.append(str(package_dir))
    sdk_root = str(Path(yoao_plugin_sdk.__file__).resolve().parent.parent)
    if sdk_root not in python_paths:
        python_paths.append(sdk_root)
    existing = env.get("PYTHONPATH", "")
    if existing:
        python_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    return env


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if proc.poll() is None:
                proc.kill()
        if proc.poll() is None:
            proc.kill()
        return
    if proc.poll() is None:
        proc.kill()


def _run_stdio_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_records: list[dict[str, Any]],
    timeout_seconds: float,
) -> tuple[int, str, str]:
    stdin_payload = "".join(
        json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        for rec in stdin_records
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
        start_new_session=(os.name != "nt"),
    )
    try:
        stdout_text, stderr_text = proc.communicate(stdin_payload, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            proc.wait(timeout=5)
        raise TimeoutError(
            f"format adapter process timed out after {timeout_seconds:.1f}s"
        ) from exc
    return int(proc.returncode), stdout_text, stderr_text


def _parse_ndjson_stdout(stdout_text: str) -> list[dict[str, Any]]:
    if not stdout_text:
        raise ValueError("stdout produced no NDJSON records")
    parts = stdout_text.split("\n")
    if parts[-1] != "":
        raise ValueError(f"stdout line {len(parts)} is missing trailing newline")
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(parts[:-1], start=1):
        line_bytes = len(raw_line.encode("utf-8")) + 1
        if line_bytes > MAX_STDIO_RECORD_BYTES:
            raise ValueError(
                f"stdout line {line_no} exceeds {MAX_STDIO_RECORD_BYTES} bytes"
            )
        content = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not content:
            raise ValueError(f"stdout line {line_no} is blank (protocol corruption)")
        try:
            parsed = json.loads(content, parse_constant=_reject_json_constant)
        except ValueError as exc:
            raise ValueError(
                f"stdout protocol corruption on line {line_no}: {exc}"
            ) from exc
        if not isinstance(parsed, dict) or not isinstance(parsed.get("type"), str):
            raise ValueError(
                f"stdout line {line_no} must be a JSON object with string 'type'"
            )
        records.append(parsed)
    return records


def _verify_render_export(
    cmd: list[str],
    *,
    package_dir: Path,
    ext: FormatAdapterExtensionStdioV1,
    timeout_seconds: float,
) -> tuple[FormatCheckStepV1, dict[str, bytes]]:
    exported_files: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="yoao-format-export-") as tmp:
        tmp_root = Path(tmp)
        input_dir = tmp_root / "input"
        output_dir = tmp_root / "output"
        input_dir.mkdir()
        output_dir.mkdir()

        env = _build_subprocess_env(package_dir, input_dir=input_dir, output_dir=output_dir)
        stdin_records = [
            {
                "type": "meta",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                "operation": "render_export",
                "format_id": ext.format_id,
                "media_type": ext.media_types[0],
                "options": {},
                "classes": ["object"],
            },
            {
                "type": "task",
                "task": {
                    "task_id": _SYNTHETIC_TASK_ID,
                    "display_id": "T-1",
                    "file_path": "images/sample.jpg",
                    "width": 640,
                    "height": 480,
                    "media_handle": None,
                    "annotations": [
                        {
                            "class_name": "object",
                            "tool_unit_id": "bbox",
                            "geometry": {
                                "type": "bbox",
                                "x": 0.1,
                                "y": 0.2,
                                "w": 0.3,
                                "h": 0.4,
                            },
                            "attributes": {},
                        }
                    ],
                    "mask_objects": {},
                },
            },
            {"type": "end"},
        ]

        try:
            rc, stdout_text, stderr_text = _run_stdio_subprocess(
                cmd,
                cwd=package_dir,
                env=env,
                stdin_records=stdin_records,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            return (
                FormatCheckStepV1(
                    name="render_export",
                    status="failed",
                    detail=str(exc),
                ),
                {},
            )

        if rc != 0:
            return (
                FormatCheckStepV1(
                    name="render_export",
                    status="failed",
                    detail=f"render_export exited with code {rc}",
                    evidence={"exit_code": rc, "stderr": stderr_text.strip()[:500]},
                ),
                {},
            )

        try:
            records = _parse_ndjson_stdout(stdout_text)
            paths = _ExportPathRegistry()
            seen_media_task_ids: set[str] = set()
            open_chunk_path: str | None = None
            open_chunk_seq = 0
            open_chunk_buf = bytearray()
            file_count = 0
            media_ref_count = 0
            saw_end = False

            for idx, rec in enumerate(records):
                if saw_end:
                    raise ValueError("unexpected stdout record after 'end'")
                rec_type = rec["type"]
                if rec_type == "error":
                    raise ValueError(
                        f"adapter returned error ({rec.get('code')}): {rec.get('message')}"
                    )
                if rec_type == "file":
                    if open_chunk_path is not None:
                        raise ValueError(
                            f"unterminated file_chunk stream for {open_chunk_path!r}"
                        )
                    path = _validate_safe_relative_path(rec.get("path", ""))
                    encoding = rec.get("encoding")
                    content = rec.get("content")
                    if encoding not in {"utf-8", "base64"} or type(content) is not str:
                        raise ValueError(f"invalid file record for {path!r}")
                    raw_bytes = (
                        content.encode("utf-8")
                        if encoding == "utf-8"
                        else base64.b64decode(content.encode("ascii"), validate=True)
                    )
                    paths.register(path)
                    exported_files[path] = raw_bytes
                    file_count += 1
                    if file_count + media_ref_count > MAX_EXPORT_FILES:
                        raise ValueError(f"exported entries exceed {MAX_EXPORT_FILES}")
                elif rec_type == "file_chunk":
                    path = _validate_safe_relative_path(rec.get("path", ""))
                    seq = rec.get("seq")
                    encoding = rec.get("encoding")
                    data = rec.get("data")
                    eof = rec.get("eof")
                    if (
                        type(seq) is not int
                        or encoding != "base64"
                        or type(data) is not str
                        or type(eof) is not bool
                    ):
                        raise ValueError(f"invalid file_chunk record for {path!r}")
                    if open_chunk_path is None:
                        if seq != 0:
                            raise ValueError(
                                f"file_chunk for {path!r} must start at seq=0, got {seq}"
                            )
                        open_chunk_path = path
                        open_chunk_seq = 0
                        open_chunk_buf = bytearray()
                    elif open_chunk_path != path:
                        raise ValueError(
                            f"interleaved file_chunk {path!r} while {open_chunk_path!r} is open"
                        )
                    elif seq != open_chunk_seq:
                        raise ValueError(
                            f"non-contiguous file_chunk seq for {path!r}: expected {open_chunk_seq}, got {seq}"
                        )
                    open_chunk_buf.extend(
                        base64.b64decode(data.encode("ascii"), validate=True)
                    )
                    open_chunk_seq += 1
                    if eof:
                        paths.register(path)
                        exported_files[path] = bytes(open_chunk_buf)
                        file_count += 1
                        open_chunk_path = None
                        open_chunk_seq = 0
                        open_chunk_buf = bytearray()
                        if file_count + media_ref_count > MAX_EXPORT_FILES:
                            raise ValueError(f"exported entries exceed {MAX_EXPORT_FILES}")
                elif rec_type == "media_ref":
                    if open_chunk_path is not None:
                        raise ValueError(
                            f"unterminated file_chunk stream for {open_chunk_path!r}"
                        )
                    ref = ExportMediaRef.model_validate(
                        {
                            "task_id": rec.get("task_id"),
                            "export_path": rec.get("export_path"),
                        }
                    )
                    if ref.task_id in seen_media_task_ids:
                        raise ValueError(f"duplicate media_ref task_id: {ref.task_id}")
                    seen_media_task_ids.add(ref.task_id)
                    paths.register(ref.export_path)
                    media_ref_count += 1
                    if (
                        media_ref_count > MAX_EXPORT_MEDIA_LAYOUT
                        or file_count + media_ref_count > MAX_EXPORT_FILES
                    ):
                        raise ValueError(f"exported entries exceed {MAX_EXPORT_FILES}")
                elif rec_type == "end":
                    if open_chunk_path is not None:
                        raise ValueError(
                            f"unterminated file_chunk stream for {open_chunk_path!r} before end"
                        )
                    summary = rec.get("summary")
                    if not isinstance(summary, dict):
                        raise ValueError("end record must include object 'summary'")
                    if summary.get("file_count") != file_count:
                        raise ValueError(
                            f"end summary file_count={summary.get('file_count')!r} != {file_count}"
                        )
                    if summary.get("media_ref_count") != media_ref_count:
                        raise ValueError(
                            f"end summary media_ref_count={summary.get('media_ref_count')!r} != {media_ref_count}"
                        )
                    saw_end = True
                    if idx != len(records) - 1:
                        raise ValueError("unexpected stdout records after 'end'")
                else:
                    raise ValueError(f"unexpected stdout record type: {rec_type!r}")

            if not saw_end:
                raise ValueError("stdout missing terminal 'end' record")
        except Exception as exc:
            return (
                FormatCheckStepV1(
                    name="render_export",
                    status="failed",
                    detail=str(exc),
                    evidence={"stderr": stderr_text.strip()[:500]},
                ),
                {},
            )

        return (
            FormatCheckStepV1(
                name="render_export",
                status="passed",
                detail=f"rendered {file_count} file(s) and {media_ref_count} media_ref(s)",
                evidence={
                    "file_count": file_count,
                    "media_ref_count": media_ref_count,
                    "files": sorted(exported_files),
                },
            ),
            exported_files,
        )


def _select_import_payload(
    ext: FormatAdapterExtensionStdioV1,
    exported_files: dict[str, bytes],
) -> tuple[str, bytes]:
    accepted_exts = [
        entry.lower()
        for entry in (ext.import_spec.accept if ext.import_spec is not None else [])
        if entry.startswith(".")
    ]
    if exported_files:
        if accepted_exts:
            for path, data in exported_files.items():
                if any(path.lower().endswith(suffix) for suffix in accepted_exts):
                    return path, data
        first_path = next(iter(exported_files))
        return first_path, exported_files[first_path]

    suffix = accepted_exts[0] if accepted_exts else ".json"
    if suffix == ".json":
        return "sample.json", b'{"items": []}\n'
    return f"sample{suffix}", b""


def _verify_parse_import(
    cmd: list[str],
    *,
    package_dir: Path,
    ext: FormatAdapterExtensionStdioV1,
    exported_files: dict[str, bytes],
    timeout_seconds: float,
) -> FormatCheckStepV1:
    handle, payload_bytes = _select_import_payload(ext, exported_files)
    with tempfile.TemporaryDirectory(prefix="yoao-format-import-") as tmp:
        tmp_root = Path(tmp)
        input_dir = tmp_root / "input"
        output_dir = tmp_root / "output"
        input_dir.mkdir()
        output_dir.mkdir()

        staged_path = input_dir.joinpath(*handle.split("/"))
        staged_path.parent.mkdir(parents=True, exist_ok=True)
        staged_path.write_bytes(payload_bytes)
        staged_sha256 = hashlib.sha256(payload_bytes).hexdigest()

        env = _build_subprocess_env(package_dir, input_dir=input_dir, output_dir=output_dir)
        stdin_records = [
            {
                "type": "meta",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                "operation": "parse_import",
                "format_id": ext.format_id,
                "media_type": ext.media_types[0],
                "staged_sha256": staged_sha256,
                "input_handle": handle,
                "input_size_bytes": len(payload_bytes),
                "mapping": {},
                "options": {},
            },
            {"type": "end"},
        ]

        try:
            rc, stdout_text, stderr_text = _run_stdio_subprocess(
                cmd,
                cwd=package_dir,
                env=env,
                stdin_records=stdin_records,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            return FormatCheckStepV1(
                name="parse_import",
                status="failed",
                detail=str(exc),
            )

        if rc != 0:
            return FormatCheckStepV1(
                name="parse_import",
                status="failed",
                detail=f"parse_import exited with code {rc}",
                evidence={"exit_code": rc, "stderr": stderr_text.strip()[:500]},
            )

        try:
            records = _parse_ndjson_stdout(stdout_text)
            item_count = 0
            saw_end = False
            for idx, rec in enumerate(records):
                if saw_end:
                    raise ValueError("unexpected stdout record after 'end'")
                rec_type = rec["type"]
                if rec_type == "error":
                    raise ValueError(
                        f"adapter returned error ({rec.get('code')}): {rec.get('message')}"
                    )
                if rec_type == "item":
                    ParsedItem.model_validate(rec.get("item"))
                    item_count += 1
                    if item_count > MAX_PARSED_ITEMS:
                        raise ValueError(f"parsed items exceed {MAX_PARSED_ITEMS}")
                elif rec_type == "end":
                    summary = rec.get("summary")
                    if not isinstance(summary, dict):
                        raise ValueError("end record must include object 'summary'")
                    if summary.get("item_count") != item_count:
                        raise ValueError(
                            f"end summary item_count={summary.get('item_count')!r} != {item_count}"
                        )
                    saw_end = True
                    if idx != len(records) - 1:
                        raise ValueError("unexpected stdout records after 'end'")
                else:
                    raise ValueError(f"unexpected stdout record type: {rec_type!r}")
            if not saw_end:
                raise ValueError("stdout missing terminal 'end' record")
        except Exception as exc:
            return FormatCheckStepV1(
                name="parse_import",
                status="failed",
                detail=str(exc),
                evidence={"stderr": stderr_text.strip()[:500]},
            )

        return FormatCheckStepV1(
            name="parse_import",
            status="passed",
            detail=f"parsed {item_count} item(s) from {handle}",
            evidence={
                "input_handle": handle,
                "item_count": item_count,
                "round_trip": bool(exported_files),
            },
        )


def check_format_adapter_package(
    package_dir: Path,
    *,
    timeout_seconds: float = 15.0,
) -> FormatCheckReportV1:
    """Validate a ``yoao-format-adapter/stdio-v1`` plugin package via real stdio probes."""
    resolved_dir = Path(package_dir).resolve()
    checks: dict[str, FormatCheckStepV1] = {}
    manifest_path = resolved_dir / "manifest.json"

    try:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in {resolved_dir}")
        manifest = load_manifest_file(manifest_path)
        if manifest.extension_point != "format_adapter":
            raise ValueError(
                f"expected extension_point='format_adapter', got {manifest.extension_point!r}"
            )
        if manifest.protocol_version != FORMAT_ADAPTER_PROTOCOL_STDIO_V1:
            raise ValueError(
                f"unsupported protocol_version {manifest.protocol_version!r}; "
                f"expected {FORMAT_ADAPTER_PROTOCOL_STDIO_V1!r}"
            )
        ext = FormatAdapterExtensionStdioV1.model_validate(manifest.extension)
        if manifest.icon is not None:
            validate_package_icon_file(resolved_dir, manifest.icon)
    except Exception as exc:
        checks["manifest"] = FormatCheckStepV1(
            name="manifest",
            status="failed",
            detail=str(exc),
        )
        return FormatCheckReportV1(
            package_dir=str(resolved_dir),
            format_id=None,
            passed=False,
            checks=checks,
        )

    checks["manifest"] = FormatCheckStepV1(
        name="manifest",
        status="passed",
        detail=f"validated {manifest.plugin_id} ({manifest.protocol_version})",
        evidence={
            "plugin_id": manifest.plugin_id,
            "format_id": ext.format_id,
            "capabilities": list(manifest.capabilities),
        },
    )

    try:
        assert manifest.entrypoint is not None
        cmd = _resolve_entrypoint_command(list(manifest.entrypoint))
    except Exception as exc:
        checks["entrypoint"] = FormatCheckStepV1(
            name="entrypoint",
            status="failed",
            detail=str(exc),
        )
        return FormatCheckReportV1(
            package_dir=str(resolved_dir),
            format_id=ext.format_id,
            passed=False,
            checks=checks,
        )

    checks["entrypoint"] = FormatCheckStepV1(
        name="entrypoint",
        status="passed",
        detail=f"resolved entrypoint {manifest.entrypoint!r}",
        evidence={"entrypoint": list(manifest.entrypoint)},
    )

    exported_files: dict[str, bytes] = {}
    if "export" in manifest.capabilities:
        export_step, exported_files = _verify_render_export(
            cmd,
            package_dir=resolved_dir,
            ext=ext,
            timeout_seconds=timeout_seconds,
        )
        checks["render_export"] = export_step
    else:
        checks["render_export"] = FormatCheckStepV1(
            name="render_export",
            status="skipped",
            detail="capability 'export' not declared",
        )

    if "import" in manifest.capabilities:
        checks["parse_import"] = _verify_parse_import(
            cmd,
            package_dir=resolved_dir,
            ext=ext,
            exported_files=exported_files,
            timeout_seconds=timeout_seconds,
        )
    else:
        checks["parse_import"] = FormatCheckStepV1(
            name="parse_import",
            status="skipped",
            detail="capability 'import' not declared",
        )

    passed = all(step.status in {"passed", "skipped"} for step in checks.values())
    return FormatCheckReportV1(
        package_dir=str(resolved_dir),
        format_id=ext.format_id,
        passed=passed,
        checks=checks,
    )


__all__ = [
    "FormatCheckReportV1",
    "FormatCheckStepV1",
    "check_format_adapter_package",
]
