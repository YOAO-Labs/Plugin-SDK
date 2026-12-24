from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from yoao_plugin_sdk import EXTENSION_MANIFEST_SCHEMA
from yoao_plugin_sdk.cli import main as cli_main
from yoao_plugin_sdk.format_adapter import (
    DEFAULT_FILE_CHUNK_BYTES,
    ENV_INPUT_DIR,
    ENV_OUTPUT_DIR,
    FORMAT_ADAPTER_PROTOCOL,
    FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
    MAX_STDIO_RECORD_BYTES,
    SUPPORTED_FORMAT_ADAPTER_PROTOCOLS,
    ExportContext,
    ExportFile,
    ExportMediaRef,
    ImportContext,
    ParsedAnnotation,
    ParsedItem,
    StdioAdapterError,
    run_stdio_adapter,
)
from yoao_plugin_sdk.format_adapter.check import check_format_adapter_package


def _ndjson(*records: dict) -> str:
    return "".join(json.dumps(rec, separators=(",", ":")) + "\n" for rec in records)


def test_stdio_constants_and_no_legacy_http_exports() -> None:
    import yoao_plugin_sdk.format_adapter as pkg

    assert FORMAT_ADAPTER_PROTOCOL == FORMAT_ADAPTER_PROTOCOL_STDIO_V1 == "yoao-format-adapter/stdio-v1"
    assert SUPPORTED_FORMAT_ADAPTER_PROTOCOLS == frozenset({"yoao-format-adapter/stdio-v1"})
    assert MAX_STDIO_RECORD_BYTES == 4 * 1024 * 1024
    assert DEFAULT_FILE_CHUNK_BYTES == 256 * 1024

    for removed in (
        "FormatAdapterServer",
        "run_format_adapter",
        "create_format_adapter_server",
        "SetupResponseV1",
        "SetupResponseV2",
        "FORMAT_ADAPTER_PROTOCOL_V1",
        "FORMAT_ADAPTER_PROTOCOL_V2",
        "ImportParseResponse",
        "ExportRenderRequest",
        "ExportRenderResponse",
    ):
        assert not hasattr(pkg, removed)


def test_run_stdio_adapter_parse_import_and_path_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    outside_dir = tmp_path / "outside"
    input_dir.mkdir()
    output_dir.mkdir()
    outside_dir.mkdir()

    nested = input_dir / "sub" / "labels.json"
    nested.parent.mkdir()
    payload = b'{"media":"a.jpg"}\n'
    nested.write_bytes(payload)
    secret = outside_dir / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    escaped_link = input_dir / "escape.json"
    escaped_link.symlink_to(secret)

    monkeypatch.setenv(ENV_INPUT_DIR, str(input_dir))
    monkeypatch.setenv(ENV_OUTPUT_DIR, str(output_dir))

    seen_ctx: list[ImportContext] = []

    def parse_import(ctx: ImportContext):
        seen_ctx.append(ctx)
        # Stray stdout print must be routed to stderr, never corrupting NDJSON stdout.
        print("diagnostic line from adapter")
        doc = json.loads(ctx.input_path.read_text(encoding="utf-8"))
        yield ParsedItem(
            media_path=doc["media"],
            width=640,
            height=480,
            annotations=[
                ParsedAnnotation(
                    class_name="car",
                    tool_unit_id="bbox",
                    geometry={"type": "bbox", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
                )
            ],
        )

    meta = {
        "type": "meta",
        "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
        "operation": "parse_import",
        "format_id": "demo-fmt",
        "media_type": "image",
        "staged_sha256": hashlib.sha256(payload).hexdigest(),
        "input_handle": "sub/labels.json",
        "input_size_bytes": len(payload),
        "mapping": {"car": "vehicle"},
        "options": {"strict": True},
    }
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = run_stdio_adapter(
        parse_import=parse_import,
        stdin=io.StringIO(_ndjson(meta, {"type": "end"})),
        stdout=stdout,
        stderr=stderr,
    )
    assert rc == 0
    assert "diagnostic line from adapter" in stderr.getvalue()
    records = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(records) == 2
    assert records[0]["type"] == "item"
    assert records[0]["item"]["media_path"] == "a.jpg"
    assert records[1] == {"type": "end", "summary": {"item_count": 1}}
    assert len(seen_ctx) == 1
    assert seen_ctx[0].input_path == nested.resolve()
    assert seen_ctx[0].mapping == {"car": "vehicle"}
    assert seen_ctx[0].options == {"strict": True}
    assert seen_ctx[0].input_dir == input_dir.resolve()
    assert seen_ctx[0].output_dir == output_dir.resolve()

    # Path traversal, absolute path, symlink escape, and missing file must all fail.
    for bad_handle in (
        "../outside/secret.json",
        str(secret),
        "escape.json",
        "missing.json",
    ):
        err_out = io.StringIO()
        err_log = io.StringIO()
        bad_rc = run_stdio_adapter(
            parse_import=parse_import,
            stdin=io.StringIO(_ndjson({**meta, "input_handle": bad_handle}, {"type": "end"})),
            stdout=err_out,
            stderr=err_log,
        )
        assert bad_rc != 0
        err_rec = json.loads(err_out.getvalue().strip())
        assert err_rec["type"] == "error"
        assert err_rec["code"] == "invalid_input"
        assert err_log.getvalue().strip()

    # Missing stdin end marker must fail cleanly.
    no_end_out = io.StringIO()
    assert (
        run_stdio_adapter(
            parse_import=parse_import,
            stdin=io.StringIO(_ndjson(meta)),
            stdout=no_end_out,
            stderr=io.StringIO(),
        )
        != 0
    )
    assert json.loads(no_end_out.getvalue().strip())["code"] == "invalid_protocol"

    # Missing YOAO_FORMAT_INPUT_DIR must fail cleanly.
    monkeypatch.delenv(ENV_INPUT_DIR, raising=False)
    no_env_out = io.StringIO()
    assert (
        run_stdio_adapter(
            parse_import=parse_import,
            stdin=io.StringIO(_ndjson(meta, {"type": "end"})),
            stdout=no_env_out,
            stderr=io.StringIO(),
        )
        != 0
    )
    assert json.loads(no_env_out.getvalue().strip())["code"] == "invalid_environment"


def test_run_stdio_adapter_render_export_streaming_chunking_and_media_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_INPUT_DIR, str(tmp_path))
    monkeypatch.setenv(ENV_OUTPUT_DIR, str(tmp_path))

    big_binary = bytes(range(256)) * 2200  # 563,200 bytes (> 2 * 256 KiB)
    big_utf8 = ("标注数据-" * 40_000)  # > 256 KiB with multi-byte UTF-8 characters

    def render_export(ctx: ExportContext):
        tasks = list(ctx.tasks)
        assert len(tasks) == 2
        yield ExportFile(path="summary.json", content='{"count":2}', encoding="utf-8")
        yield ExportFile(path="small.bin", content=b"\x00\x01\x02", encoding="base64")
        yield ExportFile(path="large.bin", content=big_binary)
        yield ExportFile(path="large_utf8.txt", content=big_utf8, encoding="utf-8")
        yield ExportMediaRef(task_id=tasks[0].task_id, export_path="images/001.jpg")

    stdin_text = _ndjson(
        {
            "type": "meta",
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
            "operation": "render_export",
            "format_id": "demo-fmt",
            "media_type": "image",
            "options": {},
        },
        {
            "type": "task",
            "task": {
                "task_id": "11111111-1111-4111-8111-111111111111",
                "display_id": "T-1",
                "file_path": "images/001.jpg",
                "width": 640,
                "height": 480,
                "annotations": [],
            },
        },
        {
            "type": "task",
            "task": {
                "task_id": "22222222-2222-4222-8222-222222222222",
                "display_id": "T-2",
                "file_path": "images/002.jpg",
                "width": 320,
                "height": 240,
                "annotations": [],
            },
        },
        {"type": "end"},
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = run_stdio_adapter(
        render_export=render_export,
        stdin=io.StringIO(stdin_text),
        stdout=stdout,
        stderr=stderr,
    )
    assert rc == 0
    records = [json.loads(line) for line in stdout.getvalue().splitlines()]

    # Verify small UTF-8 and binary records.
    assert records[0] == {
        "type": "file",
        "path": "summary.json",
        "encoding": "utf-8",
        "content": '{"count":2}',
    }
    assert records[1] == {
        "type": "file",
        "path": "small.bin",
        "encoding": "base64",
        "content": base64.b64encode(b"\x00\x01\x02").decode("ascii"),
    }

    # Reassemble chunked files and verify byte-exact equality.
    bin_chunks = [r for r in records if r["type"] == "file_chunk" and r["path"] == "large.bin"]
    assert len(bin_chunks) == 3
    assert [c["seq"] for c in bin_chunks] == [0, 1, 2]
    assert [c["eof"] for c in bin_chunks] == [False, False, True]
    assert all(c["encoding"] == "base64" for c in bin_chunks)
    reassembled_bin = b"".join(base64.b64decode(c["data"]) for c in bin_chunks)
    assert reassembled_bin == big_binary

    txt_chunks = [
        r for r in records if r["type"] == "file_chunk" and r["path"] == "large_utf8.txt"
    ]
    assert len(txt_chunks) >= 2
    assert txt_chunks[-1]["eof"] is True
    reassembled_txt = b"".join(base64.b64decode(c["data"]) for c in txt_chunks).decode("utf-8")
    assert reassembled_txt == big_utf8

    # Verify media_ref and end summary.
    assert records[-2] == {
        "type": "media_ref",
        "task_id": "11111111-1111-4111-8111-111111111111",
        "export_path": "images/001.jpg",
    }
    assert records[-1] == {
        "type": "end",
        "summary": {"file_count": 4, "media_ref_count": 1},
    }


def test_run_stdio_adapter_protocol_and_collision_errors() -> None:
    # Legacy protocol_version rejected.
    out = io.StringIO()
    rc = run_stdio_adapter(
        render_export=lambda ctx: [],
        stdin=io.StringIO(
            _ndjson(
                {
                    "type": "meta",
                    "protocol_version": "yoao-format-adapter/v2",
                    "operation": "render_export",
                    "format_id": "demo",
                    "media_type": "image",
                },
                {"type": "end"},
            )
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc != 0
    assert json.loads(out.getvalue().strip())["code"] == "invalid_protocol"

    # Unsupported operation when callback omitted.
    out = io.StringIO()
    rc = run_stdio_adapter(
        parse_import=None,
        render_export=lambda ctx: [],
        stdin=io.StringIO(
            _ndjson(
                {
                    "type": "meta",
                    "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                    "operation": "parse_import",
                    "format_id": "demo",
                    "media_type": "image",
                    "input_handle": "a.json",
                },
                {"type": "end"},
            )
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc != 0
    assert json.loads(out.getvalue().strip())["code"] == "unsupported_operation"

    # Duplicate export path collision (case-insensitive).
    def colliding_export(ctx: ExportContext):
        for _ in ctx.tasks:
            pass
        yield ExportFile(path="Images/A.json", content="{}")
        yield ExportFile(path="images/a.json", content="{}")

    out = io.StringIO()
    rc = run_stdio_adapter(
        render_export=colliding_export,
        stdin=io.StringIO(
            _ndjson(
                {
                    "type": "meta",
                    "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                    "operation": "render_export",
                    "format_id": "demo",
                    "media_type": "image",
                },
                {"type": "end"},
            )
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc != 0
    recs = [json.loads(line) for line in out.getvalue().splitlines()]
    assert recs[-1]["type"] == "error"
    assert recs[-1]["code"] == "invalid_output"

    # Truncated task stream (missing end) caught even if adapter returns early.
    out = io.StringIO()
    rc = run_stdio_adapter(
        render_export=lambda ctx: [ExportFile(path="a.json", content="{}")],
        stdin=io.StringIO(
            _ndjson(
                {
                    "type": "meta",
                    "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                    "operation": "render_export",
                    "format_id": "demo",
                    "media_type": "image",
                }
            )
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc != 0
    recs = [json.loads(line) for line in out.getvalue().splitlines()]
    assert recs[-1]["code"] == "invalid_protocol"

    # Custom StdioAdapterError preserves code.
    def raising_export(ctx: ExportContext):
        raise StdioAdapterError("custom_code", "bad options")

    out = io.StringIO()
    rc = run_stdio_adapter(
        render_export=raising_export,
        stdin=io.StringIO(
            _ndjson(
                {
                    "type": "meta",
                    "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                    "operation": "render_export",
                    "format_id": "demo",
                    "media_type": "image",
                },
                {"type": "end"},
            )
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc != 0
    assert json.loads(out.getvalue().strip()) == {
        "type": "error",
        "code": "custom_code",
        "message": "bad options",
    }


def test_cli_init_format_adapter_and_format_check_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "my-yolo-notes"
    assert cli_main(["init", "--type", "format_adapter", str(target)]) == 0
    assert (target / "manifest.json").is_file()
    assert (target / "pyproject.toml").is_file()
    assert (target / "src" / "my_yolo_notes" / "adapter.py").is_file()
    assert (target / "tests" / "test_adapter.py").is_file()
    assert not (target / "Dockerfile").exists()

    # Refuses to overwrite existing directory.
    assert cli_main(["init", "--type", "format_adapter", str(target)]) == 1

    # Also works with --example.
    example_target = tmp_path / "my-example-fmt"
    assert cli_main(["init", "--type", "format_adapter", "--example", str(example_target)]) == 0
    assert (example_target / "src" / "my_example_fmt" / "adapter.py").is_file()

    # Check manifest has no resource, no artifact, no allowed_egress_hosts.
    manifest_doc = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_doc["protocol_version"] == FORMAT_ADAPTER_PROTOCOL_STDIO_V1
    assert "resource" not in manifest_doc
    assert "artifact" not in manifest_doc
    assert "allowed_egress_hosts" not in manifest_doc["extension"]
    adapter_source = (target / "src" / "my_yolo_notes" / "adapter.py").read_text(encoding="utf-8")
    assert "run_stdio_adapter" in adapter_source
    assert "YOAO_FORMAT_ADAPTER_TOKEN" not in adapter_source
    assert "HTTPServer" not in adapter_source

    # Real subprocess round-trip via `yoao-plugin format check`.
    capsys.readouterr()
    report_path = tmp_path / "format-check-report.json"
    rc = cli_main(
        ["format", "check", str(target), "--timeout", "15.0", "--report", str(report_path)]
    )
    assert rc == 0
    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report == file_report
    assert stdout_report["passed"] is True
    assert stdout_report["checks"]["manifest"]["status"] == "passed"
    assert stdout_report["checks"]["entrypoint"]["status"] == "passed"
    assert stdout_report["checks"]["render_export"]["status"] == "passed"
    assert stdout_report["checks"]["parse_import"]["status"] == "passed"
    assert stdout_report["checks"]["parse_import"]["evidence"]["round_trip"] is True
    assert stdout_report["checks"]["parse_import"]["evidence"]["item_count"] == 1

    # Run the scaffolded package's own pytest test file.
    sdk_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(target / "src"), sdk_src, env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(target / "tests" / "test_adapter.py"), "-q"],
        cwd=str(target),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Invalid timeout values return exit code 2.
    for bad_timeout in ("nan", "inf", "0", "-1"):
        capsys.readouterr()
        assert cli_main(["format", "check", str(target), f"--timeout={bad_timeout}"]) == 2
        assert "Invalid --timeout" in capsys.readouterr().err


def test_format_check_rejects_legacy_manifests_and_protocol_violations(tmp_path: Path) -> None:
    # 1. Legacy v1/v2 manifests are rejected.
    for legacy_proto in ("yoao-format-adapter/v1", "yoao-format-adapter/v2"):
        legacy_dir = tmp_path / f"legacy-{legacy_proto.split('/')[-1]}"
        legacy_dir.mkdir()
        (legacy_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                    "extension_point": "format_adapter",
                    "plugin_id": "custom.format.legacy",
                    "version": "0.1.0",
                    "publisher": "Test",
                    "license": "MIT",
                    "protocol_version": legacy_proto,
                    "entrypoint": ["python", "-m", "legacy.adapter"],
                    "capabilities": ["import"],
                    "extension": {
                        "format_id": "legacy-fmt",
                        "adapter_version": "0.1.0",
                        "media_types": ["image"],
                    },
                }
            ),
            encoding="utf-8",
        )
        report = check_format_adapter_package(legacy_dir)
        assert report.passed is False
        assert report.checks["manifest"].status == "failed"

    # 2. Stdout protocol corruption is caught.
    corrupt_dir = tmp_path / "corrupt-fmt"
    (corrupt_dir / "src" / "corrupt_fmt").mkdir(parents=True)
    (corrupt_dir / "src" / "corrupt_fmt" / "__init__.py").write_text("", encoding="utf-8")
    (corrupt_dir / "src" / "corrupt_fmt" / "adapter.py").write_text(
        "import sys\nsys.stdout.write('not-json\\n')\n",
        encoding="utf-8",
    )
    (corrupt_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                "extension_point": "format_adapter",
                "plugin_id": "custom.format.corrupt",
                "version": "0.1.0",
                "publisher": "Test",
                "license": "MIT",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                "entrypoint": ["python", "-m", "corrupt_fmt.adapter"],
                "capabilities": ["export"],
                "extension": {
                    "format_id": "corrupt-fmt",
                    "adapter_version": "0.1.0",
                    "media_types": ["image"],
                },
            }
        ),
        encoding="utf-8",
    )
    corrupt_report = check_format_adapter_package(corrupt_dir)
    assert corrupt_report.passed is False
    assert corrupt_report.checks["render_export"].status == "failed"
    assert "corruption" in corrupt_report.checks["render_export"].detail
    assert corrupt_report.checks["parse_import"].status == "skipped"

    # 3. Missing terminal end record is caught.
    no_end_dir = tmp_path / "no-end-fmt"
    (no_end_dir / "src" / "no_end_fmt").mkdir(parents=True)
    (no_end_dir / "src" / "no_end_fmt" / "__init__.py").write_text("", encoding="utf-8")
    (no_end_dir / "src" / "no_end_fmt" / "adapter.py").write_text(
        'import json, sys\nsys.stdout.write(json.dumps({"type":"file","path":"a.txt","encoding":"utf-8","content":"hi"}) + "\\n")\n',
        encoding="utf-8",
    )
    (no_end_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                "extension_point": "format_adapter",
                "plugin_id": "custom.format.no-end",
                "version": "0.1.0",
                "publisher": "Test",
                "license": "MIT",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                "entrypoint": ["python", "-m", "no_end_fmt.adapter"],
                "capabilities": ["export"],
                "extension": {
                    "format_id": "no-end-fmt",
                    "adapter_version": "0.1.0",
                    "media_types": ["image"],
                },
            }
        ),
        encoding="utf-8",
    )
    no_end_report = check_format_adapter_package(no_end_dir)
    assert no_end_report.passed is False
    assert "missing terminal 'end'" in no_end_report.checks["render_export"].detail

    # 4. Timeout terminates cleanly and reports failure.
    slow_dir = tmp_path / "slow-fmt"
    (slow_dir / "src" / "slow_fmt").mkdir(parents=True)
    (slow_dir / "src" / "slow_fmt" / "__init__.py").write_text("", encoding="utf-8")
    (slow_dir / "src" / "slow_fmt" / "adapter.py").write_text(
        "import time\ntime.sleep(10)\n",
        encoding="utf-8",
    )
    (slow_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                "extension_point": "format_adapter",
                "plugin_id": "custom.format.slow",
                "version": "0.1.0",
                "publisher": "Test",
                "license": "MIT",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                "entrypoint": ["python", "-m", "slow_fmt.adapter"],
                "capabilities": ["export"],
                "extension": {
                    "format_id": "slow-fmt",
                    "adapter_version": "0.1.0",
                    "media_types": ["image"],
                },
            }
        ),
        encoding="utf-8",
    )
    slow_report = check_format_adapter_package(slow_dir, timeout_seconds=0.25)
    assert slow_report.passed is False
    assert "timed out" in slow_report.checks["render_export"].detail


def test_format_adapter_manifest_js_python_parity(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    js_cli = Path(__file__).resolve().parents[2] / "js" / "src" / "cli.mjs"
    if node_bin is None or not js_cli.is_file():
        pytest.skip("node or JS CLI not available")

    valid_doc = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "format_adapter",
        "plugin_id": "yoao.format.parity-demo",
        "version": "1.0.0",
        "display_name": "Parity Demo",
        "publisher": "YOAO Official",
        "license": "MIT",
        "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
        "entrypoint": ["python", "-m", "parity_demo.adapter"],
        "capabilities": ["import", "export"],
        "extension": {
            "format_id": "parity-demo",
            "adapter_version": "1.0.0",
            "manifest_version": "1",
            "group": "parity",
            "group_label": "Parity",
            "media_types": ["image"],
            "import": {"accept": [".json"], "options": {}},
            "export": {"options": {}, "includes_media": False},
        },
    }
    cases = [
        ("valid", valid_doc, True),
        ("legacy_v1", {**valid_doc, "protocol_version": "yoao-format-adapter/v1"}, False),
        ("legacy_v2", {**valid_doc, "protocol_version": "yoao-format-adapter/v2"}, False),
        (
            "with_artifact",
            {**valid_doc, "artifact": f"ghcr.io/yoao/p@sha256:{'a' * 64}"},
            False,
        ),
        (
            "with_egress",
            {**valid_doc, "extension": {**valid_doc["extension"], "allowed_egress_hosts": []}},
            False,
        ),
        (
            "with_option_schema",
            {**valid_doc, "extension": {**valid_doc["extension"], "option_schema": {}}},
            False,
        ),
        ("icon_valid_png", {**valid_doc, "icon": "assets/icon.png"}, True),
        ("icon_valid_webp", {**valid_doc, "icon": "assets/logo.webp"}, True),
        ("icon_valid_svg", {**valid_doc, "icon": "icon.svg"}, True),
        ("icon_https_rejected", {**valid_doc, "icon": "https://example.com/icon.png"}, False),
        ("icon_jpg_rejected", {**valid_doc, "icon": "icon.jpg"}, False),
        ("icon_bare_ext_rejected", {**valid_doc, "icon": "dir/.png"}, False),
        ("icon_query_rejected", {**valid_doc, "icon": "icon.png?v=1"}, False),
    ]
    for name, doc, expected_valid in cases:
        manifest_file = tmp_path / f"{name}.json"
        manifest_file.write_text(json.dumps(doc), encoding="utf-8")
        py_rc = cli_main(["validate", str(manifest_file)])
        js_proc = subprocess.run(
            [node_bin, str(js_cli), "validate", str(manifest_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert (py_rc == 0) is expected_valid, f"Python mismatch on {name}"
        assert (js_proc.returncode == 0) is expected_valid, (
            f"JS mismatch on {name}: {js_proc.stderr}"
        )


def test_parse_ndjson_stdout_preserves_unicode_line_separators() -> None:
    from yoao_plugin_sdk.format_adapter.check import _parse_ndjson_stdout

    payload = json.dumps(
        {"type": "file", "path": "a.txt", "encoding": "utf-8", "content": "a\u2028b\u2029c"},
        ensure_ascii=False,
    ) + "\n"
    records = _parse_ndjson_stdout(payload)
    assert records == [
        {"type": "file", "path": "a.txt", "encoding": "utf-8", "content": "a\u2028b\u2029c"}
    ]


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group cleanup")
def test_check_timeout_kills_surviving_grandchild_holding_pipes(tmp_path: Path) -> None:
    import time

    from yoao_plugin_sdk.format_adapter.check import _run_stdio_subprocess

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        _run_stdio_subprocess(
            [
                sys.executable,
                "-c",
                "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])",
            ],
            cwd=tmp_path,
            env=dict(os.environ),
            stdin_records=[{"type": "end"}],
            timeout_seconds=0.15,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 1.5, f"timed out subprocess hung on grandchild pipe ({elapsed:.2f}s)"


def test_format_check_validates_package_icon_file_and_rejects_symlinks_and_oversized(
    tmp_path: Path,
) -> None:
    target = tmp_path / "icon-fmt"
    assert cli_main(["init", "--type", "format_adapter", str(target)]) == 0
    manifest_path = target / "manifest.json"
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Valid icon file under package_dir passes check.
    (target / "assets").mkdir()
    (target / "assets" / "icon.svg").write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'/>")
    manifest_path.write_text(
        json.dumps({**base_manifest, "icon": "assets/icon.svg"}), encoding="utf-8"
    )
    ok_report = check_format_adapter_package(target)
    assert ok_report.passed is True
    assert ok_report.checks["manifest"].status == "passed"

    # Missing icon file fails manifest step.
    manifest_path.write_text(
        json.dumps({**base_manifest, "icon": "assets/missing.png"}), encoding="utf-8"
    )
    missing_report = check_format_adapter_package(target)
    assert missing_report.passed is False
    assert missing_report.checks["manifest"].status == "failed"
    assert "not found" in missing_report.checks["manifest"].detail

    # Empty icon file (0 bytes) fails.
    (target / "empty.png").write_bytes(b"")
    manifest_path.write_text(json.dumps({**base_manifest, "icon": "empty.png"}), encoding="utf-8")
    empty_report = check_format_adapter_package(target)
    assert empty_report.passed is False
    assert "size must be" in empty_report.checks["manifest"].detail

    # Oversized icon file (> 65536 bytes) fails.
    (target / "big.png").write_bytes(b"x" * 65537)
    manifest_path.write_text(json.dumps({**base_manifest, "icon": "big.png"}), encoding="utf-8")
    big_report = check_format_adapter_package(target)
    assert big_report.passed is False
    assert "size must be" in big_report.checks["manifest"].detail

    # Symlink file escape fails.
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_icon = outside / "secret.png"
    outside_icon.write_bytes(b"\x89PNG\r\n\x1a\n")
    (target / "escape.png").symlink_to(outside_icon)
    manifest_path.write_text(json.dumps({**base_manifest, "icon": "escape.png"}), encoding="utf-8")
    escape_report = check_format_adapter_package(target)
    assert escape_report.passed is False
    assert "symlink" in escape_report.checks["manifest"].detail

    # Symlink intermediate directory escape fails.
    (target / "linked").symlink_to(outside)
    manifest_path.write_text(
        json.dumps({**base_manifest, "icon": "linked/secret.png"}), encoding="utf-8"
    )
    dir_escape_report = check_format_adapter_package(target)
    assert dir_escape_report.passed is False
    assert "symlink" in dir_escape_report.checks["manifest"].detail
