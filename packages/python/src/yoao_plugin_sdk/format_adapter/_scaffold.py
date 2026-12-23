"""Pure-stdlib scaffolding for ``yoao-format-adapter/stdio-v1`` plugins."""

from __future__ import annotations

import json
import keyword
from pathlib import Path
import re

from yoao_plugin_sdk.format_adapter.stdio import (
    BUILTIN_FORMAT_IDS,
    FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
)
from yoao_plugin_sdk.manifest import EXTENSION_MANIFEST_SCHEMA


def _slugify_format_id(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower().replace("_", "-")).strip("-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"fmt-{cleaned}" if cleaned else "custom-format"
    if len(cleaned) < 2:
        cleaned = f"{cleaned}-fmt"
    if cleaned in BUILTIN_FORMAT_IDS:
        cleaned = f"{cleaned}-custom"
    return cleaned[:64]


def _package_name(slug: str) -> str:
    pkg = slug.replace("-", "_")
    if not pkg.isidentifier() or keyword.iskeyword(pkg):
        pkg = f"{pkg}_adapter"
    return pkg


def init_format_adapter_project(directory: Path) -> None:
    """Scaffold a runnable ``yoao-format-adapter/stdio-v1`` plugin package."""
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory {directory}")

    slug = _slugify_format_id(directory.name)
    pkg_name = _package_name(slug)

    directory.mkdir(parents=True, exist_ok=True)
    src_pkg_dir = directory / "src" / pkg_name
    tests_dir = directory / "tests"
    src_pkg_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "format_adapter",
        "plugin_id": f"custom.format.{slug}",
        "version": "0.1.0",
        "display_name": directory.name,
        "description": f"Custom YOAO stdio format adapter plugin ({directory.name}).",
        "publisher": "Custom Publisher",
        "license": "MIT",
        "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
        "entrypoint": ["python", "-m", f"{pkg_name}.adapter"],
        "capabilities": ["import", "export"],
        "extension": {
            "format_id": slug,
            "adapter_version": "0.1.0",
            "manifest_version": "1",
            "media_types": ["image"],
            "import": {"accept": [".json"], "options": {}},
            "export": {"options": {}, "includes_media": False},
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    (directory / "pyproject.toml").write_text(
        f"""[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "{slug}"
version = "0.1.0"
description = "YOAO stdio format adapter plugin ({directory.name})."
requires-python = ">=3.10"
dependencies = [
    "yoao-plugin-sdk[format]>=0.1.0",
]

[project.scripts]
{slug} = "{pkg_name}.adapter:main"

[tool.setuptools.packages.find]
where = ["src"]
""",
        encoding="utf-8",
    )

    (src_pkg_dir / "__init__.py").write_text(
        f'"""YOAO format adapter package for {slug}."""\n',
        encoding="utf-8",
    )

    (src_pkg_dir / "adapter.py").write_text(
        f'''"""Stdio format adapter implementing ``yoao-format-adapter/stdio-v1``."""

from __future__ import annotations

from collections.abc import Iterator
import json
from typing import Any

from yoao_plugin_sdk.format_adapter import (
    ExportContext,
    ExportFile,
    ExportMediaRef,
    ImportContext,
    ParsedAnnotation,
    ParsedItem,
    run_stdio_adapter,
)

FORMAT_ID = {slug!r}


def parse_import(ctx: ImportContext) -> Iterator[ParsedItem]:
    """Read staged input under ``ctx.input_path`` and yield ``ParsedItem`` rows."""
    payload = json.loads(ctx.input_path.read_text(encoding="utf-8"))
    raw_items = payload.get("items", []) if isinstance(payload, dict) else []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        media_path = entry.get("media_path")
        if not isinstance(media_path, str) or not media_path:
            continue
        annotations: list[ParsedAnnotation] = []
        for ann in entry.get("annotations", []):
            if not isinstance(ann, dict):
                continue
            class_name = ann.get("class_name")
            tool_unit_id = ann.get("tool_unit_id")
            geometry = ann.get("geometry")
            if (
                isinstance(class_name, str)
                and class_name
                and isinstance(tool_unit_id, str)
                and tool_unit_id
                and isinstance(geometry, dict)
            ):
                annotations.append(
                    ParsedAnnotation(
                        class_name=class_name,
                        tool_unit_id=tool_unit_id,
                        geometry=geometry,
                        source_id=ann.get("source_id"),
                        attributes=dict(ann.get("attributes") or {{}}),
                    )
                )
        yield ParsedItem(
            media_path=media_path,
            width=entry.get("width"),
            height=entry.get("height"),
            annotations=annotations,
        )


def render_export(ctx: ExportContext) -> Iterator[ExportFile | ExportMediaRef]:
    """Consume streaming ``ctx.tasks`` and yield exported files."""
    items: list[dict[str, Any]] = []
    for task in ctx.tasks:
        items.append(
            {{
                "task_id": task.task_id,
                "media_path": task.file_path,
                "width": task.width,
                "height": task.height,
                "annotations": task.annotations,
            }}
        )
    document = {{
        "format": FORMAT_ID,
        "media_type": ctx.media_type,
        "items": items,
    }}
    yield ExportFile(
        path="annotations.json",
        content=json.dumps(document, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )


def main() -> int:
    return run_stdio_adapter(parse_import=parse_import, render_export=render_export)


if __name__ == "__main__":
    raise SystemExit(main())
''',
        encoding="utf-8",
    )

    (tests_dir / "test_adapter.py").write_text(
        f'''from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from {pkg_name}.adapter import parse_import, render_export
from yoao_plugin_sdk.format_adapter import (
    ENV_INPUT_DIR,
    FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
    run_stdio_adapter,
)


def test_stdio_export_and_import_round_trip(tmp_path: Path, monkeypatch) -> None:
    export_in = io.StringIO(
        "\\n".join(
            [
                json.dumps(
                    {{
                        "type": "meta",
                        "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                        "operation": "render_export",
                        "format_id": {slug!r},
                        "media_type": "image",
                        "options": {{}},
                    }}
                ),
                json.dumps(
                    {{
                        "type": "task",
                        "task": {{
                            "task_id": "11111111-1111-4111-8111-111111111111",
                            "display_id": "T-1",
                            "file_path": "images/sample.jpg",
                            "width": 640,
                            "height": 480,
                            "annotations": [
                                {{
                                    "class_name": "object",
                                    "tool_unit_id": "bbox",
                                    "geometry": {{
                                        "type": "bbox",
                                        "x": 0.1,
                                        "y": 0.2,
                                        "w": 0.3,
                                        "h": 0.4,
                                    }},
                                }}
                            ],
                        }},
                    }}
                ),
                json.dumps({{"type": "end"}}),
            ]
        )
        + "\\n"
    )
    export_out = io.StringIO()
    export_err = io.StringIO()
    assert (
        run_stdio_adapter(
            parse_import=parse_import,
            render_export=render_export,
            stdin=export_in,
            stdout=export_out,
            stderr=export_err,
        )
        == 0
    )
    export_records = [json.loads(line) for line in export_out.getvalue().splitlines()]
    assert export_records[-1] == {{
        "type": "end",
        "summary": {{"file_count": 1, "media_ref_count": 0}},
    }}
    exported_text = export_records[0]["content"]

    staged_file = tmp_path / "annotations.json"
    staged_file.write_text(exported_text, encoding="utf-8")
    monkeypatch.setenv(ENV_INPUT_DIR, str(tmp_path))

    import_in = io.StringIO(
        "\\n".join(
            [
                json.dumps(
                    {{
                        "type": "meta",
                        "protocol_version": FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
                        "operation": "parse_import",
                        "format_id": {slug!r},
                        "media_type": "image",
                        "staged_sha256": hashlib.sha256(
                            exported_text.encode("utf-8")
                        ).hexdigest(),
                        "input_handle": "annotations.json",
                        "input_size_bytes": staged_file.stat().st_size,
                        "mapping": {{}},
                        "options": {{}},
                    }}
                ),
                json.dumps({{"type": "end"}}),
            ]
        )
        + "\\n"
    )
    import_out = io.StringIO()
    import_err = io.StringIO()
    assert (
        run_stdio_adapter(
            parse_import=parse_import,
            render_export=render_export,
            stdin=import_in,
            stdout=import_out,
            stderr=import_err,
        )
        == 0
    )
    import_records = [json.loads(line) for line in import_out.getvalue().splitlines()]
    assert import_records[-1] == {{"type": "end", "summary": {{"item_count": 1}}}}
    assert import_records[0]["item"]["media_path"] == "images/sample.jpg"
''',
        encoding="utf-8",
    )


__all__ = ["init_format_adapter_project"]
