"""Validate plugin installation intent using the shared inference contract."""
from pathlib import Path

from yoao.contracts.inference.plugin import PluginManifest, parse_inference_manifest


def load_manifest(path: str | Path) -> PluginManifest:
    target = Path(path)
    if target.name == "yoao-plugin.json":
        raise ValueError(
            "legacy yoao-plugin.json is unsupported; use manifest.json with yoao-extension-manifest/v1"
        )
    return parse_inference_manifest(target.read_text(encoding="utf-8"))
