from __future__ import annotations

from yoao_plugin_sdk._version import __version__
from yoao_plugin_sdk.auth import read_secret, verify_bearer_token
from yoao_plugin_sdk.manifest import (
    EXTENSION_MANIFEST_SCHEMA,
    EXTENSION_POINTS,
    CatalogArtifactsManifestV1,
    CatalogTargetArtifactV1,
    CatalogWeightAssetV1,
    ExtensionManifestV1,
    ExtensionResourceV1,
    FormatAdapterExtensionStdioV1,
    load_catalog_artifacts_file,
    load_manifest_file,
    validate_catalog_artifacts_dict,
    validate_manifest_dict,
)

__all__ = [
    "EXTENSION_MANIFEST_SCHEMA",
    "EXTENSION_POINTS",
    "CatalogArtifactsManifestV1",
    "CatalogTargetArtifactV1",
    "CatalogWeightAssetV1",
    "ExtensionManifestV1",
    "ExtensionResourceV1",
    "FormatAdapterExtensionStdioV1",
    "__version__",
    "load_catalog_artifacts_file",
    "load_manifest_file",
    "read_secret",
    "validate_catalog_artifacts_dict",
    "validate_manifest_dict",
    "verify_bearer_token",
]
