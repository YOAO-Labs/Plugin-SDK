from __future__ import annotations

from yoao_plugin_sdk._version import __version__
from yoao_plugin_sdk.auth import read_secret, verify_bearer_token
from yoao_plugin_sdk.manifest import (
    ALLOWED_ICON_EXTENSIONS,
    EXTENSION_MANIFEST_SCHEMA,
    EXTENSION_POINTS,
    MAX_ICON_BYTES,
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
    validate_package_icon_file,
    validate_safe_icon_path,
)

__all__ = [
    "ALLOWED_ICON_EXTENSIONS",
    "EXTENSION_MANIFEST_SCHEMA",
    "EXTENSION_POINTS",
    "MAX_ICON_BYTES",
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
    "validate_package_icon_file",
    "validate_safe_icon_path",
    "verify_bearer_token",
]
