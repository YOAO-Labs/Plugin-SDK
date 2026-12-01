"""Framework-independent detection plugin authoring API."""
from .types import (
    CpuStandaloneMode,
    DeploymentMode,
    Detection,
    DetectionConfig,
    DetectionModel,
    DetectionProvider,
    GpuLocalDevMode,
    GpuManagedMode,
)
from .manifest import load_manifest
from .app import create_detection_app

__all__ = [
    "CpuStandaloneMode",
    "DeploymentMode",
    "Detection",
    "DetectionConfig",
    "DetectionModel",
    "DetectionProvider",
    "GpuLocalDevMode",
    "GpuManagedMode",
    "create_detection_app",
    "load_manifest",
]
