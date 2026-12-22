"""Environment for isolated provider child processes.

Route control and plugin-registration variables belong to the platform and
operator boundary. A provider started for local checks or development must not
inherit them and become its own routing controller.
"""

from __future__ import annotations

from collections.abc import Mapping

_EXCLUDED_PREFIXES = ("YOAO_PLUGIN_", "ROUTE_")


def isolated_provider_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Return ``environ`` without platform authority or plugin registration keys."""

    return {
        key: value
        for key, value in environ.items()
        if not key.startswith(_EXCLUDED_PREFIXES)
    }
