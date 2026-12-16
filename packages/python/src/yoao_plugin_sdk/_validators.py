from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

_NUMERIC_HOST_PATTERN = re.compile(
    r"^(?:[0-9]+|0[xX][0-9a-fA-F]+)(?:\.(?:[0-9]+|0[xX][0-9a-fA-F]+)){0,3}$"
)
_DOMAIN_LABEL_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _validate_printable_text(value: str, *, max_length: int, label: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{label} must be a string")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_length or _has_control_chars(value):
        raise ValueError(f"{label} must be 1..{max_length} printable characters")
    return cleaned


def _is_forbidden_public_host(hostname: str) -> bool:
    lowered = hostname.lower().rstrip(".")
    if not lowered or lowered == "localhost" or lowered.endswith(".localhost"):
        return True
    try:
        addr = ipaddress.ip_address(lowered)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
    except ValueError:
        return bool(_NUMERIC_HOST_PATTERN.fullmatch(lowered))
    return (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_reserved
        or not addr.is_global
    )


def validate_homepage(value: str | None) -> str | None:
    if value is None:
        return None
    if (
        not value
        or value != value.strip()
        or len(value) > 255
        or any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in value)
    ):
        raise ValueError("homepage must be a valid https:// URL up to 255 ASCII chars")
    parsed = urlsplit(value)
    if parsed.netloc.endswith(":"):
        raise ValueError("homepage must not contain an empty port")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("homepage contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("homepage port out of range")
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or _is_forbidden_public_host(parsed.hostname)
    ):
        raise ValueError("homepage must be a public https:// URL")
    return value


def validate_egress_host(host: str) -> str:
    if (
        type(host) is not str
        or not host
        or host != host.strip()
        or len(host) > 253
        or _has_control_chars(host)
    ):
        raise ValueError("allowed_egress_hosts entries must be valid hostnames")
    if "://" in host or "/" in host or ":" in host or "*" in host:
        raise ValueError("allowed_egress_hosts entries must be plain hostnames")
    lowered = host.rstrip(".").lower()
    if not lowered or _is_forbidden_public_host(lowered):
        raise ValueError(f"forbidden egress host: {host}")
    try:
        ipaddress.ip_address(lowered)
    except ValueError:
        try:
            ascii_host = lowered.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise ValueError("invalid egress hostname") from exc
        if len(ascii_host) > 253 or any(
            not _DOMAIN_LABEL_PATTERN.fullmatch(label) for label in ascii_host.split(".")
        ):
            raise ValueError("invalid egress hostname")
        return ascii_host
    return lowered
