"""CPU and memory charged to the process's Linux cgroup, independent of NVML."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from mmap import PAGESIZE
from pathlib import Path
from sys import maxsize
from time import monotonic_ns

_PROC_SELF = Path("/proc/self")
# Linux PAGE_COUNTER_MAX in bytes. v1 returns this value for an unlimited cgroup.
_V1_UNLIMITED = (maxsize // PAGESIZE if maxsize > 2**31 else maxsize) * PAGESIZE


@dataclass(frozen=True, slots=True)
class _Group:
    directory: Path
    mount: Path
    unified: bool


def _mount_path(field: str) -> Path:
    return Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field))


def _groups(membership: str) -> tuple[_Group | None, _Group | None]:
    members: dict[str, Path] = {}
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        path = Path(fields[2])
        if path.is_absolute() and ".." not in path.parts:
            for controller in fields[1].split(","):
                if controller in ("", "cpuacct", "memory"):
                    members[controller] = path

    try:
        mounts = (_PROC_SELF / "mountinfo").read_text(errors="surrogateescape")
    except OSError:
        return None, None

    groups: dict[str, _Group] = {}
    for line in mounts.splitlines():
        before, _, after = line.partition(" - ")
        if not after.startswith(("cgroup2 ", "cgroup ")):
            continue
        fields, fs = before.split(), after.split()
        if len(fields) < 5 or len(fs) < 3:
            continue
        unified = fs[0] == "cgroup2"
        root, mount = _mount_path(fields[3]), _mount_path(fields[4])
        for controller in ("",) if unified else fs[2].split(","):
            member = members.get(controller)
            if member is None:
                continue
            if member.is_relative_to(root):
                directory = mount / member.relative_to(root)
            else:
                # Some container mounts expose a host subtree, but /proc/self/cgroup
                # names the group relative to the container's cgroup namespace.
                directory = mount / member.relative_to("/")
                try:
                    with (directory / "cgroup.procs").open() as pids:
                        if f"{os.getpid()}\n" not in pids:
                            continue
                except OSError:
                    continue
            if member == root == Path("/") and not (
                unified and os.path.isfile(directory / "cgroup.type")
            ):
                # The hierarchy root's cpu.stat includes the entire host. Only a
                # non-root v2 cgroup (including a container's root) has cgroup.type.
                continue
            groups[controller] = _Group(directory, mount, unified)
    return (
        groups.get("cpuacct" if "cpuacct" in members else ""),
        groups.get("memory" if "memory" in members else ""),
    )


def _cpu_usage_ns(group: _Group) -> int | None:
    try:
        if not group.unified:
            return int((group.directory / "cpuacct.usage").read_text())
        with (group.directory / "cpu.stat").open() as stats:
            for line in stats:
                key, _, value = line.partition(" ")
                if key == "usage_usec":
                    return int(value) * 1000
    except (OSError, ValueError):
        pass
    return None


def _physical_memory() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return None
    return pages * page_size if pages > 0 and page_size > 0 else None


def _memory_percent(group: _Group) -> float | None:
    usage_file = "memory.current" if group.unified else "memory.usage_in_bytes"
    limit_file = "memory.max" if group.unified else "memory.limit_in_bytes"
    limit: int | None = None
    directory = group.directory
    try:
        used = int((directory / usage_file).read_text())
        while True:
            try:
                value = (directory / limit_file).read_text().strip()
            except FileNotFoundError:
                # The v2 hierarchy root has no memory.max. A missing limit on
                # the workload itself is not evidence that it is unlimited.
                if not (
                    group.unified
                    and directory == group.mount != group.directory
                    and not os.path.isfile(directory / "cgroup.type")
                ):
                    return None
            else:
                if value != ("max" if group.unified else "-1"):
                    cap = int(value)
                    if group.unified or cap < _V1_UNLIMITED:
                        limit = cap if limit is None else min(limit, cap)
            if directory == group.mount:
                break
            directory = directory.parent
    except (OSError, ValueError):
        return None
    if limit is None:
        limit = _physical_memory()
    return used * 100 / limit if used >= 0 and limit is not None and limit > 0 else None


class CgroupUsage:
    """One CPU counter baseline per collector and cgroup membership."""

    def __init__(self) -> None:
        self._membership: str | None = None
        self._cpu: _Group | None = None
        self._memory: _Group | None = None
        self._previous: tuple[int, int] | None = None

    def sample(self) -> tuple[float | None, float | None]:
        try:
            membership = (_PROC_SELF / "cgroup").read_text(errors="surrogateescape")
        except OSError:
            membership = None
        if self._membership != membership:
            self._membership = membership
            self._cpu, self._memory = _groups(membership) if membership else (None, None)
            self._previous = None

        cpu = None
        usage = _cpu_usage_ns(self._cpu) if self._cpu else None
        if usage is None or usage < 0:
            self._previous = None
        else:
            now = monotonic_ns()
            previous = self._previous
            self._previous = (now, usage)
            if previous is not None and now > previous[0] and usage >= previous[1]:
                cpu = (usage - previous[1]) * 100 / (now - previous[0])
        return cpu, _memory_percent(self._memory) if self._memory else None
