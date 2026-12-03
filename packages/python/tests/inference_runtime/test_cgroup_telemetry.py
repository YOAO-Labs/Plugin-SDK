"""Cgroup-backed PerfHud readings without NVML or psutil."""

from __future__ import annotations

import os
from itertools import count
from pathlib import Path

import pytest

from yoao_plugin_sdk.inference.runtime import NvmlPerfHudCollector, _cgroup


@pytest.fixture
def proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    proc = tmp_path / "proc-self"
    proc.mkdir()
    monkeypatch.setattr(_cgroup, "_PROC_SELF", proc)
    monkeypatch.setattr(_cgroup, "monotonic_ns", count(0, 1_000_000_000).__next__)
    return proc


def _mount(
    path: Path, *, fs: str = "cgroup2", root: str = "/", options: str = "rw"
) -> str:
    path.mkdir()
    mount = str(path).replace("\\", r"\134").replace(" ", r"\040")
    return f"13 12 0:30 {root} {mount} ro,nosuid - {fs} {fs} {options}\n"


def _collector() -> NvmlPerfHudCollector:
    return NvmlPerfHudCollector(nvml_module=object(), psutil_module=object(), environ={})


def test_v2_uses_own_group_and_visible_parent_limit(tmp_path: Path, proc: Path) -> None:
    mount = tmp_path / "unified mount"
    (proc / "mountinfo").write_text(_mount(mount))
    (proc / "cgroup").write_text("0::/pool/worker\n")
    group = mount / "pool/worker"
    group.mkdir(parents=True)
    (mount / "cpu.stat").write_text("usage_usec 99999999\n")
    (group.parent / "memory.max").write_text("4096")
    (group / "memory.max").write_text("max")
    (group / "memory.current").write_text("1024")
    usage = group / "cpu.stat"
    usage.write_text("usage_usec 500000\nuser_usec 100000\n")

    with _collector() as collector:
        first = collector.sample_snapshot()
        assert first.container_cpu_percent is None
        assert first.container_memory_percent == 25.0
        assert first.cpu_percent is first.ram_percent is None
        usage.write_text("usage_usec 2000000\nuser_usec 200000\n")
        assert collector.sample()["container_cpu_percent"] == 150.0
        (group / "memory.max").unlink()
        idle = collector.sample()
        assert idle["container_cpu_percent"] == 0.0
        assert "container_memory_percent" not in idle
        usage.write_text("usage_usec 100\n")
        assert collector.sample_snapshot().container_cpu_percent is None
        usage.unlink()
        (group / "memory.max").write_text("4096")
        (group / "memory.current").write_text("0")
        assert collector.sample() == {"container_memory_percent": 0.0}
        (mount / "cgroup.type").write_text("domain")
        assert collector.sample() == {}


def test_v2_namespace_root_uses_physical_ram_only_when_unlimited(
    tmp_path: Path, proc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount = tmp_path / "container"
    (proc / "mountinfo").write_text(_mount(mount))
    (proc / "cgroup").write_text("0::/\n")
    (mount / "cgroup.type").write_text("domain")
    (mount / "memory.current").write_text("4096")
    (mount / "memory.max").write_text("max")
    capacity = {"SC_PHYS_PAGES": 4, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(_cgroup.os, "sysconf", capacity.__getitem__)
    with _collector() as collector:
        assert collector.sample() == {"container_memory_percent": 25.0}
        capacity["SC_PHYS_PAGES"] = -1
        assert collector.sample() == {}
        (mount / "memory.max").write_text("8192")
        assert collector.sample() == {"container_memory_percent": 50.0}
        capacity["SC_PHYS_PAGES"] = 4
        (mount / "memory.max").write_text("32768")
        assert collector.sample() == {"container_memory_percent": 12.5}
        (mount / "memory.max").write_text("0")
        assert collector.sample() == {}
        (mount / "memory.max").write_text("bad")
        assert collector.sample() == {}


def test_hierarchy_root_is_not_container_cpu(tmp_path: Path, proc: Path) -> None:
    mount = tmp_path / "host"
    (proc / "mountinfo").write_text(_mount(mount))
    (proc / "cgroup").write_text("0::/\n")
    (mount / "cpu.stat").write_text("usage_usec 1000\n")
    with _collector() as collector:
        assert collector.sample() == {}
        (mount / "cpu.stat").write_text("usage_usec 1000000\n")
        assert collector.sample() == {}


def test_v1_resolves_split_controller_mounts_and_unlimited_sentinel(
    tmp_path: Path, proc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu, ram = tmp_path / "cpu,cpuacct", tmp_path / "memory"
    (proc / "mountinfo").write_text(
        _mount(cpu, fs="cgroup", options="rw,cpu,cpuacct")
        + _mount(ram, fs="cgroup", options="rw,memory", root="/docker/a")
    )
    (proc / "cgroup").write_text("6:cpu,cpuacct:/docker/a\n8:memory:/docker/a\n")
    cpu_group = cpu / "docker/a"
    cpu_group.mkdir(parents=True)
    usage = cpu_group / "cpuacct.usage"
    usage.write_text("250000000")
    (ram / "memory.usage_in_bytes").write_text("4096")
    (ram / "memory.limit_in_bytes").write_text("9223372036854771712")
    capacity = {"SC_PHYS_PAGES": 4, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(_cgroup.os, "sysconf", capacity.__getitem__)
    with _collector() as collector:
        assert collector.sample() == {"container_memory_percent": 25.0}
        (ram / "memory.limit_in_bytes").write_text("8192")
        usage.write_text("500000000")
        assert collector.sample() == {
            "container_cpu_percent": 25.0,
            "container_memory_percent": 50.0,
        }
        (proc / "cgroup").write_text("6:cpu,cpuacct:/docker/b\n8:memory:/docker/a\n")
        other = cpu / "docker/b"
        other.mkdir()
        (other / "cpuacct.usage").write_text("900000000")
        assert collector.sample() == {"container_memory_percent": 50.0}


def test_namespace_relative_path_must_belong_to_the_process(tmp_path: Path, proc: Path) -> None:
    mount = tmp_path / "subtree"
    (proc / "mountinfo").write_text(_mount(mount, root="/docker/a"))
    (proc / "cgroup").write_text("0::/\n")
    (mount / "memory.current").write_text("2048")
    (mount / "memory.max").write_text("8192")
    (mount / "cgroup.procs").write_text(f"{os.getpid() + 1}\n")
    with _collector() as collector:
        assert collector.sample() == {}
    (mount / "cgroup.procs").write_text(f"{os.getpid()}\n")
    with _collector() as collector:
        assert collector.sample() == {"container_memory_percent": 25.0}
