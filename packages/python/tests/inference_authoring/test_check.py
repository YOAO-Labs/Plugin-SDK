import json
from types import SimpleNamespace

import pytest

from yoao_plugin_sdk.inference.authoring.check import _assert_matches, load_fixtures
from yoao_plugin_sdk.inference.authoring import qualification
from yoao_plugin_sdk.inference.authoring.qualification import _validate_native


def fixture():
    return {"multi": {"image": "multi.png", "box_tolerance": 1, "score_tolerance": .05,
                      "detections": [{"native_class_index": 0, "label": "cat", "box": [10, 10, 20, 20], "score": .9},
                                     {"native_class_index": 1, "label": "dog", "box": [40, 40, 30, 30], "score": .8}]},
            "empty": {"image": "empty.png", "box_tolerance": 0, "score_tolerance": 0, "detections": []}}


def actual(index, label, x, y, w, h, score):
    return {"type": "rectanglelabels", "native_class_index": index, "score": score,
            "value": {"x": x, "y": y, "width": w, "height": h, "rectanglelabels": [label]}}


def test_fixtures_require_real_multibox_and_empty_expectations(tmp_path):
    path = tmp_path / "fixtures.json"
    cases = fixture()
    path.write_text(json.dumps(cases))
    loaded, images = load_fixtures(path)
    assert loaded == cases
    assert images["multi"] == tmp_path / "multi.png"
    cases["multi"]["detections"] = []
    path.write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="at least two"):
        load_fixtures(path)


def test_matches_all_detections_regardless_of_order_and_rejects_mismatch():
    case = fixture()["multi"]
    detections = [actual(1, "dog", 40, 40, 30, 30, .8), actual(0, "cat", 10.5, 10, 20, 20, .9)]
    _assert_matches("multi", detections, case)
    detections[0]["native_class_index"] = 0
    with pytest.raises(ValueError, match="did not match"):
        _assert_matches("multi", detections, case)
    with pytest.raises(ValueError, match="expected 2"):
        _assert_matches("multi", [], case)


def test_native_report_rejects_missing_or_failed_evidence():
    names = ("missing_weights", "wrong_device", "gpu_residency", "native_multi", "native_empty", "gpu_release")
    report = {"mode": "local-isolated", "device": "cuda:0", "gpu_uuid": "GPU-123", "platform_managed_qualified": False,
              "checks": {name: {"passed": True, "detail": "observed"} for name in names}}
    _validate_native(report, "cuda:0", "GPU-123")
    report["checks"]["gpu_release"]["passed"] = False
    with pytest.raises(ValueError, match="gpu_release"):
        _validate_native(report, "cuda:0", "GPU-123")
    report["checks"]["gpu_release"]["passed"] = True
    report["platform_managed_qualified"] = True
    with pytest.raises(ValueError, match="scope"):
        _validate_native(report, "cuda:0", "GPU-123")


@pytest.mark.parametrize("entrypoint", ["../plugin", "/usr/bin/plugin", "plugin serve", "", "-plugin"])
def test_qualification_rejects_non_script_entrypoints(tmp_path, entrypoint):
    with pytest.raises(ValueError, match="entrypoint"):
        qualification.qualify_local(tmp_path, "cuda:0", "GPU-123", tmp_path, tmp_path / "report",
                                    entrypoint=entrypoint)


def test_qualification_rejects_missing_script(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="was not found"):
        qualification.qualify_local(tmp_path, "cuda:0", "GPU-123", tmp_path, tmp_path / "report",
                                    entrypoint="custom-plugin")


def test_qualification_runs_selected_script_for_probe_and_server(tmp_path, monkeypatch):
    multi, empty = tmp_path / "multi.png", tmp_path / "empty.png"
    multi.write_bytes(b"image")
    monkeypatch.setattr(qualification.shutil, "which", lambda name: "/env/bin/" + name)
    monkeypatch.setattr(qualification, "load_fixtures", lambda _: ({}, {"multi": multi, "empty": empty}))
    names = ("missing_weights", "wrong_device", "gpu_residency", "native_multi", "native_empty", "gpu_release")
    native = {"mode": "local-isolated", "device": "cuda:0", "gpu_uuid": "GPU-123",
              "platform_managed_qualified": False,
              "checks": {name: {"passed": True, "detail": "observed"} for name in names}}
    commands = []
    environments = []
    def run(command, **kwargs):
        commands.append(command)
        environments.append(kwargs["env"])
        from pathlib import Path
        Path(command[command.index("--output") + 1]).write_text(json.dumps(native))
        return SimpleNamespace(returncode=0)
    class Process:
        def poll(self):
            return None
        def terminate(self):
            pass
        def wait(self, timeout=None):
            pass
    def popen(command, **kwargs):
        commands.append(command)
        environments.append(kwargs["env"])
        return Process()
    class Client:
        def __init__(self, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get(self, url):
            assert url.startswith("http://127.0.0.1:")
            return SimpleNamespace(status_code=200)
    async def lifecycle(*args):
        return {"passed": True}
    monkeypatch.setattr(qualification.subprocess, "run", run)
    monkeypatch.setattr(qualification.subprocess, "Popen", popen)
    monkeypatch.setattr(qualification.httpx, "Client", Client)
    monkeypatch.setattr(qualification, "check_http", lambda *args: {"passed": True})
    monkeypatch.setattr(qualification, "_lifecycle", lifecycle)
    monkeypatch.setenv("ROUTE_CONTROL_TOKEN", "route-control-secret")
    monkeypatch.setenv("ROUTE_CONTROL_TOKEN_FILE", "/private/route-token")
    monkeypatch.setenv("ROUTE_REGISTRY_ID", "12345678-1234-4234-8234-123456789abc")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", "/private/yoao-plugin-token")
    monkeypatch.setenv("AAP_ROUTE_CONTROL_TOKEN_FILE", "/private/retired-route-token")
    monkeypatch.setenv("AAP_PLUGIN_TOKEN_FILE", "/private/plugin-token")
    monkeypatch.setenv("QUALIFICATION_SENTINEL", "kept")
    report = qualification.qualify_local(tmp_path / "fixtures", "cuda:0", "GPU-123",
                                         tmp_path, tmp_path / "report.json", entrypoint="custom-plugin")
    assert [command[:2] for command in commands] == [
        ["/env/bin/custom-plugin", "probe"], ["/env/bin/custom-plugin", "qualification-server"]]
    assert "--device" in commands[1] and "--gpu-uuid" in commands[1]
    assert len(environments) == 2
    for environment in environments:
        assert "ROUTE_CONTROL_TOKEN" not in environment
        assert "ROUTE_CONTROL_TOKEN_FILE" not in environment
        assert "ROUTE_REGISTRY_ID" not in environment
        assert "YOAO_PLUGIN_TOKEN_FILE" not in environment
        assert "AAP_ROUTE_CONTROL_TOKEN_FILE" not in environment
        assert "AAP_PLUGIN_TOKEN_FILE" not in environment
        assert environment["QUALIFICATION_SENTINEL"] == "kept"
    assert not report["platform_managed_qualified"]


@pytest.mark.skipif(
    __import__("os").name != "posix",
    reason="POSIX process-group grandchild termination verification",
)
def test_qualification_stage2_terminates_process_group_grandchildren(tmp_path, monkeypatch):
    """SDK-ISM-10: Stage 2 qualification-server cleanup reaps spawned GPU grandchildren."""
    import os
    import sys
    import time

    multi, empty = tmp_path / "multi.png", tmp_path / "empty.png"
    multi.write_bytes(b"image")
    grandchild_pid_file = tmp_path / "grandchild.pid"
    fake_script = tmp_path / "fake-plugin"
    fake_script.write_text(
        f"""#!{sys.executable}
import json
import os
from pathlib import Path
import subprocess
import sys
import time

mode = sys.argv[1]
if mode == "probe":
    out = Path(sys.argv[sys.argv.index("--output") + 1])
    names = ("missing_weights", "wrong_device", "gpu_residency", "native_multi", "native_empty", "gpu_release")
    out.write_text(json.dumps({{
        "mode": "local-isolated",
        "device": "cuda:0",
        "gpu_uuid": "GPU-123",
        "platform_managed_qualified": False,
        "checks": {{name: {{"passed": True, "detail": "ok"}} for name in names}},
    }}), encoding="utf-8")
    raise SystemExit(0)

if mode == "qualification-server":
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    Path({str(grandchild_pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
    time.sleep(60)
""",
        encoding="utf-8",
    )
    os.chmod(fake_script, 0o755)

    monkeypatch.setattr(qualification.shutil, "which", lambda _name: str(fake_script))
    monkeypatch.setattr(
        qualification, "load_fixtures", lambda _: ({}, {"multi": multi, "empty": empty})
    )

    class _ReadyClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url):
            if grandchild_pid_file.is_file():
                return SimpleNamespace(status_code=200)
            raise qualification.httpx.ConnectError("waiting for grandchild")

    monkeypatch.setattr(qualification.httpx, "Client", _ReadyClient)
    monkeypatch.setattr(
        qualification,
        "check_http",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("abort stage2")),
    )

    with pytest.raises(RuntimeError, match="abort stage2"):
        qualification.qualify_local(
            tmp_path / "fixtures",
            "cuda:0",
            "GPU-123",
            tmp_path,
            tmp_path / "report.json",
            entrypoint="fake-plugin",
        )

    assert grandchild_pid_file.is_file()
    gpid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 3.0
    try:
        while time.monotonic() < deadline:
            try:
                os.kill(gpid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"Stage 2 grandchild PID {gpid} survived process-group cleanup")
    finally:
        try:
            os.kill(gpid, 9)
        except ProcessLookupError:
            pass
