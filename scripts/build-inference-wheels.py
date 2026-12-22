#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["build==1.3.0", "packaging==25.0", "pyproject-hooks==1.2.0", "setuptools==80.9.0", "wheel==0.45.1"]
# ///
"""Pack the platform and plugin SDK wheels from committed trees for one release."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build_wheel(repo, revision, repository, project, distribution, output):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    epoch = git("show", "-s", "--format=%ct", commit)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)
        archive = source / "source.tar"
        git("-c", "tar.umask=0022", "archive", "--output", str(archive), commit, project)
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(output), str(source / project)],
            env={**os.environ, "SOURCE_DATE_EPOCH": epoch, "PYTHONHASHSEED": "0"},
            check=True,
        )
    wheel, = output.glob(distribution.replace("-", "_") + "-*-py3-none-any.whl")
    return {
        "name": distribution,
        "version": wheel.name.split("-")[1],
        "file": wheel.name,
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "source_repository": f"https://github.com/YOAO-Labs/{repository}",
        "source_revision": commit,
        "source_date_epoch": int(epoch),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=Path, required=True, help="YOAO repository")
    parser.add_argument("--platform-revision", required=True, help="YOAO commit")
    parser.add_argument("--revision", required=True, help="Plugin-SDK commit")
    parser.add_argument("--output", type=Path, required=True, help="new artifact directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.pop("PYTHONPATH", None)
    os.umask(0o022)
    manifest = {
        "schema_version": 1,
        "builders": {
            name: importlib.metadata.version(name)
            for name in ("build", "packaging", "pyproject-hooks", "setuptools", "wheel")
        },
        "files": [
            build_wheel(args.platform, args.platform_revision, "YOAO", "packages/python-sdk", "yoao-sdk", output),
            build_wheel(ROOT, args.revision, "Plugin-SDK", "packages/python", "yoao-plugin-sdk", output),
        ],
    }
    data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (output / "manifest.json").write_bytes(data)
    print(f"{hashlib.sha256(data).hexdigest()}  {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
