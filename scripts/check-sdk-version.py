"""Check the pushed commit or CI merge against the matching Plugin-SDK release."""

import ast
import json
import os
import re
import subprocess
import sys


PY_VERSION = "packages/python/src/yoao_plugin_sdk/_version.py"
JS_PACKAGE = "packages/js/package.json"
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = re.compile(rf"({NUMBER}\.{NUMBER}\.{NUMBER})(?:-rc\.({NUMBER}))?")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).rstrip("\n")


def versions(target):
    manifest = json.loads(git("show", f"{target}:{JS_PACKAGE}"))
    js = manifest.get("version")
    match = VERSION.fullmatch(js) if isinstance(js, str) else None
    if not match:
        raise ValueError(f"{JS_PACKAGE}: expected X.Y.Z or X.Y.Z-rc.N")
    expected = match[1] + (f"rc{match[2]}" if match[2] else "")
    tree = ast.parse(git("show", f"{target}:{PY_VERSION}"), filename=PY_VERSION)
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    ]
    if (
        len(values) != 1
        or not isinstance(values[0], ast.Constant)
        or values[0].value != expected
    ):
        raise ValueError(
            f'{PY_VERSION}: expected __version__ = "{expected}" for npm {js}'
        )
    return manifest


def sdk_changed(tag, target, manifest):
    paths = ["packages/python", "packages/js"]
    if (
        manifest.get("name") == "@yoao/plugin-sdk"
        and set(manifest.get("files", []))
        == {"src", "README.md", "README.zh-CN.md", "LICENSE"}
        and "main" not in manifest
        and all(
            path.startswith("src/") and ".." not in path
            for path in manifest.get("bin", {}).values()
        )
        and not {"prepack", "prepare", "prepublishOnly"}.intersection(
            manifest.get("scripts", {})
        )
    ):
        paths.append(":(exclude)packages/js/test/**")
    return bool(
        git(
            "diff",
            "--name-only",
            "--no-renames",
            "--no-ext-diff",
            tag,
            target,
            "--",
            *paths,
        )
    )


def check():
    target = (
        os.getenv("PRE_COMMIT_TO_REF") or os.getenv("PRE_COMMIT_LOCAL_BRANCH") or "HEAD"
    )
    target = git("rev-parse", "--verify", "--end-of-options", f"{target}^{{commit}}")
    manifest = versions(target)
    tag = f"v{manifest['version']}"
    ref = f"refs/tags/{tag}"
    if git("tag", "--list", tag):
        if sdk_changed(ref, target, manifest):
            raise ValueError(
                f"Plugin-SDK {tag} is published. Update both {PY_VERSION} and {JS_PACKAGE} "
                "to the same unpublished version. Parallel branches may share it."
            )
        return

    remote = os.getenv("PRE_COMMIT_REMOTE_NAME")
    if remote and git("ls-remote", "--refs", "--", remote, ref):
        raise ValueError(f"Remote has {tag}. Run git fetch --tags before pushing.")


if __name__ == "__main__":
    try:
        check()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Plugin-SDK version check failed: git {error.cmd[1]} failed")
    except (SyntaxError, ValueError) as error:
        sys.exit(f"Plugin-SDK version check failed: {error}")
