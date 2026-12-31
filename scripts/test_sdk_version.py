import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(__file__).with_name("check-sdk-version.py").resolve()
PY_VERSION = "packages/python/src/yoao_plugin_sdk/_version.py"
JS_PACKAGE = "packages/js/package.json"


class VersionGuard(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("GIT_", "PRE_COMMIT_"))
        }
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.manifest = {
            "name": "@yoao/plugin-sdk",
            "files": ["src", "README.md", "README.zh-CN.md", "LICENSE"],
            "bin": {"cli": "src/cli.mjs"},
            "scripts": {"test": "node --test"},
        }
        self.versions("1.0.0", "1.0.0")
        self.write("packages/js/src/cli.mjs", "export {}")
        self.write("packages/js/test/sdk.test.mjs", "test()")
        self.snapshot()
        self.git("tag", "-a", "v1.0.0", "-m", "published")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.root, env=self.env, text=True
        ).strip()

    def write(self, path, content):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content + "\n", encoding="utf-8")

    def versions(self, py, js):
        self.write(PY_VERSION, f'__version__ = "{py}"')
        self.manifest["version"] = js
        self.write(JS_PACKAGE, json.dumps(self.manifest))

    def snapshot(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "snapshot")
        return self.git("rev-parse", "HEAD")

    def check(self, error=None, **env):
        run = subprocess.run(
            [sys.executable, CHECK],
            cwd=self.root,
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 1 if error else 0, run.stderr)
        if error:
            self.assertIn(error, run.stderr)

    def test_published_source_packaging_and_deletions_need_a_bump(self):
        for path in (
            "packages/python/src/yoao_plugin_sdk/new.py",
            "packages/python/pyproject.toml",
            "packages/python/tests/test_sdk.py",
            "packages/js/src/index.d.ts",
            "packages/js/README.md",
            "packages/js/LICENSE",
        ):
            with self.subTest(path=path):
                self.write(path, "changed")
                self.snapshot()
                self.check("v1.0.0 is published")
                (self.root / path).unlink()
                self.snapshot()
        (self.root / "packages/js/src/cli.mjs").unlink()
        self.snapshot()
        self.check("v1.0.0 is published")

    def test_unshipped_files_do_not_force_a_release(self):
        self.write("scripts/protocol-requirements.lock", "updated")
        self.write("README.md", "project docs")
        self.write("packages/js/test/sdk.test.mjs", "new test")
        self.snapshot()
        self.check()
        self.manifest["files"].append("test")
        self.versions("1.0.0", "1.0.0")
        self.snapshot()
        self.check("v1.0.0 is published")

    def test_tests_are_not_exempt_when_the_tag_ships_them(self):
        self.manifest["files"].append("test")
        self.versions("1.0.1", "1.0.1")
        self.snapshot()
        self.git("tag", "v1.0.1")
        self.write("packages/js/test/sdk.test.mjs", "new test")
        self.snapshot()
        self.check("v1.0.1 is published")

    def test_parallel_candidates_only_freeze_on_publication(self):
        for branch in ("first", "second"):
            self.git("switch", "-qc", branch, "main")
            self.versions("1.0.1", "1.0.1")
            self.write("packages/js/src/cli.mjs", branch)
            self.snapshot()
            self.check()
        self.write("packages/python/src/yoao_plugin_sdk/api.py", "pass")
        other = self.snapshot()
        self.check()
        self.git("tag", "v1.0.1", "first")
        self.check("v1.0.1 is published")
        self.check(PRE_COMMIT_LOCAL_BRANCH="refs/heads/first")
        self.versions("1.0.2", "1.0.2")
        self.snapshot()
        self.check("v1.0.1 is published", PRE_COMMIT_TO_REF=other)

    def test_both_versions_must_agree_even_before_release(self):
        self.versions("1.0.1", "1.0.0")
        self.snapshot()
        self.check("__version__")
        self.versions("1.0.1", "1.0.2")
        self.snapshot()
        self.check("__version__")
        self.versions("1.0.2rc1", "1.0.2-rc.1")
        self.snapshot()
        self.check()
        self.versions("1.0.02", "1.0.02")
        self.snapshot()
        self.check("package.json")

    def test_remote_only_tag_is_not_an_unpublished_candidate(self):
        remote = self.root / ".git" / "remote.git"
        self.git("init", "-q", "--bare", str(remote))
        self.git("remote", "add", "origin", str(remote))
        self.git("push", "-q", "origin", "refs/tags/v1.0.0")
        self.git("tag", "-d", "v1.0.0")
        self.write("packages/js/src/cli.mjs", "changed")
        pushed = self.snapshot()
        self.check(
            "git fetch --tags",
            PRE_COMMIT_FROM_REF="HEAD^",
            PRE_COMMIT_TO_REF=pushed,
            PRE_COMMIT_REMOTE_NAME="origin",
        )
        self.write("README.md", "docs after candidate publication")
        self.snapshot()
        self.check(
            "git fetch --tags",
            PRE_COMMIT_FROM_REF=pushed,
            PRE_COMMIT_TO_REF="HEAD",
            PRE_COMMIT_REMOTE_NAME="origin",
        )
        self.versions("1.0.1", "1.0.1")
        self.snapshot()
        self.check(PRE_COMMIT_REMOTE_NAME="origin")


if __name__ == "__main__":
    unittest.main()
