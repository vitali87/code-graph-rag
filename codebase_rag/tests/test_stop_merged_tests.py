"""Run the base workflow's cleanup code with a fake GitHub API."""

import runpy
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github/workflows/stop-merged-tests.yml"
)
FILES = ["ci", "build-binaries", "docker-publish", "rust-wheels"]


class TestMergedTests(unittest.TestCase):
    def setUp(self) -> None:
        body = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("push:\n    branches: [main]", body)
        self.assertNotIn("checkout", body)
        self.assertNotIn("pull_request_target:", body)
        script = textwrap.dedent(body.split("        run: |\n", 1)[1])
        self.assertNotIn("${{", script)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cleanup.py"
            path.write_text(script, encoding="utf-8")
            self.run_merge = runpy.run_path(str(path))["merged_tests"]
        self.pr = {
            "number": 7,
            "head": {"ref": "work", "repo": {"id": 1, "owner": {"login": "dev"}}},
            "base": {"ref": "main"},
            "created_at": "10:00",
            "merged_at": "12:00",
            "node_id": "PR_7",
        }
        self.run_info = {
            "event": "pull_request",
            "path": ".github/workflows/ci.yml",
            "created_at": "11:00",
            "head_branch": "work",
            "head_repository": {"id": 1},
            "pull_requests": [],
            "id": 42,
            "run_attempt": 1,
            "status": "queued",
        }

    def calls(
        self, *, shared: bool = False, final: str = "completed", retry: int = 1
    ) -> list[str]:
        posts: list[str] = []

        def api(path: str, method: str = "GET", **params: object) -> object:
            if method == "POST":
                posts.append(path)
                return None
            if path.startswith("commits/"):
                return [self.pr]
            if path == "pulls":
                return [{"number": 9}] if shared else []
            if path == "actions/runs":
                self.assertEqual(params["event"], "pull_request")
                return {"workflow_runs": [self.run_info]}
            self.assertEqual(path, "actions/runs/42")
            if posts:
                return self.run_info | {"status": final, "run_attempt": retry}
            return self.run_info

        with (
            patch.dict(
                self.run_merge.__globals__,
                {
                    "api": api,
                    "merge_oid": lambda node: "merged" if node == "PR_7" else "other",
                },
            ),
            patch("time.sleep"),
        ):
            self.run_merge("merged")
        return posts

    def test_only_pr_tests_after_merge(self) -> None:
        for name in FILES:
            for status in ("queued", "in_progress"):
                self.run_info.update(
                    path=f".github/workflows/{name}.yml", status=status
                )
                self.assertEqual(self.calls(), ["actions/runs/42/cancel"])
        for name in (
            "codeql",
            "cflite_pr",
            "sonarcloud",
            "osv-scanner",
            "publish",
            "release",
            "unknown",
        ):
            self.run_info.update(path=f".github/workflows/{name}.yml")
            self.assertEqual(self.calls(), [])

    def test_protect_unrelated_commits_and_runs(self) -> None:
        self.assertEqual(self.calls(shared=True), [])
        for field, value in (
            ("event", "push"),
            ("event", "schedule"),
            ("event", "release"),
            ("head_branch", "other"),
            ("head_repository", {"id": 2}),
            ("created_at", "09:00"),
            ("created_at", "13:00"),
            ("pull_requests", [{"number": 8}]),
            ("status", "completed"),
        ):
            with patch.dict(self.run_info, {field: value}):
                self.assertEqual(self.calls(), [])
        for field, value in (
            ("merged_at", None),
            ("node_id", "PR_other"),
            ("base", {"ref": "other"}),
        ):
            with patch.dict(self.pr, {field: value}):
                self.assertEqual(self.calls(), [])

    def test_force_cancel_only_the_same_unfinished_attempt(self) -> None:
        self.assertEqual(
            self.calls(final="queued"),
            ["actions/runs/42/cancel", "actions/runs/42/force-cancel"],
        )
        self.assertEqual(
            self.calls(final="queued", retry=2), ["actions/runs/42/cancel"]
        )
