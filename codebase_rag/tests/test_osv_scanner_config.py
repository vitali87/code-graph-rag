"""Every OSV-Scanner suppression must be time-bounded and explained.

An unexpiring entry in ``osv-scanner.toml`` silences an advisory even after
upstream ships a fix, and a deprecated ``ignoreUntil`` key only surfaces as a
warning in CI logs. Checking the config's shape in unit tests keeps every
temporary suppression bounded, unique, and documented.
"""

from __future__ import annotations

import datetime
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OSV_CONFIG = REPO_ROOT / "osv-scanner.toml"


@pytest.mark.skipif(not OSV_CONFIG.exists(), reason="osv-scanner.toml not present")
class TestOsvScannerConfig:
    def test_every_ignored_vuln_is_unique_time_bounded_and_documented(self) -> None:
        config = tomllib.loads(OSV_CONFIG.read_text(encoding="utf-8"))
        entries = config.get("IgnoredVulns", [])
        assert isinstance(entries, list)

        seen_ids: set[str] = set()
        for entry in entries:
            assert isinstance(entry, dict)
            vuln_id = entry.get("id")
            assert isinstance(vuln_id, str), (
                f"IgnoredVulns entry must declare a string id: {entry!r}"
            )
            assert vuln_id.strip(), (
                f"IgnoredVulns entry must declare a non-empty id: {entry!r}"
            )
            assert vuln_id not in seen_ids, (
                f"duplicate IgnoredVulns id {vuln_id!r} in {OSV_CONFIG.name}"
            )
            seen_ids.add(vuln_id)

            assert "ignoreUntil" not in entry, (
                f"{vuln_id} uses deprecated ignoreUntil; use effectiveUntil"
            )
            effective_until = entry.get("effectiveUntil")
            assert isinstance(effective_until, datetime.date), (
                f"{vuln_id} must set an explicit TOML date effectiveUntil"
            )
            reason = entry.get("reason")
            assert isinstance(reason, str), (
                f"{vuln_id} must explain why it is ignored in a string reason"
            )
            assert reason.strip(), (
                f"{vuln_id} must explain why it is ignored in a non-empty reason"
            )

    def test_every_package_override_is_time_bounded_and_documented(self) -> None:
        config = tomllib.loads(OSV_CONFIG.read_text(encoding="utf-8"))
        overrides = config.get("PackageOverrides", [])
        assert isinstance(overrides, list)

        for entry in overrides:
            assert isinstance(entry, dict)
            effective_until = entry.get("effectiveUntil")
            assert isinstance(effective_until, datetime.date), (
                f"PackageOverrides entry must set effectiveUntil: {entry!r}"
            )
            reason = entry.get("reason")
            assert isinstance(reason, str), (
                f"PackageOverrides entry must set a string reason: {entry!r}"
            )
            assert reason.strip(), (
                f"PackageOverrides entry must set a non-empty reason: {entry!r}"
            )
