# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise failure handling without building or impersonating native runners."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exchange import collect
from report import diagnostics, write_report
from run import PHASES, RUNNERS, identity, pack, plan, read_result, unpack


class PortabilityTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.case = plan()[0]

    def test_plan(self):
        cases = plan()
        assert len(set(cases)) == len(cases) == 24
        assert all(c.source != c.target for c in cases)
        assert len({c.path(self.root, "generate") for c in cases}) == 12
        for phase in ("cross", "return"):
            assert len({c.path(self.root, phase) for c in cases}) == 24
        assert not set(plan("macos-arm64")).intersection(cases)

    @patch.dict(
        os.environ,
        GITHUB_REPOSITORY="org/repo",
        GITHUB_RUN_ID="54",
        GITHUB_RUN_ATTEMPT="2",
    )
    @patch("exchange.time.sleep")
    @patch("exchange.gh")
    def test_only_current_attempt_and_retry_partial_download(self, gh, sleep):
        mac = "a2-data-cross-macos-arm64"
        win = "a2-data-cross-windows-x64"
        offers = iter([{mac, win.replace("a2-", "a1-")}, {mac, win}])
        downloads = []

        def request(*args):
            if args[0] == "api":
                if "/artifacts" in args[1]:
                    return next(offers)
                return set()
            assert args[:5] == ("run", "download", "54", "--repo", "org/repo")
            downloads.append(args[6])
            dest = Path(args[-1])
            (dest / "receipt").write_text(args[6], encoding="utf-8")
            if len(downloads) == 1:
                raise subprocess.TimeoutExpired("gh", 60)
            return set()

        gh.side_effect = request
        with patch("exchange.sys.stderr"):
            collect("cross", "linux-x64", self.root, 120)
        assert downloads == [mac, mac, win]
        sleep.assert_called_once()
        assert sorted(p.name for p in self.root.iterdir()) == [mac[3:], win[3:]]

    @patch.dict(
        os.environ,
        GITHUB_REPOSITORY="org/repo",
        GITHUB_RUN_ID="54",
        GITHUB_RUN_ATTEMPT="1",
    )
    @patch("exchange.time.sleep")
    @patch("exchange.gh")
    def test_cancelled_peer_and_deadline(self, gh, sleep):
        gh.side_effect = [
            {"a1-data-generate-windows-x64"},
            set(),
            {"Portability (macos-arm64)"},
            set(),
            set(),
        ]
        with patch("exchange.sys.stdout"):
            collect("generate", "linux-x64", self.root, 120)
            collect("return", "linux-x64", self.root, 0)
        assert (self.root / "data-generate-windows-x64").is_dir()
        assert not (self.root / "data-generate-macos-arm64").exists()
        sleep.assert_not_called()

    def test_archive_integrity(self):
        db = self.root / "original"
        db.mkdir()
        (db / "empty").mkdir()
        (db / "part").write_bytes(b"")
        record = {}
        path = self.root / "transfer"
        pack(path, db, record)
        dest = self.root / "new" / "collection"
        unpack(path, dest, record)
        assert (dest / "empty").is_dir()
        assert (dest / "part").read_bytes() == b""
        record["files"]["part"] = "wrong"
        with self.assertRaisesRegex(ValueError, "manifest"):  # noqa: PT027
            unpack(path, dest, record)

    def test_incomplete_and_wrong_results(self):
        path = self.case.path(self.root, "cross").with_suffix(".json")
        path.parent.mkdir()
        record = identity(self.case, "cross", "revision")
        record.update(status="PASS", commands=[])
        path.write_text(json.dumps(record), encoding="utf-8")
        for rev in ("revision", "another"):
            assert read_result(self.root, self.case, "cross", rev)["status"] == "ERROR"
        path.write_text("{", encoding="utf-8")
        assert (
            read_result(self.root, self.case, "cross", "revision")["status"] == "ERROR"
        )

    def test_blocked_case_keeps_runner_measurements(self):
        env = {
            "os": "Windows",
            "runner": "runner-1",
            "page_bytes": 4096,
            "mapping_bytes": 65536,
        }
        phase = identity(self.case, "cross", "revision")
        checked = {
            **phase,
            "status": "PASS",
            "env": {**env, "compiler": "MSVC", "cpu_features": ["AVX2"]},
        }
        blocked = {**phase, "status": "MISSING", "env": env}
        lines = []
        diagnostics(
            lines, [{**self.case._asdict(), "phases": [p]} for p in (checked, blocked)]
        )
        assert "runner-1 | Windows | MSVC | AVX2" in "\n".join(lines)

    @patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""})
    def test_partial_failure_cannot_pass(self):
        phases = [read_result(self.root, self.case, p, "revision") for p in PHASES]
        row = {**self.case._asdict(), "phases": phases}
        assert write_report(self.root, [row], "revision", list(RUNNERS), False) == 1
        assert row["status"] == "MISSING"
        phases[0].update(status="PASS")
        phases[1].update(
            status="FAIL",
            commands=[{"mode": "mutate", "steps": ["update"]}],
            error="unexpected value",
        )
        assert write_report(self.root, [row], "revision", list(RUNNERS), False) == 1
        assert row["status"] == "FAIL"
        report = (self.root / "report.md").read_text(encoding="utf-8")
        assert "mutate | update | unexpected value" in report
