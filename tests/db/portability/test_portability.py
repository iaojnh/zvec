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
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from report import write_report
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
