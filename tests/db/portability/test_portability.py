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

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exchange import collect, inherited_jobs
from report import diagnostics, write_report
from run import (
    PHASES,
    RUNNERS,
    execute,
    identity,
    main,
    pack,
    passed_cases,
    plan,
    read_result,
    restore,
    reused_cases,
    unpack,
)


def job(host, created, completed, conclusion="success"):
    return json.dumps(
        {
            "name": f"Portability ({host})",
            "conclusion": conclusion,
            "created_at": created,
            "completed_at": completed,
            "runner_name": "" if conclusion == "cancelled" else "runner",
        }
    )


def partial_report():
    rows = []
    for case in plan():
        row = {**case._asdict(), "phases": [], "status": "MISSING"}
        rows.append(row)
        if "macos-arm64" in (case.source, case.target):
            continue
        row["status"] = "PASS"
        for phase in PHASES:
            p = identity(case, phase, "rev")
            p.update(status="PASS", attempt=1, commands=[])
            if row["phases"]:
                prev = row["phases"][-1]
                data = json.dumps(prev, indent=2)
                if prev["host"] == "windows-x64":
                    data = data.replace("\n", "\r\n")
                p["input_sha256"] = hashlib.sha256(data.encode()).hexdigest()
            for mode in case.commands(phase):
                score = {"correct": 60, "total": 60}
                p["commands"].append(
                    {
                        "mode": mode,
                        "exit": 0,
                        "steps": ["close"],
                        "unchanged": True,
                        "query": score,
                        "filtered-query": score,
                    }
                )
            row["phases"].append(p)
    return {
        "scope": "Cross-platform",
        "run_id": os.environ["GITHUB_RUN_ID"],
        "revision": "rev",
        "attempt": 1,
        "cases": rows,
    }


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

    @patch.dict(os.environ, GITHUB_RUN_ID="54")
    def test_reject_wrong_checkpoint_and_broken_chain(self):
        report = partial_report()
        for inputs in (("55", 1, "rev"), ("54", 2, "rev"), ("54", 1, "other")):
            with self.assertRaises(ValueError):  # noqa: PT027
                passed_cases(report, *inputs)
        row = next(r for r in report["cases"] if r["status"] == "PASS")
        row["phases"][-1]["input_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "inconsistent"):  # noqa: PT027
            passed_cases(report, "54", 1, "rev")

    @patch.dict(
        os.environ,
        GITHUB_REPOSITORY="org/repo",
        GITHUB_RUN_ID="54",
        GITHUB_RUN_ATTEMPT="2",
        GITHUB_STEP_SUMMARY="",
        PORTABILITY_BASELINE="",
    )
    @patch("exchange.gh")
    @patch("run.execute")
    def test_only_unfinished_cases_after_missing_mac(self, execute_mock, gh):
        def download(name, directory, *, run_id):
            assert name == "a1-index-portability-report"
            assert run_id == "54"
            directory.mkdir()
            (directory / "report.json").write_text(
                json.dumps(partial_report()), encoding="utf-8"
            )

        gh.side_effect = [
            set(),
            {"a1-index-portability-report"},
            {"completed"},
        ]
        with (
            patch("exchange.tested_revision", return_value="rev"),
            patch("exchange.download", download),
            self.assertRaisesRegex(SystemExit, "macOS"),  # noqa: PT027
        ):
            collect("resume", "linux-x64", self.root, 120)
        assert len(reused_cases(self.root)) == 8
        with (
            patch("run.tested_revision", return_value="rev"),
            patch("sys.argv", ["run.py", "report", "--root", str(self.root)]),
        ):
            assert main() == 1
        result = json.loads((self.root / "report.json").read_text(encoding="utf-8"))
        assert result["counts"] == {"PASS": 8, "MISSING": 16, "FAIL": 0, "ERROR": 0}
        assert result["reused_passes"] == 8
        assert result["new_passes"] == 0
        for host in RUNNERS:
            for phase in PHASES:
                with (
                    patch("run.native_host", return_value=host),
                    patch(
                        "sys.argv",
                        ["run.py", phase, "--root", str(self.root), "--host", host],
                    ),
                ):
                    assert main() == 0
        for phase in ("cross", "return"):
            selected = [
                c.args[2] for c in execute_mock.call_args_list if c.args[3] == phase
            ]
            assert len(selected) == 16
            assert set(selected) == {
                c for c in plan() if "macos-arm64" in (c.source, c.target)
            }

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
            {job("macos-arm64", 1, 2, "cancelled")},
            set(),
            set(),
        ]
        with patch("exchange.sys.stdout"):
            collect("generate", "linux-x64", self.root, 120)
            collect("return", "linux-x64", self.root, 0)
        assert (self.root / "data-generate-windows-x64").is_dir()
        assert not (self.root / "data-generate-macos-arm64").exists()
        assert "no runner assigned" in (
            self.root / "missing-generate-macos-arm64.txt"
        ).read_text(encoding="utf-8")
        sleep.assert_not_called()

    @patch("exchange.gh")
    def test_retained_job_can_skip_multiple_attempts(self, gh):
        gh.side_effect = [
            {job("windows-x64", 5, 2), job("macos-arm64", 5, 6)},
            {job("windows-x64", 3, 2)},
            {job("windows-x64", 1, 2)},
        ]
        assert inherited_jobs("api", 3) == {"windows-x64": 1}

    @patch.dict(
        os.environ,
        GITHUB_REPOSITORY="org/repo",
        GITHUB_RUN_ID="54",
        GITHUB_RUN_ATTEMPT="2",
    )
    @patch("exchange.time.sleep")
    @patch("exchange.gh")
    def test_resume_and_terminal_missing_artifact(self, gh, sleep):
        mac = job("macos-arm64", 3, 2)
        win = job("windows-x64", 3, 4)
        gh.side_effect = [
            {mac},
            {job("macos-arm64", 1, 2)},
            {"a1-data-generate-linux-x64", "a1-data-cross-linux-x64"},
            set(),
            set(),
            {"a1-data-cross-macos-arm64", "a1-data-cross-windows-x64"},
            set(),
            {win},
            set(),
            {win},
        ]
        with patch("exchange.sys.stdout"):
            collect("resume", "linux-x64", self.root, 120)
            collect("cross", "linux-x64", self.root, 120)
        assert (self.root / "prior/data-generate-linux-x64").is_dir()
        assert (self.root / "prior/data-cross-linux-x64").is_dir()
        assert (self.root / "data-cross-macos-arm64").is_dir()
        assert not (self.root / "data-cross-windows-x64").exists()
        sleep.assert_called_once()

    @patch.dict(os.environ, GITHUB_RUN_ID="54", GITHUB_RUN_ATTEMPT="1")
    @patch("run.invoke")
    def test_retry_requires_exact_input_chain(self, invoke):
        def probe(_probe, _case, mode, db, result):
            db.mkdir(exist_ok=True)
            (db / "part").write_text(mode, encoding="utf-8")
            score = {"total": 60, "correct": 60}
            result["commands"].append(
                {
                    "mode": mode,
                    "exit": 0,
                    "steps": ["close"],
                    "unchanged": True,
                    "query": score,
                    "filtered-query": score,
                }
            )

        invoke.side_effect = probe
        case = self.case
        prior = self.root / "prior"
        for phase in PHASES:
            execute(prior, None, case, phase, "rev")
        sources = {case.source: 1}
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        assert not restore(self.root, case, "generate", "other", sources)
        with patch.dict(os.environ, GITHUB_RUN_ID="55"):
            assert not restore(self.root, case, "generate", "rev", sources)
        assert restore(self.root, case, "generate", "rev", sources)
        assert not restore(self.root, case, "cross", "rev", {case.target: 1})
        assert restore(self.root, case, "cross", "rev", sources)
        execute(self.root, None, case, "return", "rev")
        results = [read_result(self.root, case, phase, "rev") for phase in PHASES]
        assert [p["attempt"] for p in results] == [1, 1, 2]
        assert all(p["status"] == "PASS" for p in results)
        case.path(self.root, "generate").with_suffix(".json").write_text(
            "{}", encoding="utf-8"
        )
        assert read_result(self.root, case, "cross", "rev")["status"] == "ERROR"
        assert not restore(self.root, case, "cross", "rev", sources)
        case.path(prior, "generate").with_suffix(".tar.gz").write_bytes(b"broken")
        with patch("run.sys.stderr"):
            assert not restore(self.root, case, "generate", "rev", sources)

    @patch.dict(os.environ, GITHUB_SHA="rev")
    def test_missing_native_work_is_retryable(self):
        with (
            patch("run.native_host", return_value="windows-x64"),
            patch(
                "sys.argv",
                ["run.py", "verify", "--host", "windows-x64", "--root", str(self.root)],
            ),
            patch("run.sys.stderr"),
        ):
            assert main() == 1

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
