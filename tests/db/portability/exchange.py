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

"""Collect peer artifacts while the three native jobs are still running."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from run import (
    PHASES,
    RUNNERS,
    native_host,
    passed_cases,
    plan,
    retained,
    reused_cases,
    tested_revision,
)


def gh(*args):
    result = subprocess.run(
        ["gh", *args], check=True, stdout=subprocess.PIPE, text=True, timeout=60
    )
    return set(result.stdout.splitlines())


def completed_jobs(api, attempt):
    rows = gh(
        "api",
        f"{api}/attempts/{attempt}/jobs",
        "--jq",
        '.jobs[] | select(.status == "completed") | {name, conclusion, '
        "created_at, completed_at, runner_name} | @json",
    )
    jobs = {job["name"]: job for job in map(json.loads, rows)}
    return {
        host: jobs[f"Portability ({host})"]
        for host in RUNNERS
        if f"Portability ({host})" in jobs
    }


def inherited_jobs(api, attempt):
    # Actions copies successful jobs into the new attempt with a new job ID
    # and creation time, but retains the original execution timestamps.
    inherited = {
        host: job["completed_at"]
        for host, job in completed_jobs(api, attempt).items()
        if job["conclusion"] == "success" and job["completed_at"] < job["created_at"]
    }
    sources = {}
    for number in range(attempt - 1, 0, -1):
        if not inherited:
            break
        for host, job in completed_jobs(api, number).items():
            if (
                host in inherited
                and job["conclusion"] == "success"
                and job["created_at"] <= job["completed_at"] == inherited[host]
            ):
                sources[host] = number
                del inherited[host]
    if inherited:
        raise ValueError(
            f"Cannot identify original jobs for {inherited}. Re-run all jobs."
        )
    return sources


def artifacts(api):
    return gh(
        "api",
        f"{api}/artifacts?per_page=100",
        "--paginate",
        "--jq",
        ".artifacts[] | select(.expired == false) | .name",
    )


def download(name, directory, *, run_id=None):
    # Keep interrupted downloads invisible to the result reader.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        gh(
            "run",
            "download",
            run_id or os.environ["GITHUB_RUN_ID"],
            "--repo",
            os.environ["GITHUB_REPOSITORY"],
            "--name",
            name,
            "--dir",
            temp,
        )
        Path(temp).rename(directory)
    sys.stdout.write(f"Received {name}\n")


def checkpoints(root, attempt, available):
    current = os.environ["GITHUB_RUN_ID"]
    revision = tested_revision()
    reports = []
    baseline = os.environ.get("PORTABILITY_BASELINE")
    if baseline:
        match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", baseline)
        if not match:
            raise ValueError("Expected a baseline run_id/attempt")
        run_id, number = match.groups()
        api = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}/attempts/{number}"
        if gh(
            "api",
            api,
            "--jq",
            'select(.status == "completed" and .head_repository.id == .repository.id and .path == ".github/workflows/10-index-portability.yml") | .head_sha',
        ) != {revision}:
            raise ValueError(
                "Baseline must use the same repository, workflow and tested commit"
            )
        reports.append((run_id, int(number)))
    for number in range(attempt - 1, 0, -1):
        if f"a{number}-index-portability-report" in available:
            reports.append((current, number))
            break
    passed = {}
    for run_id, number in reports:
        directory = root / f"report-{run_id}-{number}"
        download(f"a{number}-index-portability-report", directory, run_id=run_id)
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        passed.update(passed_cases(report, run_id, number, revision))
    (root / "reused.json").write_text(
        json.dumps(list(passed.values())), encoding="utf-8"
    )
    pending = [case for case in plan() if case not in passed]
    sys.stdout.write(
        f"Reusing {len(passed)} completed round trips, {len(pending)} pending\n"
    )
    return pending


def wait_for_mac(api, attempt, root):
    # When every outstanding route needs a Mac, don't compile two probes
    # just to discover that macOS never acquired a runner.
    deadline = time.monotonic() + 5400
    while time.monotonic() < deadline:
        state = gh(
            "api",
            f"{api}/attempts/{attempt}/jobs",
            "--jq",
            '.jobs[] | select(.name == "Portability (macos-arm64)") | if (.runner_name // "") != "" then "assigned" else .status end',
        )
        if "assigned" in state:
            return
        if "completed" in state:
            break
        time.sleep(30)
    reason = "macOS runner unavailable. No remaining round trip can run."
    (root / "blocked.txt").write_text(reason, encoding="utf-8")
    raise SystemExit(reason)


def resume(api, attempt, host, root):
    root.mkdir(parents=True, exist_ok=True)
    sources = inherited_jobs(api, attempt) if attempt > 1 else {}
    available = artifacts(api) if attempt > 1 else set()
    pending = checkpoints(root, attempt, available)
    if (
        host != "macos-arm64"
        and "macos-arm64" not in sources
        and pending
        and all("macos-arm64" in (case.source, case.target) for case in pending)
    ):
        wait_for_mac(api, attempt, root)
    if not sources:
        return
    sys.stdout.write(f"Retaining completed jobs from attempts {sources}\n")
    (root / "resume.json").write_text(json.dumps(sources), encoding="utf-8")
    # A retained peer has already consumed this host's original data and
    # changes. Preserve those exact inputs, even when this host failed later.
    for phase in ("generate", "cross"):
        directory = f"data-{phase}-{host}"
        for number in range(attempt - 1, 0, -1):
            name = f"a{number}-{directory}"
            if name in available:
                download(name, root / "prior" / directory)
                break


def collect(phase, host, root, timeout):
    api = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    if phase == "resume":
        resume(api, attempt, host, root)
        return
    sources = retained(root)
    reused = reused_cases(root)
    # Linux also needs receipts for routes between the other two platforms.
    pending = {
        case.owner(phase)
        for case in plan()
        if case not in reused
        and (host == "linux-x64" or host in (case.source, case.target))
    } - {host}
    deadline = time.monotonic() + timeout
    finished = set()
    root.mkdir(parents=True, exist_ok=True)
    while pending:
        try:
            available = artifacts(api)
            missing = set()
            for peer in sorted(pending):
                directory = f"data-{phase}-{peer}"
                name = f"a{sources.get(peer, attempt)}-{directory}"
                if name not in available:
                    missing.add(peer)
                    continue
                try:
                    download(name, root / directory)
                except subprocess.SubprocessError as error:
                    sys.stderr.write(
                        f"Retrying {name} after download failure: {error}\n"
                    )
                    continue
                pending.remove(peer)

            if missing:
                stopped = completed_jobs(api, attempt)
                for peer in sorted(missing):
                    job = stopped.get(peer)
                    if not job:
                        continue
                    # Allow one extra listing for just-published artifacts.
                    if (
                        job["conclusion"] == "success"
                        and peer not in sources
                        and peer not in finished
                    ):
                        finished.add(peer)
                        continue
                    reason = job["conclusion"]
                    if not job["runner_name"]:
                        reason += " (no runner assigned)"
                    if peer in sources:
                        reason += f" in attempt {sources[peer]}. Artifact unavailable, re-run all jobs"
                    sys.stdout.write(f"::warning::{peer} missing {phase}: {reason}\n")
                    (root / f"missing-{phase}-{peer}.txt").write_text(
                        reason, encoding="utf-8"
                    )
                    pending.remove(peer)
        except subprocess.SubprocessError as error:
            sys.stderr.write(f"Artifact request failed, retrying: {error}\n")

        remaining = deadline - time.monotonic()
        if not pending:
            return
        if remaining <= 0:
            sys.stdout.write(f"::warning::Missing {phase} from {sorted(pending)}\n")
            return
        time.sleep(min(30, remaining))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["resume", *PHASES])
    args = parser.parse_args()
    # The first handoff includes the other jobs' queue and build times.
    collect(
        args.phase,
        native_host(),
        Path("build/portability"),
        5400 if args.phase == "generate" else 900,
    )
