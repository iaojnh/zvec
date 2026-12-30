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
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from run import PHASES, RUNNERS, native_host, retained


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


def download(name, directory):
    # Keep interrupted downloads invisible to the result reader.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        gh(
            "run",
            "download",
            os.environ["GITHUB_RUN_ID"],
            "--repo",
            os.environ["GITHUB_REPOSITORY"],
            "--name",
            name,
            "--dir",
            temp,
        )
        Path(temp).rename(directory)
    sys.stdout.write(f"Received {name}\n")


def resume(api, attempt, host, root):
    sources = inherited_jobs(api, attempt)
    if not sources:
        return
    sys.stdout.write(f"Retaining completed jobs from attempts {sources}\n")
    root.mkdir(parents=True, exist_ok=True)
    (root / "resume.json").write_text(json.dumps(sources), encoding="utf-8")
    # A retained peer has already consumed this host's original data and
    # changes. Preserve those exact inputs, even when this host failed later.
    available = artifacts(api)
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
    pending = set(RUNNERS) - {host}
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
