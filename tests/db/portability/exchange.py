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
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from run import PHASES, RUNNERS, native_host


def gh(*args):
    result = subprocess.run(
        ["gh", *args], check=True, stdout=subprocess.PIPE, text=True, timeout=60
    )
    return set(result.stdout.splitlines())


def collect(phase, host, root, timeout):
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    api = f"repos/{repo}/actions/runs/{run}"
    pending = set(RUNNERS) - {host}
    deadline = time.monotonic() + timeout
    root.mkdir(parents=True, exist_ok=True)
    while pending:
        try:
            available = gh(
                "api",
                f"{api}/artifacts?per_page=100",
                "--paginate",
                "--jq",
                ".artifacts[] | select(.expired == false) | .name",
            )
            for peer in sorted(pending):
                directory = f"data-{phase}-{peer}"
                name = f"a{attempt}-{directory}"
                if name not in available:
                    continue
                # Keep interrupted downloads invisible to the result reader.
                try:
                    with tempfile.TemporaryDirectory(dir=root) as temp:
                        gh(
                            "run",
                            "download",
                            run,
                            "--repo",
                            repo,
                            "--name",
                            name,
                            "--dir",
                            temp,
                        )
                        Path(temp).rename(root / directory)
                except subprocess.SubprocessError as error:
                    sys.stderr.write(
                        f"Retrying {name} after download failure: {error}\n"
                    )
                    continue
                pending.remove(peer)
                sys.stdout.write(f"Received {name}\n")
            if not pending:
                return

            # A cancelled or failed peer cannot publish further artifacts.
            # A successful peer may just have finished uploading. Poll again.
            stopped = gh(
                "api",
                f"{api}/attempts/{attempt}/jobs",
                "--jq",
                '.jobs[] | select(.status == "completed" and .conclusion != "success") | .name',
            )
            for peer in sorted(pending):
                if (
                    f"Portability ({peer})" in stopped
                    and f"a{attempt}-data-{phase}-{peer}" not in available
                ):
                    sys.stdout.write(
                        f"::warning::{peer} stopped before {phase} handoff\n"
                    )
                    pending.remove(peer)
        except subprocess.SubprocessError as error:
            sys.stderr.write(f"Artifact request failed, retrying: {error}\n")

        remaining = deadline - time.monotonic()
        if not pending:
            return
        if remaining <= 0:
            # The following phase records missing inputs for the affected pairs.
            sys.stdout.write(f"::warning::Missing {phase} from {sorted(pending)}\n")
            return
        time.sleep(min(30, remaining))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    # The first handoff includes the other jobs' queue and build times.
    collect(
        args.phase,
        native_host(),
        Path("build/portability"),
        5400 if args.phase == "generate" else 900,
    )
