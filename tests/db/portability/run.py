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

"""Run one native portability phase or a same-host round trip."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import mmap
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

from report import write_report

RUNNERS = {
    "linux-x64": "ubuntu-24.04",
    "macos-arm64": "macos-15",
    "windows-x64": "windows-2022",
}
INDEXES = ("flat", "hnsw")
STATES = ("writing", "optimized")
PHASES = ("generate", "cross", "return")
PROBE = "collection_portability" + (".exe" if os.name == "nt" else "")


class Case(NamedTuple):
    source: str
    target: str
    index: str
    state: str

    def owner(self, phase):
        return self.target if phase == "cross" else self.source

    def path(self, root, phase):
        # All targets receive separate copies of the same original snapshot.
        name = self.source if phase == "generate" else f"{self.source}-{self.target}"
        return (
            root
            / f"data-{phase}-{self.owner(phase)}"
            / f"{name}-{self.index}-{self.state}"
        )

    def commands(self, phase):
        create = "create-optimized" if self.state == "optimized" else "create"
        return {
            "generate": [create, "check"],
            "cross": ["check", "mutate", "check-changed"],
            "return": ["check-changed", "append", "check-returned"],
        }[phase]


def plan(local=None):
    pairs = [(local, local)] if local else itertools.permutations(RUNNERS, 2)
    return [
        Case(a, b, index, state)
        for (a, b), index, state in itertools.product(pairs, INDEXES, STATES)
    ]


def native_host():
    arch = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64"}.get(arch, arch)
    system = "macos" if sys.platform == "darwin" else platform.system().lower()
    return f"{system}-{arch}"


def manifest(folder):
    return {
        p.relative_to(folder).as_posix(): (
            None if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest()
        )
        for p in sorted(folder.rglob("*"))
    }


def pack(path, db, result):
    result["files"] = manifest(db)
    with tarfile.open(path.with_suffix(".tar.gz"), "w:gz") as archive:
        archive.add(db, arcname="collection")


def unpack(path, db, previous):
    with tarfile.open(path.with_suffix(".tar.gz")) as archive:
        archive.extractall(db.parent, filter="data")
    if not db.is_dir() or manifest(db) != previous["files"]:
        raise ValueError("File or directory manifest changed during transfer")


def parse_probe(output, command, env):
    for line in output.splitlines():
        token, _, data = line.partition(" ")
        if token == "ZVEC_CPU":
            env["cpu_features"] = data.split()
        elif token == "ZVEC_COMPILER":
            env["compiler"] = data
        elif token == "ZVEC_STEP":
            command["steps"].append(data)
        elif token == "ZVEC_ROWS":
            count, indexed = data.split()
            command["rows"] = int(count)
            command["index_completeness"] = float(indexed)
        elif token == "ZVEC_RECALL":
            correct, total = map(int, data.split())
            command[command["steps"][-1]] = {"correct": correct, "total": total}


def invoke(probe, case, mode, db, result):
    command = {"mode": mode, "steps": []}
    result["commands"].append(command)
    readonly = mode.startswith("check")
    if readonly:
        before = manifest(db)
    start = time.monotonic()
    try:
        process = subprocess.run(
            [probe, mode, db, case.index],
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired as error:
        parse_probe(
            (error.stdout or b"").decode(errors="replace"), command, result["env"]
        )
        raise
    command["elapsed_ms"] = round((time.monotonic() - start) * 1000)
    command["exit"] = process.returncode
    parse_probe(process.stdout, command, result["env"])
    if process.returncode:
        message = process.stderr.strip()[-2000:] or f"Exit {process.returncode}"
        if process.returncode == 1 and "FAIL " in message:
            raise AssertionError(message)
        raise RuntimeError(message)
    if not command["steps"] or command["steps"][-1] != "close":
        raise ValueError("Incomplete probe output")
    if not mode.startswith("create"):
        if not {"rows", "query", "filtered-query"}.issubset(command):
            raise ValueError("Missing row or query measurements")
        if (
            mode == "check"
            and case.state == "optimized"
            and command["index_completeness"] != 1
        ):
            raise AssertionError("Incomplete index on optimized reopen")
    if readonly:
        command["unchanged"] = before == manifest(db)
        if not command["unchanged"]:
            raise AssertionError("Read-only open changed collection files")


def identity(case, phase, revision):
    return {
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "revision": revision,
        "phase": phase,
        "host": case.owner(phase),
        "source": case.source,
        "target": None if phase == "generate" else case.target,
        "index": case.index,
        "state": case.state,
    }


def retained(root):
    path = root / "resume.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def receipt_hash(root, case, phase):
    return hashlib.sha256(
        case.path(root, phase).with_suffix(".json").read_bytes()
    ).hexdigest()


def validate(record, case, phase, expected, attempt):
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError(
            "Wrong run, source, destination, phase, configuration or commit"
        )
    if not 1 <= record["attempt"] <= attempt:
        raise ValueError("Invalid run attempt")
    if record["status"] not in {"PASS", "FAIL", "ERROR", "MISSING"}:
        raise ValueError("Unknown status")
    if record["status"] == "PASS":
        modes = [item["mode"] for item in record["commands"] if item["exit"] == 0]
        if modes != case.commands(phase):
            raise ValueError("Incomplete sequence of successful commands")
        for cmd in record["commands"]:
            if not cmd["steps"] or cmd["steps"][-1] != "close":
                raise ValueError("Incomplete operation log")
            if cmd["mode"].startswith("check") and not cmd["unchanged"]:
                raise ValueError("Missing read-only integrity check")
            if not cmd["mode"].startswith("create"):
                for key in ("query", "filtered-query"):
                    if cmd[key]["total"] != 60 or not 0 <= cmd[key]["correct"] <= 60:
                        raise ValueError("Invalid query measurements")


def tested_revision():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return head if os.environ.get("GITHUB_SHA") else head + " (workspace)"


def case_key(row):
    return Case(*(row[key] for key in Case._fields))


def passed_cases(report, run_id, attempt, revision):
    if (report["scope"], report["run_id"], report["attempt"], report["revision"]) != (
        "Cross-platform",
        run_id,
        attempt,
        revision,
    ):
        raise ValueError(
            "Report does not match the requested run, attempt and tested commit"
        )
    rows = report["cases"]
    if len(rows) != len(plan()) or {case_key(row) for row in rows} != set(plan()):
        raise ValueError("Report does not contain exactly the planned round trips")
    passed = {}
    for row in rows:
        if row["status"] != "PASS":
            continue
        case = case_key(row)
        # A new run can include an explicitly selected baseline. Re-load those
        # cases from their original report, never from an indirect reference.
        if row["phases"][0]["run_id"] != run_id:
            continue
        digest = None
        for phase, record in zip(PHASES, row["phases"], strict=True):
            expected = {**identity(case, phase, revision), "run_id": run_id}
            validate(record, case, phase, expected, attempt)
            if record["status"] != "PASS" or (
                digest and record["input_sha256"] != digest
            ):
                raise ValueError(f"Incomplete or inconsistent round trip: {case}")
            # Reconstruct the exact JSON bytes written by the native runner.
            raw = json.dumps(record, indent=2)
            if record["host"] == "windows-x64":
                raw = raw.replace("\n", "\r\n")
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        passed[case] = {**row, "reused": True}
    return passed


def reused_cases(root):
    path = root / "reused.json"
    if not path.exists():
        return {}
    return {case_key(row): row for row in json.loads(path.read_text(encoding="utf-8"))}


def read_result(root, case, phase, revision, *, inputs=None):
    expected = identity(case, phase, revision)
    path = case.path(root, phase).with_suffix(".json")
    if not path.exists():
        reason = root / f"missing-{phase}-{case.owner(phase)}.txt"
        if not reason.exists():
            reason = root / "blocked.txt"
        detail = reason.read_text(encoding="utf-8") if reason.exists() else "no result"
        return {**expected, "status": "MISSING", "error": f"{path.name} / {detail}"}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        validate(
            record,
            case,
            phase,
            expected,
            int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
        )
        if record["status"] == "PASS" and phase != "generate":
            prev = PHASES[PHASES.index(phase) - 1]
            if record["input_sha256"] != receipt_hash(inputs or root, case, prev):
                raise ValueError("Input receipt mismatch. Start a fresh run.")
        return record
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
        return {**expected, "status": "ERROR", "error": f"{path.name} / {error}"}


def restore(root, case, phase, revision, sources):
    if (
        not sources
        or phase == "return"
        or (phase == "cross" and case.source not in sources)
    ):
        return False
    prior = root / "prior"
    record = read_result(prior, case, phase, revision, inputs=root)
    if record["status"] != "PASS" or record["attempt"] >= int(
        os.environ["GITHUB_RUN_ATTEMPT"]
    ):
        return False
    path = case.path(prior, phase)
    try:
        with tempfile.TemporaryDirectory() as folder:
            unpack(path, Path(folder) / "collection", record)
    except (OSError, tarfile.TarError, ValueError, KeyError, EOFError) as error:
        sys.stderr.write(f"Invalid previous archive {path.name}: {error}\n")
        return False
    dest = case.path(root, phase)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".tar.gz", ".json"):
        shutil.copyfile(path.with_suffix(suffix), dest.with_suffix(suffix))
    sys.stdout.write(f"Reused {phase} {path.name} from attempt {record['attempt']}\n")
    return True


def execute(root, probe, case, phase, revision):
    path = case.path(root, phase)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        **identity(case, phase, revision),
        "attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
        "env": {
            "runner": os.environ.get("RUNNER_NAME", "local"),
            "os": platform.platform(),
            "machine": platform.machine(),
            "page_bytes": mmap.PAGESIZE,
            "mapping_bytes": mmap.ALLOCATIONGRANULARITY,
        },
        "commands": [],
    }
    try:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "collection"
            if phase != "generate":
                prev = PHASES[PHASES.index(phase) - 1]
                previous = read_result(root, case, prev, revision)
                if previous["status"] != "PASS":
                    result.update(status="MISSING", error=f"Blocked by {prev}")
                    return
                result["input_sha256"] = receipt_hash(root, case, prev)
                unpack(case.path(root, prev), db, previous)
            for mode in case.commands(phase):
                invoke(probe, case, mode, db, result)
            if phase != "return":
                pack(path, db, result)
        result["status"] = "PASS"
    except AssertionError as error:
        result.update(status="FAIL", error=str(error))
    except Exception as error:
        # Keep running the other cases if this archive or process fails.
        result.update(status="ERROR", error=f"{type(error).__name__} / {error}")
    finally:
        path.with_suffix(".json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        sys.stdout.write(
            f"{phase} {path.name} {result['status']} {result.get('error', '')}\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["plan", *PHASES, "verify", "report", "local"]
    )
    parser.add_argument("--root", type=Path, default=Path("build/portability"))
    parser.add_argument("--probe", type=Path, default=Path("build/bin") / PROBE)
    parser.add_argument("--host", choices=RUNNERS)
    args = parser.parse_args()
    if args.action == "plan":
        matrix = [{"host": k, "os": v} for k, v in RUNNERS.items()]
        sys.stdout.write(json.dumps({"include": matrix}) + "\n")
        return 0

    revision = tested_revision()
    local = args.action == "local"
    host = native_host()
    if args.action in (*PHASES, "verify") and host != args.host:
        parser.error(f"Expected --host {host} for native execution")
    reused = {} if local else reused_cases(args.root)
    cases = [c for c in plan(host if local else None) if c not in reused]
    sources = retained(args.root) if not local else {}
    if args.action == "verify":
        # Keep incomplete native work eligible for GitHub's failed-job rerun.
        incomplete = {
            case.path(args.root, phase).name
            for phase in PHASES
            for case in cases
            if case.owner(phase) == host
            and read_result(args.root, case, phase, revision)["status"] != "PASS"
        }
        if incomplete:
            sys.stderr.write(
                f"::error::Incomplete native work on {host}: {sorted(incomplete)}\n"
            )
            return 1
        return 0
    phases = PHASES if local else [args.action] if args.action in PHASES else []
    for phase in phases:
        # Generation is shared by all destinations of a given source.
        tasks = {c.path(args.root, phase): c for c in cases if c.owner(phase) == host}
        if not tasks:
            sys.stdout.write(f"No pending {phase} tasks for {host}\n")
        for case in tasks.values():
            if not restore(args.root, case, phase, revision, sources):
                execute(args.root, args.probe.resolve(), case, phase, revision)
    if local or args.action == "report":
        rows = [
            reused[case]
            if case in reused
            else {
                **case._asdict(),
                "phases": [read_result(args.root, case, p, revision) for p in PHASES],
            }
            for case in plan(host if local else None)
        ]
        return write_report(args.root, rows, revision, list(RUNNERS), local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
