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

"""Render portable Markdown and a machine-readable report from phase receipts."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

STATUS = ("PASS", "FAIL", "ERROR", "MISSING")
LABELS = {"PASS": "✅", "FAIL": "❌", "ERROR": "⚠️", "MISSING": "—"}


def table(lines, header, body):
    def row(cells):
        values = (str(cell).replace("|", "&#124;").replace("\n", " ") for cell in cells)
        return "| " + " | ".join(values) + " |"

    lines.extend([row(header), row(["---"] * len(header))])
    lines.extend(row(cells) for cells in body)
    lines.append("")


def failed_phase(case):
    return next((p for p in case["phases"] if p["status"] != "PASS"), None)


def matrix(lines, cases, platforms):
    for index in ("flat", "hnsw"):
        lines.extend([f"### {index.upper()} · passed / planned", ""])
        body = []
        for a in platforms:
            row = [a]
            for b in platforms:
                subset = [
                    c["status"]
                    for c in cases
                    if (c["source"], c["target"], c["index"]) == (a, b, index)
                ]
                if not subset:
                    row.append("—" if a == b else "Not run")
                    continue
                status = next(
                    (s for s in ("FAIL", "ERROR", "MISSING") if s in subset), "PASS"
                )
                row.append(f"{LABELS[status]} {subset.count('PASS')}/{len(subset)}")
            body.append(row)
        table(lines, ["Created on ↓ / modified on →", *platforms], body)


def recall(commands, key):
    values = [c[key]["correct"] / c[key]["total"] for c in commands if key in c]
    return f"{min(values):.1%}" if values else "—"


def details(case):
    stages = case["phases"]
    commands = [cmd for p in stages for cmd in p.get("commands", [])]
    checks = [
        cmd for cmd in commands if cmd["mode"].startswith("check") and "rows" in cmd
    ]
    rows = " → ".join(str(c["rows"]) for c in checks)
    indexed = " → ".join(f"{c['index_completeness']:.1%}" for c in checks)
    return [
        case["source"],
        case["target"],
        case["index"].upper(),
        case["state"],
        stages[0].get("run_id", "—"),
        *(
            LABELS[p["status"]] + (f" a{p['attempt']}" if "attempt" in p else "")
            for p in stages
        ),
        rows or "—",
        indexed or "—",
        recall(commands, "query"),
        recall(commands, "filtered-query"),
        "PASS (reused)"
        if case.get("reused") and case["status"] == "PASS"
        else case["status"],
    ]


def diagnostics(lines, cases):
    failures = []
    environments = {}
    for case in cases:
        for phase in case["phases"]:
            if "env" in phase:
                # Blocked cases have no probe output. Keep the environment
                # captured by an executed case on this same runner.
                key = (
                    phase["host"],
                    phase["phase"],
                    phase.get("run_id", "—"),
                    phase.get("attempt", 1),
                )
                if key not in environments or "compiler" in phase["env"]:
                    environments[key] = phase["env"]
        failure = failed_phase(case)
        if not failure:
            continue
        commands = failure.get("commands", [])
        last = commands[-1] if commands else {}
        steps = last.get("steps", [])
        failures.append(
            [
                f"{case['source']} → {case['target']}",
                f"{case['index']} / {case['state']}",
                failure["status"],
                failure["phase"],
                last.get("mode", "—"),
                steps[-1] if steps else "—",
                failure.get("error", "")[-300:].replace("<", "&lt;"),
            ]
        )
    if failures:
        lines.extend(["## First unsuccessful step per case", ""])
        table(
            lines,
            ["Route", "Case", "Status", "Phase", "Command", "Step", "Reason"],
            failures,
        )

    lines.extend(
        [
            "## Runner environments",
            "",
            "CPU features show which instructions the runner supports. The active kernel can vary by query.",
            "",
        ]
    )
    table(
        lines,
        [
            "Host",
            "Phase",
            "Run",
            "Attempt",
            "Runner",
            "OS",
            "Compiler",
            "CPU features",
            "Page (B)",
            "Mapping (B)",
        ],
        (
            [
                host,
                phase,
                run_id,
                attempt,
                env.get("runner", "—"),
                env["os"],
                env.get("compiler", "—"),
                ", ".join(env.get("cpu_features", [])) or "—",
                env["page_bytes"],
                env["mapping_bytes"],
            ]
            for (host, phase, run_id, attempt), env in environments.items()
        ),
    )


def write_report(root, cases, revision, platforms, local):
    for case in cases:
        failure = failed_phase(case)
        case["status"] = failure["status"] if failure else "PASS"
    counts = Counter(c["status"] for c in cases)
    reused = sum(1 for c in cases if c.get("reused") and c["status"] == "PASS")
    ok = bool(cases) and counts["PASS"] == len(cases)
    scope = "Local loopback" if local else "Cross-platform"
    verdict = "FAILED" if counts["FAIL"] or counts["ERROR"] else "INCOMPLETE"
    lines = [
        f"# Zvec index portability · {scope}",
        "",
        f"**{'PASS' if ok else verdict}** · `{revision}`",
        "",
    ]
    if local:
        lines.extend(
            ["> Local rehearsal only. None of the 24 cross-platform cases ran.", ""]
        )
    else:
        if os.environ.get("GITHUB_SHA", revision) != revision:
            lines.extend([f"Workflow revision `{os.environ['GITHUB_SHA']}`", ""])
        lines.extend(
            [
                f"Run {os.environ.get('GITHUB_RUN_ID', '—')} · attempt {os.environ.get('GITHUB_RUN_ATTEMPT', '1')}. "
                "Each aN identifies the attempt that executed that phase.",
                "",
                f"Reused passes: **{reused}** · scheduled for this attempt: **{len(cases) - reused}** "
                f"· new passes: **{counts['PASS'] - reused}**",
                "",
            ]
        )
    table(lines, ["Planned", *STATUS], [[len(cases), *(counts[s] for s in STATUS)]])
    lines.extend(
        [
            "## Compatibility by index",
            "",
            "128-dimensional FP32 · squared L2 · no quantization · mmap · 1,024 initial rows.",
            "",
            "Each direction covers writing and optimized collections. A pass includes the return to the source.",
            "",
        ]
    )
    matrix(lines, cases, platforms)
    lines.extend(
        [
            "## Detailed results",
            "",
            "✅ Pass · ❌ Failed check · ⚠️ Execution error · — Missing or blocked",
            "",
            "Generate checks the source copy. Cross verifies, inserts, updates, deletes and reopens. "
            "Return verifies the changes, appends a row and reopens.",
            "",
            "Rows and indexed share follow read-only checks in order (source, arrival, changed, returned, final). "
            "Recall@10 shows the lowest measured rate across commands for each query type.",
            "",
            "FLAT requires exact IDs, order and scores. HNSW uses M=16, efConstruction=200, efSearch=200 "
            "and requires ≥95% recall on six probes per group. Both check every fetched row and every hit score.",
            "",
        ]
    )
    table(
        lines,
        [
            "Source",
            "Target",
            "Index",
            "State",
            "Run",
            "Generate",
            "Cross",
            "Return",
            "Live rows",
            "Indexed share",
            "Recall@10",
            "Filtered",
            "Result",
        ],
        map(details, cases),
    )
    diagnostics(lines, cases)
    root.mkdir(parents=True, exist_ok=True)
    output = {
        "scope": scope,
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
        "revision": revision,
        "workflow_revision": os.environ.get("GITHUB_SHA", revision),
        "passed": ok,
        "reused_passes": reused,
        "new_passes": counts["PASS"] - reused,
        "planned_this_attempt": len(cases) - reused,
        "counts": {k: counts[k] for k in STATUS},
        "cases": cases,
    }
    (root / "report.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    markdown = "\n".join(lines)
    (root / "report.md").write_text(markdown, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(markdown)
    return 0 if ok else 1
