#!/usr/bin/env python3
"""Preflight checks before packaging the submission."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


CONFIG_NAMES = [
    "full",
    "baseline",
    "no_planner",
    "no_reflector",
    "no_hybrid",
    "no_reranker",
    "no_citation_verifier",
]

REQUIRED_HEADERS = [
    "## 1. Abstract",
    "## 2. Corpus & Retrieval",
    "## 3. Agent Architecture",
    "## 4. Ablation Table",
    "## 5. Analysis",
    "## 6. Error Analysis",
    "## 7. Limitations",
]

RAW_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            record = json.loads(raw_line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected object")
            rows.append(record)
    return rows


def check_predictions(root: Path) -> list[str]:
    failures: list[str] = []
    prediction_files = sorted(root.glob("*.jsonl"))
    if len(prediction_files) != len(CONFIG_NAMES):
        failures.append(f"predictions/ must contain exactly {len(CONFIG_NAMES)} .jsonl files, found {len(prediction_files)}")

    for config in CONFIG_NAMES:
        path = root / f"{config}.jsonl"
        if not path.exists():
            failures.append(f"missing predictions file: {path}")
            continue
        rows = load_jsonl(path)
        if len(rows) != 30:
            failures.append(f"{path} must contain exactly 30 lines, found {len(rows)}")
        for idx, row in enumerate(rows, start=1):
            if not isinstance(row.get("id"), str) or not row["id"].strip():
                failures.append(f"{path}:{idx}: invalid id")
            answer = row.get("answer", "")
            if not isinstance(answer, str) or len(answer.strip()) < 50:
                failures.append(f"{path}:{idx}: answer is empty or under 50 characters")
            cited_ids = row.get("cited_ids")
            if not isinstance(cited_ids, list):
                failures.append(f"{path}:{idx}: cited_ids must be a list")
                continue
            for cited in cited_ids:
                if not isinstance(cited, str) or not RAW_ID_RE.match(cited):
                    failures.append(f"{path}:{idx}: invalid cited id {cited!r}")
    return failures


def check_report(report_dir: Path) -> list[str]:
    failures: list[str] = []
    ablation_path = report_dir / "ablation_table.md"
    report_path = report_dir / "report.md"
    if not ablation_path.exists():
        failures.append(f"missing {ablation_path}")
    else:
        table_rows = [
            line
            for line in ablation_path.read_text(encoding="utf-8").splitlines()
            if line.startswith("|") and not line.startswith("|---")
        ]
        data_rows = [line for line in table_rows if line.startswith("| ") and "config" not in line.lower()]
        if len(data_rows) < 7:
            failures.append(f"{ablation_path} must contain at least 7 table rows, found {len(data_rows)}")

    if not report_path.exists():
        failures.append(f"missing {report_path}")
    else:
        text = report_path.read_text(encoding="utf-8")
        for header in REQUIRED_HEADERS:
            if header not in text:
                failures.append(f"{report_path} missing section header: {header}")
    return failures


def main() -> int:
    root = Path.cwd()
    failures: list[str] = []
    failures.extend(check_predictions(root / "predictions"))
    failures.extend(check_report(root / "report"))

    if failures:
        print("FAIL")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
