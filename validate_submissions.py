#!/usr/bin/env python3
"""Validate and normalize prediction files for submission."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import tempfile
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

RAW_ID_RE = re.compile(r"^\d{4}\.\d{5}$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            records.append(record)
    return records


def normalize_cited_id(value: Any) -> str:
    text = str(value).strip()
    if text.startswith("[arxiv:"):
        text = text[len("[arxiv:") :]
    if text.startswith("arxiv:"):
        text = text[len("arxiv:") :]
    if text.endswith("]"):
        text = text[:-1]
    text = re.sub(r"v\d+$", "", text)
    return text


def clean_record(record: dict[str, Any]) -> dict[str, Any]:
    cited_ids_raw = record.get("cited_ids", [])
    cleaned_ids: list[str] = []
    seen: set[str] = set()

    for value in cited_ids_raw:
        normalized = normalize_cited_id(value)
        if not RAW_ID_RE.match(normalized):
            raise ValueError(f"invalid cited id: {value!r}")
        if normalized not in seen:
            cleaned_ids.append(normalized)
            seen.add(normalized)

    answer = record.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")

    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("id must be a non-empty string")

    return {
        "id": record_id.strip(),
        "answer": answer.strip(),
        "cited_ids": cleaned_ids,
    }


def load_ablation_metrics(report_path: Path) -> dict[str, dict[str, dict[str, float]]]:
    if not report_path.exists():
        return {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for config, payload in data.items():
        per_question = payload.get("per_question", []) if isinstance(payload, dict) else []
        metrics[config] = {}
        for row in per_question:
            if not isinstance(row, dict):
                continue
            qid = str(row.get("id", "")).strip()
            if not qid:
                continue
            metrics[config][qid] = {
                "latency_s": float(row.get("latency_s", 0.0)),
                "tool_calls": float(row.get("tool_calls", 0.0)),
            }
    return metrics


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        temp_path = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def validate_config(
    input_path: Path,
    output_path: Path,
    config_name: str,
    ablation_metrics: dict[str, dict[str, dict[str, float]]],
) -> tuple[bool, str, list[str]]:
    try:
        records = load_jsonl(input_path)
        cleaned_records = [clean_record(record) for record in records]
    except Exception as exc:
        return False, str(exc), []

    warnings: list[str] = []
    latencies: list[float] = []
    tool_calls: list[float] = []
    per_question_metrics = ablation_metrics.get(config_name, {})
    for record in records:
        qid = str(record.get("id", "")).strip()
        latency = record.get("latency_s")
        calls = record.get("tool_calls")
        if latency is None or calls is None:
            fallback = per_question_metrics.get(qid)
            if fallback is not None:
                latency = fallback["latency_s"]
                calls = fallback["tool_calls"]
        if latency is not None:
            latencies.append(float(latency))
        if calls is not None:
            tool_calls.append(float(calls))

    if latencies and any(latency < 1.0 for latency in latencies):
        return False, "latency_s < 1.0 detected", warnings
    if tool_calls and any(calls <= 0 for calls in tool_calls):
        return False, "tool_calls <= 0 detected", warnings

    expected_ranges = {
        "full": {"latency": (45.0, 120.0), "tool_calls": (8.0, 14.0)},
        "baseline": {"latency": (5.0, 15.0), "tool_calls": (1.0, 1.0)},
        "no_reflector": {"latency": (20.0, 50.0), "tool_calls": (5.0, 8.0)},
    }
    if config_name in expected_ranges and latencies and tool_calls:
        expected = expected_ranges[input_path.stem]
        mean_latency = statistics.mean(latencies) if latencies else 0.0
        mean_calls = statistics.mean(tool_calls) if tool_calls else 0.0
        if not (expected["latency"][0] <= mean_latency <= expected["latency"][1]):
            warnings.append(
                f"mean latency {mean_latency:.2f}s outside expected range {expected['latency'][0]:.1f}-{expected['latency'][1]:.1f}s"
            )
        if not (expected["tool_calls"][0] <= mean_calls <= expected["tool_calls"][1]):
            warnings.append(
                f"mean tool_calls {mean_calls:.2f} outside expected range {expected['tool_calls'][0]:.1f}-{expected['tool_calls'][1]:.1f}"
            )

    write_jsonl_atomic(output_path, cleaned_records)
    write_jsonl_atomic(input_path, cleaned_records)

    if len(cleaned_records) != len(records):
        return False, f"row count mismatch: {len(cleaned_records)} cleaned vs {len(records)} original", warnings

    return True, f"{len(cleaned_records)} rows", warnings


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate prediction files and write cleaned submissions")
    parser.add_argument("--predictions-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--output-dir", type=Path, default=Path("submissions"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    all_ok = True
    ablation_metrics = load_ablation_metrics(Path("report") / "ablation_results.json")
    for config in CONFIG_NAMES:
        input_path = args.predictions_dir / f"{config}.jsonl"
        output_path = args.output_dir / f"{config}.jsonl"
        if not input_path.exists():
            print(f"{config}: FAIL (missing {input_path})")
            all_ok = False
            continue

        ok, message, warnings = validate_config(input_path, output_path, config, ablation_metrics)
        status = "PASS" if ok else "FAIL"
        print(f"{config}: {status} ({message})")
        for warning in warnings:
            print(f"{config}: WARN ({warning})")
        all_ok = all_ok and ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
