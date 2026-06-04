#!/usr/bin/env python3
"""Run the evaluation set across the requested agent variants."""

from __future__ import annotations

import argparse
import json
import logging
import time
import sys
from pathlib import Path
from typing import Any

from corpus_pipeline import DEFAULT_OPENROUTER_MODEL, make_agent_variant, load_jsonl


LOGGER = logging.getLogger("run_eval")
CONFIG_NAMES = [
    "full",
    "baseline",
    "no_planner",
    "no_reflector",
    "no_hybrid",
    "no_reranker",
    "no_citation_verifier",
]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_existing_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return load_jsonl(path)


def questions_match(existing_predictions: list[dict[str, Any]], questions: list[dict[str, Any]]) -> bool:
    if len(existing_predictions) != len(questions):
        return False

    question_by_id = {item["id"]: item["question"] for item in questions}
    for record in existing_predictions:
        question_id = record.get("id")
        if question_id not in question_by_id:
            return False
        if str(record.get("question", "")).strip() != str(question_by_id[question_id]).strip():
            return False
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the deep research evaluation set")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--model", default=None, help="Override the OpenRouter model name")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    questions = load_jsonl(args.questions)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for config_name in CONFIG_NAMES:
        output_path = args.output_dir / f"{config_name}.jsonl"
        existing_predictions = load_existing_records(output_path)
        reset_output = False
        if existing_predictions and not questions_match(existing_predictions, questions):
            LOGGER.info(
                "Resetting config %s because the question set changed since the last run",
                config_name,
            )
            existing_predictions = []
            reset_output = True

        completed_ids = {record["id"] for record in existing_predictions}

        if len(completed_ids) == len(questions):
            LOGGER.info("Skipping config %s; already complete (%d/%d)", config_name, len(completed_ids), len(questions))
            continue

        LOGGER.info(
            "Running config %s on %d questions (%d already complete)",
            config_name,
            len(questions),
            len(completed_ids),
        )
        agent = make_agent_variant(config_name, model=args.model or DEFAULT_OPENROUTER_MODEL)

        with output_path.open("w" if reset_output else "a", encoding="utf-8") as handle:
            for index, item in enumerate(questions, start=1):
                question_id = item["id"]
                if question_id in completed_ids:
                    continue

                question = item["question"]
                LOGGER.info("[%s] %d/%d %s", config_name, index, len(questions), question_id)
                started = time.perf_counter()
                result = agent.run(question)
                latency_s = time.perf_counter() - started

                record = {
                    "id": question_id,
                    "question": question,
                    "answer": result["answer"],
                    "cited_ids": result.get("cited_ids", []),
                    "rounds": result.get("rounds", 0),
                    "tool_calls": result.get("tool_calls", 0),
                    "latency_s": latency_s,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                completed_ids.add(question_id)

        LOGGER.info("Wrote %s", output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
