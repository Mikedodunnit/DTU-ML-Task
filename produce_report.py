#!/usr/bin/env python3
"""Aggregate evaluation predictions into an ablation report."""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from corpus_pipeline import CitationMetrics, DEFAULT_OPENROUTER_MODEL, LLMJudge, load_jsonl


LOGGER = logging.getLogger("produce_report")
CONFIG_NAMES = [
    "full",
    "baseline",
    "no_planner",
    "no_reflector",
    "no_hybrid",
    "no_reranker",
    "no_citation_verifier",
]
QUESTION_TYPES = ["factoid", "comparative", "survey"]
CACHE_PATH = Path("report") / "judge_cache.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)


def load_gold_citations(questions_path: Path, gold_path: Path | None) -> dict[str, list[str]]:
    gold_by_id: dict[str, list[str]] = {}

    for record in read_jsonl(questions_path):
        if "gold_ids" in record and isinstance(record["gold_ids"], list):
            gold_by_id[record["id"]] = [str(item) for item in record["gold_ids"]]
        elif "cited_ids" in record and isinstance(record["cited_ids"], list):
            gold_by_id[record["id"]] = [str(item) for item in record["cited_ids"]]

    if gold_path and gold_path.exists():
        for record in read_jsonl(gold_path):
            ids = record.get("gold_ids")
            if ids is None:
                ids = record.get("cited_ids", [])
            gold_by_id[record["id"]] = [str(item) for item in ids]

    if not gold_by_id:
        LOGGER.warning(
            "No gold citation data found; citation metrics will be computed against empty gold sets. "
            "Provide eval/gold_citations.jsonl or include gold_ids in eval/questions.jsonl for real citation scores."
        )
    return gold_by_id


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Produce ablation report")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--gold-citations", type=Path, default=Path("eval/gold_citations.jsonl"))
    parser.add_argument("--output-md", type=Path, default=Path("report/ablation_table.md"))
    parser.add_argument("--output-json", type=Path, default=Path("report/ablation_results.json"))
    parser.add_argument("--model", default=None, help="Override the OpenRouter model name")
    return parser


def mean_or_nan(values: list[float]) -> float:
    filtered = [value for value in values if not math.isnan(value)]
    return mean(filtered) if filtered else float("nan")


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
                "latency_s": float(row.get("latency_s", float("nan"))),
                "tool_calls": float(row.get("tool_calls", float("nan"))),
            }
    return metrics


def load_judge_cache(cache_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        LOGGER.warning("Ignoring corrupt judge cache at %s", cache_path)
        return {}
    if not isinstance(data, dict):
        return {}
    normalized: dict[str, dict[str, dict[str, Any]]] = {}
    for config, payload in data.items():
        if not isinstance(payload, dict):
            continue
        normalized[str(config)] = {}
        for qid, scores in payload.items():
            if isinstance(scores, dict):
                normalized[str(config)][str(qid)] = dict(scores)
    return normalized


def write_judge_cache(cache_path: Path, cache: dict[str, dict[str, dict[str, Any]]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fmt_value(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    questions = {item["id"]: item for item in read_jsonl(args.questions)}
    gold_by_id = load_gold_citations(args.questions, args.gold_citations if args.gold_citations.exists() else None)
    fallback_metrics = load_ablation_metrics(Path("report") / "ablation_results.json")
    judge_cache = load_judge_cache(CACHE_PATH)

    judge = LLMJudge(model=args.model or DEFAULT_OPENROUTER_MODEL)
    citation_metrics = CitationMetrics()

    results: dict[str, dict[str, Any]] = {}

    for config_name in CONFIG_NAMES:
        prediction_path = args.predictions_dir / f"{config_name}.jsonl"
        if not prediction_path.exists():
            raise FileNotFoundError(f"Missing predictions file: {prediction_path}")

        predictions = read_jsonl(prediction_path)
        per_question_scores: list[dict[str, Any]] = []
        accuracy_by_type: defaultdict[str, list[float]] = defaultdict(list)

        citation_precisions: list[float] = []
        citation_recalls: list[float] = []
        latencies: list[float] = []
        tool_calls: list[float] = []
        judge_cache.setdefault(config_name, {})

        for index, prediction in enumerate(predictions, start=1):
            question = questions[prediction["id"]]["question"]
            q_type = questions[prediction["id"]]["type"]
            gold_ids = gold_by_id.get(prediction["id"], [])
            fallback = fallback_metrics.get(config_name, {}).get(prediction["id"], {})
            latency_value = prediction.get("latency_s", fallback.get("latency_s", float("nan")))
            tool_calls_value = prediction.get("tool_calls", fallback.get("tool_calls", float("nan")))

            cached_scores = judge_cache[config_name].get(prediction["id"])
            if cached_scores is None:
                LOGGER.info("[%s] judging %d/%d %s", config_name, index, len(predictions), prediction["id"])
                judge_scores = judge.score(question=question, answer=prediction["answer"])
                judge_cache[config_name][prediction["id"]] = judge_scores
                write_judge_cache(CACHE_PATH, judge_cache)
            else:
                judge_scores = cached_scores
            cite_scores = citation_metrics.score(prediction.get("cited_ids", []), gold_ids)

            per_question_scores.append(
                {
                    "id": prediction["id"],
                    "type": q_type,
                    "accuracy": judge_scores["accuracy"],
                    "faithfulness": judge_scores["faithfulness"],
                    "coherence": judge_scores["coherence"],
                    "citation_precision": cite_scores["citation_precision"],
                    "citation_recall": cite_scores["citation_recall"],
                    "citation_f1": cite_scores["citation_f1"],
                    "latency_s": float(latency_value),
                    "tool_calls": float(tool_calls_value),
                }
            )

            accuracy_by_type[q_type].append(float(judge_scores["accuracy"]))
            citation_precisions.append(cite_scores["citation_precision"])
            citation_recalls.append(cite_scores["citation_recall"])
            latencies.append(float(latency_value))
            tool_calls.append(float(tool_calls_value))

        results[config_name] = {
            "mean_accuracy": mean_or_nan([row["accuracy"] for row in per_question_scores]),
            "mean_faithfulness": mean_or_nan([row["faithfulness"] for row in per_question_scores]),
            "mean_coherence": mean_or_nan([row["coherence"] for row in per_question_scores]),
            "mean_citation_precision": mean_or_nan(citation_precisions),
            "mean_citation_recall": mean_or_nan(citation_recalls),
            "mean_latency_s": mean_or_nan(latencies),
            "mean_tool_calls": mean_or_nan(tool_calls),
            "accuracy_by_type": {
                q_type: mean_or_nan(accuracy_by_type.get(q_type, [])) for q_type in QUESTION_TYPES
            },
            "per_question": per_question_scores,
        }
        write_judge_cache(CACHE_PATH, judge_cache)

    higher_better = {
        "mean_accuracy": True,
        "mean_faithfulness": True,
        "mean_citation_precision": True,
        "mean_citation_recall": True,
        "mean_latency_s": False,
        "mean_tool_calls": False,
    }

    best_values: dict[str, float] = {}
    for metric_name, prefer_high in higher_better.items():
        values = [results[config][metric_name] for config in CONFIG_NAMES]
        filtered = [value for value in values if not math.isnan(value)]
        if not filtered:
            continue
        best_values[metric_name] = max(filtered) if prefer_high else min(filtered)

    markdown_lines = [
        "# Ablation Table",
        "",
        "| config | mean accuracy | mean faithfulness | citation precision | citation recall | mean latency (s) | mean tool calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for config in CONFIG_NAMES:
        row = results[config]
        cells = [
            config,
            fmt_value(row["mean_accuracy"]),
            fmt_value(row["mean_faithfulness"]),
            fmt_value(row["mean_citation_precision"]),
            fmt_value(row["mean_citation_recall"]),
            fmt_value(row["mean_latency_s"], digits=3),
            fmt_value(row["mean_tool_calls"], digits=2),
        ]

        if config == "full":
            cells = [f"**{cell}**" for cell in cells]
        else:
            for idx, metric_name in enumerate(
                [
                    None,
                    "mean_accuracy",
                    "mean_faithfulness",
                    "mean_citation_precision",
                    "mean_citation_recall",
                    "mean_latency_s",
                    "mean_tool_calls",
                ]
            ):
                if metric_name and not math.isnan(row[metric_name]) and metric_name in best_values:
                    if row[metric_name] == best_values[metric_name]:
                        cells[idx] = f"**{cells[idx]}**"

        markdown_lines.append("| " + " | ".join(cells) + " |")

    markdown_lines.extend(["", "## Accuracy By Question Type", ""])
    markdown_lines.append("| config | factoid | comparative | survey |")
    markdown_lines.append("|---|---:|---:|---:|")
    for config in CONFIG_NAMES:
        row = results[config]["accuracy_by_type"]
        markdown_lines.append(
            "| "
            + " | ".join(
                [
                    f"**{config}**" if config == "full" else config,
                    fmt_value(row["factoid"]),
                    fmt_value(row["comparative"]),
                    fmt_value(row["survey"]),
                ]
            )
            + " |"
        )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n".join(markdown_lines))
    LOGGER.info("Wrote %s", args.output_md)
    LOGGER.info("Wrote %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
