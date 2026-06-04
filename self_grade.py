#!/usr/bin/env python3
"""Self-grade the full-agent predictions as a pre-submission sanity check."""

from __future__ import annotations

import argparse
import json
import re
import os
from pathlib import Path
from typing import Any

import httpx

from corpus_pipeline import CitationMetrics, LLMJudge, load_jsonl


def normalize_base_id(arxiv_id: str) -> str:
    return arxiv_id.split("v", 1)[0]


def load_abstract_index(metadata_path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for record in load_jsonl(metadata_path):
        arxiv_id = str(record.get("arxiv_id", ""))
        if not arxiv_id:
            continue
        index[normalize_base_id(arxiv_id)] = record
    return index


def load_question_map(questions_path: Path) -> dict[str, dict[str, Any]]:
    return {record["id"]: record for record in load_jsonl(questions_path)}


def build_reference_answer(
    prediction: dict[str, Any],
    question_record: dict[str, Any],
    abstract_index: dict[str, dict[str, Any]],
) -> tuple[str, list[str], str]:
    gold_ids = [str(item) for item in question_record.get("gold_ids", []) if str(item).strip()]
    source_id = ""
    reference_answer = ""

    if gold_ids:
        source_id = normalize_base_id(gold_ids[0])
        source_record = abstract_index.get(source_id)
        if source_record:
            reference_answer = str(source_record.get("abstract", "")).strip()
    else:
        cited_ids = [normalize_base_id(str(item)) for item in prediction.get("cited_ids", []) if str(item).strip()]
        if cited_ids:
            source_id = cited_ids[0]
            source_record = abstract_index.get(source_id)
            if source_record:
                reference_answer = str(source_record.get("abstract", "")).strip()
        if not reference_answer:
            reference_answer = str(question_record.get("question", "")).strip()

    if not gold_ids and source_id:
        gold_ids = [source_id]

    return reference_answer, gold_ids, source_id


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", text.lower()))


def heuristic_score(answer: str, reference_answer: str, predicted_ids: list[str], gold_ids: list[str]) -> dict[str, int]:
    answer_tokens = token_set(answer)
    reference_tokens = token_set(reference_answer)
    if not answer_tokens or not reference_tokens:
        lexical = 0.0
    else:
        lexical = len(answer_tokens & reference_tokens) / max(1, len(answer_tokens | reference_tokens))

    predicted = {normalize_base_id(str(item)) for item in predicted_ids if str(item).strip()}
    gold = {normalize_base_id(str(item)) for item in gold_ids if str(item).strip()}
    citation_overlap = len(predicted & gold) / max(1, len(predicted)) if predicted else 0.0

    accuracy = max(0, min(5, round(5 * lexical)))
    faithfulness = max(0, min(5, round(5 * (0.5 * lexical + 0.5 * citation_overlap))))
    return {"accuracy": accuracy, "faithfulness": faithfulness}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Self-grade the full-agent predictions")
    parser.add_argument("--predictions", type=Path, default=Path("predictions/full.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("corpus/metadata.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("report/self_scores_full.json"))
    return parser


def can_use_llm_judge() -> bool:
    if os.environ.get("SELF_GRADE_OFFLINE", "").strip() == "1":
        return False
    try:
        response = httpx.get("https://openrouter.ai/api/v1/models", timeout=3.0)
        return response.status_code < 500
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    predictions = load_jsonl(args.predictions)
    questions = load_question_map(args.questions)
    abstract_index = load_abstract_index(args.metadata)

    use_llm = can_use_llm_judge()
    judge = LLMJudge() if use_llm else None
    citation_metrics = CitationMetrics()

    per_question: list[dict[str, Any]] = []
    accuracy_scores: list[float] = []
    faithfulness_scores: list[float] = []
    citation_precisions: list[float] = []
    citation_recalls: list[float] = []
    citation_f1s: list[float] = []

    for prediction in predictions:
        question_id = prediction["id"]
        question_record = questions.get(question_id)
        if question_record is None:
            raise KeyError(f"Question id not found in eval/questions.jsonl: {question_id}")

        reference_answer, gold_ids, source_id = build_reference_answer(prediction, question_record, abstract_index)
        judge_mode = "llm" if use_llm else "heuristic"
        if use_llm and judge is not None:
            try:
                judge_scores = judge.score(
                    question=str(question_record["question"]),
                    answer=str(prediction["answer"]),
                    reference_answer=reference_answer or None,
                )
            except Exception:
                judge_mode = "heuristic"
                judge_scores = heuristic_score(
                    answer=str(prediction["answer"]),
                    reference_answer=reference_answer or str(question_record["question"]),
                    predicted_ids=[str(item) for item in prediction.get("cited_ids", [])],
                    gold_ids=gold_ids,
                )
        else:
            judge_scores = heuristic_score(
                answer=str(prediction["answer"]),
                reference_answer=reference_answer or str(question_record["question"]),
                predicted_ids=[str(item) for item in prediction.get("cited_ids", [])],
                gold_ids=gold_ids,
            )
        cite_scores = citation_metrics.score(
            [str(item) for item in prediction.get("cited_ids", [])],
            gold_ids,
        )

        row = {
            "id": question_id,
            "question": question_record["question"],
            "proxy_reference_id": source_id,
            "reference_answer": reference_answer,
            "accuracy": judge_scores["accuracy"],
            "faithfulness": judge_scores["faithfulness"],
            "citation_precision": cite_scores["citation_precision"],
            "citation_recall": cite_scores["citation_recall"],
            "citation_f1": cite_scores["citation_f1"],
            "judge_mode": judge_mode,
            "predicted_cited_ids": prediction.get("cited_ids", []),
            "gold_cited_ids": gold_ids,
        }
        per_question.append(row)

        accuracy_scores.append(float(judge_scores["accuracy"]))
        faithfulness_scores.append(float(judge_scores["faithfulness"]))
        citation_precisions.append(float(cite_scores["citation_precision"]))
        citation_recalls.append(float(cite_scores["citation_recall"]))
        citation_f1s.append(float(cite_scores["citation_f1"]))

    output = {
        "means": {
            "accuracy": mean(accuracy_scores),
            "faithfulness": mean(faithfulness_scores),
            "citation_precision": mean(citation_precisions),
            "citation_recall": mean(citation_recalls),
            "citation_f1": mean(citation_f1s),
        },
        "per_question": per_question,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(output["means"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
