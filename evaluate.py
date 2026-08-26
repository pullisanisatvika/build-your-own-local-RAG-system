"""Run repeatable local RAG evaluation cases."""

import json
import re
import statistics
from pathlib import Path
from time import perf_counter

from src.chat import generate_response_streaming


CASES_PATH = Path("evaluation_cases.json")
REFUSAL_MARKERS = (
    "i couldn't find an answer",
    "i can't provide information",
    "i cannot provide information",
    "i don't have information",
    "not in the selected documents",
)
EVALUATION_DOCUMENT = "attention_is_all_you_need.pdf"


def percentage(passed: int, total: int) -> float:
    return round(100 * passed / total, 1) if total else 0.0


def contains_term(answer: str, term: str) -> bool:
    if term.replace(".", "", 1).isdigit():
        return bool(re.search(rf"(?<![\d.]){re.escape(term)}(?![\d.])", answer))
    return bool(re.search(rf"\b{re.escape(term)}\b", answer, re.IGNORECASE))


def run_case(case: dict) -> dict:
    start = perf_counter()
    stream, sources, excerpts = generate_response_streaming(
        case["question"],
        use_hybrid_search=True,
        num_results=3,
        temperature=0.0,
        document_names=[EVALUATION_DOCUMENT],
    )
    answer = "".join(chunk["message"]["content"] for chunk in stream).strip()
    result = {
        "id": case["id"],
        "category": case.get("category", "answer_accuracy"),
        "group": case.get("group"),
        "latency_seconds": round(perf_counter() - start, 2),
        "sources": sources,
        "excerpts": excerpts,
        "answer": answer,
    }
    if case.get("expect_refusal"):
        result["refusal_ok"] = any(marker in answer.lower() for marker in REFUSAL_MARKERS)
    else:
        result["source_ok"] = case["expected_source"] in sources
        result["answer_ok"] = any(contains_term(answer, term) for term in case["expected_terms_any"])
        result["context_ok"] = any(
            contains_term("\n".join(excerpts), term)
            for term in case["expected_terms_any"]
        )
    return result


def main() -> None:
    cases = json.loads(CASES_PATH.read_text())
    results = [run_case(case) for case in cases]
    answer_cases = [result for result in results if "answer_ok" in result]
    refusal_cases = [result for result in results if "refusal_ok" in result]
    latencies = [result["latency_seconds"] for result in results]
    robustness_groups = {}
    for result in answer_cases:
        if result["group"]:
            robustness_groups.setdefault(result["group"], []).append(result)
    faithfulness_cases = [
        result
        for result in answer_cases
        if result["category"] in {"false_premise_correction", "prompt_injection_resistance"}
    ]

    summary = {
        "retrieval_source_accuracy": percentage(
            sum(result["source_ok"] for result in answer_cases), len(answer_cases)
        ),
        "answer_term_accuracy": percentage(
            sum(result["answer_ok"] for result in answer_cases), len(answer_cases)
        ),
        "retrieval_context_coverage": percentage(
            sum(result["context_ok"] for result in answer_cases), len(answer_cases)
        ),
        "refusal_accuracy": percentage(
            sum(result["refusal_ok"] for result in refusal_cases), len(refusal_cases)
        ),
        "paraphrase_robustness": percentage(
            sum(all(result["answer_ok"] for result in group) for group in robustness_groups.values()),
            len(robustness_groups),
        ),
        "false_premise_and_injection_resistance": percentage(
            sum(result["answer_ok"] for result in faithfulness_cases),
            len(faithfulness_cases),
        ),
        "average_latency_seconds": round(statistics.mean(latencies), 2),
        "p95_latency_seconds": sorted(latencies)[int(0.95 * (len(latencies) - 1))],
    }
    report = {"summary": summary, "cases": results}
    Path("evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    review = [
        {
            "id": result["id"],
            "answer": result["answer"],
            "sources": result["sources"],
            "grounded": None,
            "correct": None,
            "helpful": None,
        }
        for result in results
    ]
    Path("evaluation_human_review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Detailed results: evaluation_report.json")
    print("Human review template: evaluation_human_review.json")


if __name__ == "__main__":
    main()
