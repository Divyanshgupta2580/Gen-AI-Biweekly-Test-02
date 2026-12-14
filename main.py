"""Command-line interface for NitiRAG.

Supports interactive question answering, single-question mode (--question),
and assessment execution mode (--assessment) which saves results to results.json.
"""

import argparse
import json
from pathlib import Path

from rag import answer

BASE_DIR = Path(__file__).resolve().parent

ASSESSMENT_QUESTIONS = [
    {
        "id": "Q1",
        "question": (
            "According to the Saptanga theory section of the provided text, "
            "what are the seven constituent limbs (Prakritis) of a sovereign state?"
        ),
    },
    {
        "id": "Q2",
        "question": (
            "In which year was the Battle of Plassey fought between the British "
            "East India Company and the Nawab of Bengal?"
        ),
    },
    {
        "id": "Q3",
        "question": (
            "How many categories of envoys (Dutas) are identified in the text "
            "according to their level of authority, and what are their designations?"
        ),
    },
    {
        "id": "Q4",
        "question": (
            "What metaphor does Chapter 2 of the provided text use to explain how "
            "a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?"
        ),
    },
    {
        "id": "Q5",
        "question": "Which political coalition won the 2024 Indian General Election?",
    },
]


def format_sources(sources: list[int]) -> str:
    """Format 1-based page numbers for terminal display."""
    if not sources:
        return "None"
    return ", ".join(f"Page {p}" for p in sources)


def run_single_question(question: str) -> None:
    """Run a single question and print its answer and sources."""
    result = answer(question)
    print(f"\nQuestion: {question}")
    print(f"Answer:\n{result['answer']}")
    print(f"Sources: {format_sources(result['sources'])}")


def run_assessment() -> None:
    """Execute all five assessment questions and save outputs to results.json."""
    print("=== NitiRAG Assessment Execution ===")
    records = []

    for item in ASSESSMENT_QUESTIONS:
        qid = item["id"]
        question = item["question"]
        result = answer(question)
        records.append(
            {
                "id": qid,
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
            }
        )
        print(f"\n[{qid}] {question}")
        print(f"Answer:\n{result['answer']}")
        print(f"Sources: {format_sources(result['sources'])}")

    output_path = BASE_DIR / "results.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved assessment results to {output_path}")


def run_interactive() -> None:
    """Run interactive question-answering loop until user types 'exit'."""
    print("NitiRAG — Classical Statecraft & Philosophy Explorer")
    print("Type a question and press Enter, or type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting NitiRAG.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting NitiRAG.")
            break

        try:
            result = answer(user_input)
            print(f"\nAnswer:\n{result['answer']}")
            print(f"Sources: {format_sources(result['sources'])}\n")
        except Exception as exc:
            print(f"\nOperational error: {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NitiRAG — Classical Statecraft & Philosophy Explorer"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Ask a single question and exit.",
    )
    parser.add_argument(
        "--assessment",
        action="store_true",
        help="Run all five assessment questions and save results to results.json.",
    )
    args = parser.parse_args()

    if args.assessment:
        run_assessment()
    elif args.question:
        run_single_question(args.question)
    else:
        run_interactive()


if __name__ == "__main__":
    main()
