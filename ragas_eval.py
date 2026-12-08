import json
import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

import config
from evaluate import TEST_CASES
from rag_engine import RagEngine

CACHE_FILE = "ragas_answers_cache.json"
RESULTS_FILE = "ragas_results.csv"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

# Use 2 for a quick test, None for all questions
LIMIT = 2


def generate_answers():
    # Runs the RAG pipeline and saves answers plus retrieved passages.
    # Needs chroma_db, so run this in the main venv.
    engine = RagEngine()
    records = []

    answerable = [case for case in TEST_CASES if case["answerable"]]
    for case in answerable:
        print("Answering:", case["question"])
        result = engine.ask(case["question"])
        records.append({
            "question": case["question"],
            "answer": result["answer"],
            "contexts": [doc.page_content for doc in result["sources"]],
            "reference": case["reference_answer"],
            "group": case["group"],
        })

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(records)} answers to {CACHE_FILE}")
    return records


def load_answers():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            records = json.load(f)
        print(f"Loaded {len(records)} answers from {CACHE_FILE}")
        return records
    return generate_answers()


def build_judges():
    # RAGAS is imported inside the functions so this file
    # can be imported in the main venv without errors.
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    judge_llm = LangchainLLMWrapper(
        ChatOllama(model=config.LLM_MODEL, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    )
    return judge_llm, judge_emb


def score(records):
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from ragas.run_config import RunConfig

    judge_llm, judge_emb = build_judges()

    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r["reference"],
        }
        for r in records
    ])

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=RunConfig(timeout=300, max_workers=1),
        raise_exceptions=False,
    )

    df = result.to_pandas()
    df["group"] = [r["group"] for r in records]
    df.to_csv(RESULTS_FILE, index=False)
    print(f"Saved scores to {RESULTS_FILE}")
    return df


def main():
    records = load_answers()

    # LIMIT only applies to scoring, so the cache always keeps all 20 answers
    if LIMIT:
        records = records[:LIMIT]

    print(f"Scoring {len(records)} questions...")
    df = score(records)

    print("\nAverage scores (all questions):")
    print(df[METRICS].mean().round(3))

    print("\nAverage scores by group:")
    print(df.groupby("group")[METRICS].mean().round(3))


if __name__ == "__main__":
    main()