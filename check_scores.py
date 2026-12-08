# check_scores.py
# Prints the best reranker score for every test question, sorted low to high.

from evaluate import TEST_CASES
from retriever import Retriever, dense_search, keyword_search, reciprocal_rank_fusion


retriever = Retriever()
rows = []

for test in TEST_CASES:
    question = test["question"]
    dense = dense_search(retriever.store, question, 40)
    keyword = keyword_search(retriever.bm25, retriever.chunks, question, 40)
    merged = reciprocal_rank_fusion([dense, keyword])[:40]

    scored = retriever.rerank(question, merged)
    best = scored[0][1] if scored else float("-inf")
    rows.append((test["answerable"], best, question))

rows.sort(key=lambda row: row[1])

for answerable, best, question in rows:
    tag = "ANSWERABLE  " if answerable else "UNANSWERABLE"
    print(f"{best:8.3f}  {tag}  {question}")