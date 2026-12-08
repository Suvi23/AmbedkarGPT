# debug_retrieval.py
import sys

from retriever import (
    Retriever,
    dense_search,
    keyword_search,
    reciprocal_rank_fusion,
)

query = sys.argv[1]
target = sys.argv[2].lower()
N = 20

retriever = Retriever()
dense = dense_search(retriever.store, query, N)
keyword = keyword_search(retriever.bm25, retriever.chunks, query, N)
merged = reciprocal_rank_fusion([dense, keyword])[:N]


def show(name, docs):
    found = any(target in d.page_content.lower() for d in docs)
    pages = [d.metadata["page"] for d in docs]
    print(f"{name}: contains phrase = {found}")
    print(f"  pages = {pages}")


show("Dense", dense)
show("Keyword", keyword)
show("Merged", merged)