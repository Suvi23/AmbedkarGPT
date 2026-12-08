# retriever.py

import re

from flashrank import Ranker, RerankRequest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

import config


def load_store():
    """Open the ChromaDB store created in Phase 2."""
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_DIR,
        embedding_function=embeddings,
    )


def load_all_chunks(store):
    """Get every chunk back from ChromaDB so BM25 can index them."""
    data = store.get()
    chunks = []
    for text, meta in zip(data["documents"], data["metadatas"]):
        chunks.append(Document(page_content=text, metadata=meta))
    return chunks


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in",
    "on", "and", "or", "for", "with", "by", "as", "at", "it", "this", "that",
    "what", "which", "who", "how", "why", "did", "do", "does", "say", "said",
    "about", "his", "he", "they", "their",
}


def tokenize(text):
    """Lowercase, split into words, and drop common filler words."""
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS]

def has_query_phrase(query, text):
    """Return True if two neighbouring keywords from the query appear together in the text."""
    query_words = tokenize(query)
    text_words = " " + " ".join(tokenize(text)) + " "
    for first, second in zip(query_words, query_words[1:]):
        if f" {first} {second} " in text_words:
            return True
    return False




def dense_search(store, query, k):
    """Find chunks with similar meaning using embeddings."""
    return store.similarity_search(query, k=k)


def keyword_search(bm25, chunks, query, k):
    """Find chunks that share words with the query."""
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:k]]


def reciprocal_rank_fusion(result_lists, k=60):
    """
    Merge several ranked lists into one.
    A chunk scores higher when it appears near the top of any list.
    """
    scores = {}
    docs_by_id = {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc.metadata["chunk_id"]
            docs_by_id[chunk_id] = doc
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

    best_ids = sorted(scores, key=scores.get, reverse=True)
    return [docs_by_id[chunk_id] for chunk_id in best_ids]





class Retriever:
    def __init__(self):
        print("Loading vector store and building keyword index...")
        self.store = load_store()
        self.chunks = load_all_chunks(self.store)
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])

        print("Loading reranker...")
        self.ranker = Ranker(
            model_name="ms-marco-MiniLM-L-12-v2",
            cache_dir="flashrank_cache",
        )



    def rerank(self, query, docs):
        """Score each candidate with the reranker. Returns (doc, score) pairs, best first."""
        passages = [
            {"id": i, "text": doc.page_content}
            for i, doc in enumerate(docs)
        ]
        results = self.ranker.rerank(RerankRequest(query=query, passages=passages))
        return [(docs[result["id"]], result["score"]) for result in results]

    def search(self, query, candidates=40, final_k=4):
        """Dense + keyword search, merge, rerank, drop weak matches, put phrase matches first."""
        dense_results = dense_search(self.store, query, candidates)
        keyword_results = keyword_search(self.bm25, self.chunks, query, candidates)

        merged = reciprocal_rank_fusion([dense_results, keyword_results])
        merged = merged[:candidates]

        scored = self.rerank(query, merged)
        scored = [(doc, score) for doc, score in scored if score >= config.MIN_RELEVANCE_SCORE]

        phrase_hits = [doc for doc, _ in scored if has_query_phrase(query, doc.page_content)]
        others = [doc for doc, _ in scored if not has_query_phrase(query, doc.page_content)]

        return (phrase_hits + others)[:final_k]


if __name__ == "__main__":
    retriever = Retriever()
    query = "What did Ambedkar say about social democracy?"

    results = retriever.search(query)

    for doc in results:
        print(f"Page {doc.metadata['page']} | chunk {doc.metadata['chunk_id']}")
        print(doc.page_content[:200])
        print("-" * 40)