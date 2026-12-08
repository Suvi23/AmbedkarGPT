#rag_engine.py

from langchain_ollama import ChatOllama

import config
from retriever import Retriever


PROMPT = """You are AmbedkarGPT. You answer questions about Dr. B. R. Ambedkar
using excerpts from his speeches and writings.

Rules:
1. Use only the excerpts below. Do not add outside knowledge.
2. If none of the excerpts are relevant to the question, reply exactly:
   "The provided speeches do not contain enough information to answer this."
   Otherwise, answer from the relevant excerpts only. Do not add a refusal sentence.
3. Cite the page number after each fact, like this: (Page 42).
4. Keep the answer clear and under 200 words.

Excerpts:
{context}

Question: {question}

Answer:"""


def build_context(docs):
    """Turn the retrieved chunks into text the model can read."""
    parts = []
    for doc in docs:
        page = doc.metadata["page"]
        parts.append(f"[Page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


class RagEngine:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = ChatOllama(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
        )

    def ask(self, question, final_k=10):
        docs = self.retriever.search(question, final_k=final_k)

        if not docs:
            return {
                "answer": "The provided speeches do not contain enough information to answer this.",
                "sources": [],
            }

        prompt = PROMPT.format(context=build_context(docs), question=question)
        response = self.llm.invoke(prompt)

        return {"answer": response.content, "sources": docs}


def print_result(question, result):
    print(f"\nQuestion: {question}")
    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for doc in result["sources"]:
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  Page {doc.metadata['page']}: {preview}...")


if __name__ == "__main__":
    engine = RagEngine()

    questions = [
        "What did Ambedkar say about social democracy?",
        "What did Ambedkar think about smartphones?",
    ]

    for question in questions:
        print_result(question, engine.ask(question))
        print("=" * 60)