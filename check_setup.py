import sys
import importlib

print(f"Python version: {sys.version}")

packages = [
    "langchain", "langchain_community", "langchain_chroma",
    "langchain_ollama", "langchain_huggingface", "langchain_text_splitters",
    "chromadb", "fitz", "rank_bm25", "flashrank",
    "sentence_transformers", "ragas", "datasets", "pandas", "streamlit",
]

for pkg in packages:
    try:
        importlib.import_module(pkg)
        print(f"[OK]   {pkg}")
    except ImportError as e:
        print(f"[FAIL] {pkg}: {e}")

from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3.1:8b")
print("LLM response:", llm.invoke("Reply with the word READY").content)