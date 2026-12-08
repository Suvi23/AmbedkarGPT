# config.py


PDF_PATH = "ambedkar_speeches.pdf"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ambedkar_speeches"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
LLM_MODEL = "llama3.1:8b"
LLM_TEMPERATURE = 0.1
# Passages scoring below this are dropped before answering.
# Set this after running check_scores.py (Step 2).
MIN_RELEVANCE_SCORE = 0.10