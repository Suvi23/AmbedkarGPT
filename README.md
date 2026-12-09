# AmbedkarGPT

A local question-answering app over Dr. B.R. Ambedkar's *Writings and Speeches, Volume 1*. Ask a question in plain English and get an answer with page citations from the book. Questions the book does not cover are refused.

Everything runs on your own computer through Ollama. No API key is needed.

DEMO VIDEO LINK: https://youtu.be/2pDUzg37UDw?si=PCCgY2YwSjD24HAJ

The demo was recorded before the relevance threshold was set to its final value. Some answers have changed since then (for example, question 1 now quotes page 237 directly). See Known issues.

## Features

- Hybrid retrieval: semantic search (ChromaDB with BGE embeddings) and keyword search (BM25), merged with reciprocal rank fusion
- FlashRank reranker to order the candidate passages
- Phrase boost: passages that contain a phrase from the question word for word are placed first
- Relevance threshold: passages scoring below 0.10 on the reranker are dropped. This removes passages for clearly off-topic questions, so those get a refusal.
- Answers cite PDF page numbers
- Streamlit chat interface with a "View source passages" panel
- Evaluation: a 25-question keyword and page check, RAGAS scoring (pipeline check only), a manual review, and a secondary embedding-similarity check

<img width="1920" height="929" alt="AmbedkarGPT interface SS1" src="https://github.com/user-attachments/assets/551677d6-a4ba-4328-8168-5ff30d0a14bb" />

## Project status

| Phase | Status |
|---|---|
| 1. Environment and tooling | Done |
| 2. Ingestion and chunking | Done |
| 3. Hybrid retrieval and reranking | Done |
| 4. Grounded answers with citations | Done |
| 5. Streamlit app | Done |
| 6. Evaluation | Keyword and page evaluation done at threshold 0.10. Embedding check done on the 20 answerable questions. Manual review done. RAGAS run on 2 questions as a pipeline check only; the full run was not done. |

## Project structure

```
ambedkar-gpt/
├── config.py                  # All settings (paths, model names, chunk size, threshold)
├── ingest.py                  # Reads the PDF, splits it into chunks, saves them to ChromaDB
├── retriever.py               # Dense + keyword search, fusion, reranking, phrase boost
├── rag_engine.py              # Builds the grounded prompt and calls the local LLM
├── app.py                     # Streamlit chat interface
├── evaluate.py                # 25-question test set and keyword/page evaluation
├── ragas_eval.py              # Saves answers for RAGAS, and runs RAGAS scoring
├── check_setup.py             # Checks that Ollama and the packages are working
├── check_phrase.py            # Finds pages that contain a given phrase
├── show_page.py               # Prints the text of one PDF page
├── debug_retrieval.py         # Shows what the retriever returns for a question
├── check_scores.py            # Prints reranker scores for in-scope and out-of-scope questions
├── llm_eval/
│   ├── run_llm_eval.py        # Embedding-similarity check on the saved answers
│   ├── summarize_llm_eval.py  # Summary of the embedding check, split by answered and refused
│   └── evaluation_results.json  # Output of run_llm_eval.py
├── requirements.txt           # Main environment
├── requirements-ragas.txt     # Separate environment for RAGAS
├── ragas_answers_cache.json   # Saved answers and passages for the 20 answerable questions
├── evaluation_results.csv     # Keyword results at threshold 0.10, with manual review columns
├── evaluation_results_before_threshold.csv  # Keyword results before the threshold (baseline)
└── docs/screenshots/          # Screenshots used in this README
```

The PDF, `chroma_db/`, `flashrank_cache/`, and both `venv` folders are not stored in Git. You create them on your own machine (see Setup).

## Setup

**You need:** Windows, Python 3.11, Ollama, and the source PDF.

**1. Install Ollama and the model**

Install Ollama from https://ollama.com, then run:

```powershell
ollama pull llama3.1:8b
```

Check that Ollama is running:

```powershell
curl.exe http://localhost:11434
```

Expected reply: `Ollama is running`.

**2. Get the PDF**

Download *Dr. Babasaheb Ambedkar Writings and Speeches, Volume 1* from the Dr. Ambedkar Foundation or from https://www.mea.gov.in/images/CPV/Volume1.pdf. Save it in the project folder as `ambedkar_speeches.pdf`.

**3. Create the main environment**

```powershell
cd C:\Users\Suvar\ambedkar-gpt
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**4. Build the vector database**

```powershell
python ingest.py
```

Expected output: 474 non-empty pages, 1539 chunks, 1539 vectors saved to `chroma_db`. Chunk size is 1000 characters with 150 overlap.

## Run the app

```powershell
streamlit run app.py
```

Ask a question in the chat box. Each answer lists its page numbers. Open **View source passages** to see the text the answer was based on.

## Evaluation

There are three evaluation parts. The keyword and page evaluation is the main quantitative check. The manual review is the primary result for answer quality. The embedding check and RAGAS are secondary.

### 1. Keyword and page evaluation

```powershell
python evaluate.py
```

This runs the 25 test questions and writes `evaluation_results.csv`. The questions are in three groups:

- `hand_checked` (14 questions): expected pages checked by reading the book
- `phrase_search` (6 questions): expected pages come from a keyword search of the PDF
- `unanswerable` (5 questions): topics the book does not cover, which should be refused

<img width="1275" height="780" alt="image" src="https://github.com/user-attachments/assets/c7c49b48-8d33-4b9d-88a7-746ef252c311" />

### 2. Manual review

Faithfulness (YES/NO) and relevance (1 to 5) are recorded in `evaluation_results.csv` for the 20 answerable questions. Each answer was checked against the cited page in the book. See Results.

### 3. Embedding check (secondary)

This scores the saved answers with `all-MiniLM-L6-v2` sentence embeddings. It measures semantic similarity between the question, the answer and the retrieved passages. It does not measure factual accuracy. The scoring is a local version of the functions from the LLM-Evaluation-Pipeline project, without its latency and cost tracking, which do not apply to a local model.

It reads `ragas_answers_cache.json`, so generate that first if the file is missing:

```powershell
.\venv\Scripts\Activate.ps1
python -c "import ragas_eval; ragas_eval.generate_answers()"
python llm_eval\run_llm_eval.py
python llm_eval\summarize_llm_eval.py
```

`generate_answers()` runs the RAG pipeline on the 20 answerable questions and saves the answers. It does not run RAGAS scoring, so it takes a few minutes.

### 4. RAGAS scoring

RAGAS needs its own environment because its packages conflict with the main one. There are two steps.

**Step A (main venv):** Generate the answers and save them with their retrieved passages. This needs `chroma_db`. The cache is already saved in `ragas_answers_cache.json`, so you can skip this step if the file is present.

```powershell
.\venv\Scripts\Activate.ps1
python -c "import ragas_eval; ragas_eval.generate_answers()"
```

**Step B (ragas-venv):** Score the saved answers. This does not open `chroma_db`.

```powershell
py -3.11 -m venv ragas-venv
.\ragas-venv\Scripts\Activate.ps1
python -m pip install -r requirements-ragas.txt
python ragas_eval.py
```

Ollama must be running, because the judge model is also llama3.1:8b. Set `LIMIT = 2` in `ragas_eval.py` for a quick test of 2 questions, or `LIMIT = None` for all 20. The full run is estimated at 3.5 to 4 hours on CPU and was not run for this project. The metrics are faithfulness, answer relevancy, context precision, and context recall, applied only to the 20 answerable questions.

## Results

### Keyword and page evaluation

Final results at threshold 0.10, from `python evaluate.py`:

| Measure | Result |
|---|---|
| Overall answerability (25 questions) | 22/25 (88%) |
| hand_checked (14): answerability | 14/14 |
| hand_checked (14): expected page found | 14/14 (100%) |
| hand_checked (14): average expected-page recall | 93% |
| hand_checked (14): citations point to retrieved pages | 13/14 |
| phrase_search (6): answerability | 3/6 |
| phrase_search (6): expected page found | 5/6 (83%) |
| phrase_search (6): citations point to retrieved pages | 3/6 |
| unanswerable (5): refused | 5/5 |

The `phrase_search` expected-page lists come from keyword searches of the PDF, so they are not verified answer keys. Average recall is low there because each keyword list is long (up to 65 pages).

The earlier baseline without a threshold (`evaluation_results_before_threshold.csv`) had 21/25 overall, with the birth and death question missed.

### Threshold choice

| Threshold | Overall | Hand-checked hit | Phrase-search answerable | Unanswerable | FIFA / Australia |
|---|---|---|---|---|---|
| None (0.0) | 21/25 | 13/14 (93%) | 3/6 | 5/5 | Passages retrieved, refused by model |
| 0.50 | 21/25 | 12/14 (86%) | 2/6 | 5/5 | No passages |
| **0.10 (final)** | **22/25** | **14/14 (100%)** | **3/6** | **5/5** | **No passages** |

At 0.50, two answerable pages (237 and 238) fell below the cutoff, which removed the social democracy and fundamental rights passages. At 0.10 they are retained. The reranker scores for those pages were not recorded, so this is an inference from the results.

What 0.10 does: it removes only near-zero passages. In this test set, that means the FIFA and Australia questions get no passages. The other unanswerable questions (smartphones, cryptocurrency, climate) still retrieve passages with scores of 0.66 to 0.78. The model refuses them, not the threshold.

The value was chosen by looking at the same 25 questions, so these results are optimistic. The threshold was not tested on separate questions.

### Embedding check

Run on the 20 answerable questions in `ragas_answers_cache.json`, generated with the final threshold of 0.10.

| Group | Count | Mean relevance | Mean completeness | Mean max similarity | Flagged below 0.65 |
|---|---|---|---|---|---|
| Answered | 17 | 0.593 | 0.413 | 0.704 | 7 of 17 |
| Refused | 3 | 0.225 | 0.179 | 0.284 | Not meaningful (see note) |

The refused questions are minorities, Gandhi's views on caste, and education. The model refused them, consistent with the keyword evaluation.

The flags are candidates for review, not confirmed hallucinations. Refusals are flagged because the refusal sentence shares almost no wording with the passages. Correct paraphrases and very short answers also score low. For example, "Vasant Moon (Page 4)" is correct but flagged. The flagged set also changed between two runs with the same threshold, because the answer wording varies slightly at temperature 0.1.

### Manual review

Each of the 20 answerable questions was checked against the cited pages of the book. The answers are from `ragas_answers_cache.json`, generated with the final threshold of 0.10.

- Faithful to the book: `15/17` answered questions (the 3 refused questions are not rated for faithfulness)
- Citation points to a page that contains the answer: `16/17` answered questions
- Mean relevance rating (1 to 5, all 20 questions, refusals rated 1): `3.85`

Known failures from the review:
- Published volumes (Q11): the list contains PDF artefacts ("z") and gives no page citation.
- Religions (Q12): the answer describes Ambedkar's standard in words not supported by page 98.

### RAGAS

*Full run not done.* The scoring pipeline was run on 2 questions as a check that it works. Those scores are not reported, since two questions are too few to mean anything. The pipeline check showed that the scoring runs end to end.

<img width="1265" height="689" alt="RAGA eval SS" src="https://github.com/user-attachments/assets/4c38caed-b069-42b7-ac12-a9b92191a580" />

## How retrieval works

The question goes through several steps:

1. Semantic search (ChromaDB) and keyword search (BM25) each return candidate passages.
2. Reciprocal rank fusion merges the two lists.
3. FlashRank reranks the merged list.
4. Passages below the 0.10 threshold are dropped. If none remain, the app refuses.
5. Passages that contain a phrase from the question word for word move to the top.
6. The top passages go to the local LLM with a prompt that requires answers from those passages only.

Semantic search alone missed the pages on "social democracy" (pages 237 and 238). The phrase boost fixed that.

## Design decisions

- **Local model (Ollama, llama3.1:8b):** no API key and no per-question cost. The trade-off is slower answers and a judge model that is the same as the answering model.
- **Hybrid retrieval:** semantic search alone missed exact-phrase pages, and keyword search alone misses paraphrases.
- **Phrase boost:** a small, explicit rule that fixed a real failure. It is simpler than tuning the reranker for one question.
- **Threshold at 0.10:** the lowest value that removes the off-topic questions without losing answerable pages. Chosen on the same questions it was tested on, so the result is optimistic.
- **Refusal sentence:** the prompt requires an exact refusal sentence, which makes refusals easy to count.
- **PDF page numbers:** citations use PDF page numbers, not printed book numbers, so they can be checked in any PDF viewer.

## Known issues and limitations

- **Birth and death dates (page 2):** At threshold 0.0, this question was refused because page 2 was not retrieved. At 0.10 it is retrieved and answered correctly, both in the keyword run and in the regenerated cache. Retrieval for this question has varied between runs, so treat it as fragile.
- **Ranade answer wording (Q5):** one answer says "political reform or social reform". The book says "political freedom or strong moral fiber". Marked as not faithful.
- **Published volumes (Q11):** the list is drawn from the book, but the answer includes PDF artefacts ("z") and gives no page number.
- **Social democracy (Q1):** the answer now quotes page 237 directly. The demo video was recorded with an earlier answer.
- **Refusals from the model:** smartphones, cryptocurrency and climate questions retrieve passages, and the model refuses them. The threshold does not block them.
- **Small test set:** 25 questions show a baseline, not general accuracy.
- **Keyword lists are a proxy,** not verified answer keys. The phrase-search questions were checked against keyword results, not read in full.
- **Threshold tuning:** 0.10 was chosen after looking at scores for these same 25 questions, so its results are optimistic.
- **Embedding check:** measures similarity, not accuracy. It flags refusals and correct paraphrases, and its flags change slightly between runs.
- **Judge model:** RAGAS would use the same local llama3.1:8b as the answering model, which may score its own answers too generously. The full RAGAS run was not done.
- **Page numbers:** citations use PDF page numbers. Printed book page numbers differ (printed page 223 is PDF page 237).

## Troubleshooting

| Error | Cause and fix |
|---|---|
| `No module named 'langchain_community.chat_models.vertexai'` in `venv` | RAGAS was imported in the main environment. RAGAS should only run in `ragas-venv`. |
| `KeyError: '_type'` from chromadb | `chroma_db` was made by a newer ChromaDB. Don't open it from `ragas-venv`. Generate answers in `venv` first. |
| `Failed building wheel for chroma-hnswlib` | Python 3.12 was used. Recreate `ragas-venv` with `py -3.11`. |
| `pyarrow requires NumPy 2.0` | `requirements-ragas.txt` pins `pyarrow<20` and `datasets<4`. Reinstall from that file. |
| `UnicodeDecodeError: 'charmap' codec` when reading `ragas_answers_cache.json` | Windows reads the file as cp1252 by default. Open it with `encoding="utf-8"`. |
| Connection refused on port 11434 | Ollama is not running. Start it from the Start menu. |
| Activation script blocked | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and answer `Y`. |
| "Failed to send telemetry event" | Harmless warning from ChromaDB. Ignore it. |
| Hugging Face symlink or unauthenticated warnings | Harmless on Windows. The models still download and load. |

## Source document

Dr. Babasaheb Ambedkar: Writings and Speeches, Volume 1. Published by the Dr. Ambedkar Foundation, Ministry of Social Justice & Empowerment. The PDF is not included in this repository.

## Author

Suvarna, internship project.
