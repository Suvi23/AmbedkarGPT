# AmbedkarGPT

A local question-answering app over Dr. B.R. Ambedkar's *Writings and Speeches, Volume 1*. Ask a question in plain English and get an answer with page citations from the book. Questions the book does not cover are refused.

Everything runs on your own computer through Ollama. No API key is needed.

DEMO VIDEO LINK: https://youtu.be/2pDUzg37UDw?si=PCCgY2YwSjD24HAJ

## Features

- Hybrid retrieval: semantic search (ChromaDB with BGE embeddings) and keyword search (BM25), merged with reciprocal rank fusion
- FlashRank reranker to order the candidate passages
- Phrase boost: passages that contain a phrase from the question word for word are placed first
- Relevance threshold: passages scoring below 0.50 on the reranker are dropped, so unrelated questions get a refusal
- Answers cite PDF page numbers
- Streamlit chat interface with a "View source passages" panel
- Evaluation: a 25-question test set with page checks, plus RAGAS scoring

<img width="1920" height="929" alt="AmbedkarGPT interface SS1" src="https://github.com/user-attachments/assets/551677d6-a4ba-4328-8168-5ff30d0a14bb" />


## Project status

| Phase | Status |
|---|---|
| 1. Environment and tooling | Done |
| 2. Ingestion and chunking | Done |
| 3. Hybrid retrieval and reranking | Done |
| 4. Grounded answers with citations | Done |
| 5. Streamlit app | Done |
| 6. Evaluation | Keyword evaluation done. Threshold 0.10 re-run. RAGAS set up and tested on 2 questions, full run pending. Manual review pending. |

## Project structure

```
ambedkar-gpt/
├── config.py              # All settings (paths, model names, chunk size, threshold)
├── ingest.py              # Reads the PDF, splits it into chunks, saves them to ChromaDB
├── retriever.py           # Dense + keyword search, fusion, reranking, phrase boost
├── rag_engine.py          # Builds the grounded prompt and calls the local LLM
├── app.py                 # Streamlit chat interface
├── evaluate.py            # 25-question test set and keyword/page evaluation
├── ragas_eval.py         # RAGAS scoring of saved answers
├── check_setup.py         # Checks that Ollama and the packages are working
├── check_phrase.py        # Finds pages that contain a given phrase
├── show_page.py           # Prints the text of one PDF page
├── debug_retrieval.py     # Shows what the retriever returns for a question
├── check_scores.py        # Prints reranker scores for in-scope and out-of-scope questions
├── requirements.txt       # Main environment
├── requirements-ragas.txt # Separate environment for RAGAS
├── ragas_answers_cache.json   # Saved answers and passages for the 20 answerable questions
├── evaluation_results_before_threshold.csv  # Keyword evaluation before the threshold
└── docs/screenshots/      # Screenshots used in this README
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

### Keyword and page evaluation

```powershell
python evaluate.py
```

This runs the 25 test questions and writes `evaluation_results.csv`. The questions are in three groups:

- `hand_checked` (14 questions): checked by reading the pages
- `phrase_search` (6 questions): expected pages come from a keyword search of the PDF
- `unanswerable` (5 questions): topics the book does not cover, which should be refused

  <img width="1275" height="780" alt="image" src="https://github.com/user-attachments/assets/c7c49b48-8d33-4b9d-88a7-746ef252c311" />


### RAGAS scoring

RAGAS needs its own environment because its packages conflict with the main one. There are two steps.

**Step A (main venv):** Generate the answers and save them with their retrieved passages. This needs `chroma_db`.

```powershell
.\venv\Scripts\Activate.ps1
python -c "import ragas_eval; ragas_eval.generate_answers()"
```

This is already saved in `ragas_answers_cache.json`, so you can skip this step if the file is present.

**Step B (ragas-venv):** Score the saved answers. This does not open `chroma_db`.

```powershell
py -3.11 -m venv ragas-venv
.\ragas-venv\Scripts\Activate.ps1
python -m pip install -r requirements-ragas.txt
python ragas_eval.py
```

Ollama must be running, because the judge model is also llama3.1:8b. Set `LIMIT = 2` in `ragas_eval.py` for a quick test of 2 questions, or `LIMIT = None` for all 20. A full run takes about 3.5 to 4 hours on CPU.

The metrics are faithfulness, answer relevancy, context precision, and context recall. They score only the 20 answerable questions.

## Results

### Keyword evaluation (before the threshold)

Results from `evaluation_results_before_threshold.csv`:

| Measure | Result |
|---|---|
| Overall answerability (25 questions) | 21/25 (84%) |
| Answerable questions answered correctly | 16/20 |
| Unanswerable questions refused | 5/5 |
| hand_checked: expected page found | 13/14 (93%) |
| hand_checked: citations point to retrieved pages | 12/14 |
| phrase_search: expected page found | 5/6 (83%) |

### Keyword evaluation (with threshold 0.50)

*To be added after running `python evaluate.py` with `MIN_RELEVANCE_SCORE = 0.50`.* The expected change: the FIFA World Cup and Australia capital questions show no retrieved pages. Answerable results should not change.


Threshold	Overall	Hand-checked hit	Phrase-search answerable	Unanswerable	FIFA / Australia
None (0.0)	21/25	13/14 (93%)	3/6	5/5	Passages retrieved, refused by model
0.50	21/25	12/14 (86%)	2/6	5/5	None
0.10	22/25	14/14 (100%)	3/6	5/5	None


At 0.50, pages 237 and 238 fell below the cutoff, which explains the lost social democracy and fundamental rights passages. At 0.10 they are back. I haven't checked their exact scores, so that explanation is an inference from the results.

What 0.10 actually does: It removes only near-zero passages, which here means the two clearly off-topic questions. The other unanswerable questions (smartphones, cryptocurrency, climate) still retrieve passages with scores of 0.66 to 0.78, and the model refuses them. The README should describe the threshold that way.

Check these before the manual review

Q11 (published volumes): The answer has "z" artefacts from the PDF, lists volumes that differ from the earlier run, and gives no page citation. Check pages 9 and 512. If the list is wrong, record it as a faithfulness failure. It is probably best described as a known weakness in the README.
Q20 (fundamental rights): The quote "rights are protected not by law but by the social and moral conscience of society" may not be verbatim. Compare it with page 237. If the wording differs, mark faithfulness NO.
Q1 (social democracy): Check the sentences quoted from page 237 against the book. The answer is now different from the one in your demo video.
Q5 (Ranade conflict): Still wrong. The answer says "political reform or social reform," but the book says political freedom or moral fiber. Mark faithfulness NO.
Q15 (caste system): Check that the "negative thing... prohibiting intermarriage" sentence is on page 64.


### RAGAS

*Full run pending.* The scoring pipeline has run on 2 questions and works. That run is a pipeline check only and is not reported as a result.

<img width="1265" height="689" alt="RAGA eval SS" src="https://github.com/user-attachments/assets/4c38caed-b069-42b7-ac12-a9b92191a580" />


### Manual review

*Pending.* Faithfulness (yes/no) and relevance (1 to 5) are to be filled in `evaluation_results.csv` for the 20 answerable questions.

## How retrieval works

The question goes through several steps:

1. Semantic search (ChromaDB) and keyword search (BM25) each return candidate passages.
2. Reciprocal rank fusion merges the two lists.
3. FlashRank reranks the merged list.
4. Passages below the 0.50 threshold are dropped. If none remain, the app refuses.
5. Passages that contain a phrase from the question word for word move to the top.
6. The top passages go to the local LLM with a prompt that requires answers from those passages only.

Semantic search alone missed the pages on "social democracy" (pages 237 and 238). The phrase boost fixed that.

## Known issues and limitations

- **Birth and death dates (page 2)** are not retrieved for the question "When was Dr. Ambedkar born and when did he die?". This is a known retrieval miss.
- **Ranade answer wording:** one answer says "political reform or social reform". The book says "political freedom or strong moral fiber". Marked as not faithful in manual review.
- **Missing citation:** the list of published volumes is correct, but the answer gives no page number.
- **Small test set:** 25 questions show a baseline, not general accuracy.
- **Keyword lists are a proxy**, not verified answer keys.
- **Threshold tuning:** the 0.50 threshold was chosen after looking at scores for these same 25 questions, so its results are optimistic.
- **Judge model:** RAGAS uses the same local llama3.1:8b as the answering model, which may score its own answers too generously.
- **Page numbers:** citations use PDF page numbers. Printed book page numbers differ (printed page 223 is PDF page 237).
- **Phrase-search reference answers** were written from keyword lists, not read in full.

## Troubleshooting

| Error | Cause and fix |
|---|---|
| `No module named 'langchain_community.chat_models.vertexai'` in `venv` | RAGAS was imported in the main environment. RAGAS should only run in `ragas-venv`. |
| `KeyError: '_type'` from chromadb | `chroma_db` was made by a newer ChromaDB. Don't open it from `ragas-venv`. Generate answers in `venv` first. |
| `Failed building wheel for chroma-hnswlib` | Python 3.12 was used. Recreate `ragas-venv` with `py -3.11`. |
| `pyarrow requires NumPy 2.0` | `requirements-ragas.txt` pins `pyarrow<20` and `datasets<4`. Reinstall from that file. |
| Connection refused on port 11434 | Ollama is not running. Start it from the Start menu. |
| Activation script blocked | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and answer `Y`. |
| "Failed to send telemetry event" | Harmless warning from ChromaDB. Ignore it. |

## Source document

Dr. Babasaheb Ambedkar: Writings and Speeches, Volume 1. Published by the Dr. Ambedkar Foundation, Ministry of Social Justice & Empowerment. The PDF is not included in this repository.
