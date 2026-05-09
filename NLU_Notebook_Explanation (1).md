# 🧠 Advanced NLU Document AI v2.0 — Full Explanation
### Includes RAG Module (Section 14) — Final Working Version

---

## Part 1 — Project Overview

This notebook is a **local, production-grade Natural Language Understanding (NLU) pipeline** that can read almost any document (PDF, DOCX, TXT, or scanned image), and then run a suite of AI tasks on it — entirely on your own machine with no cloud API keys required.

### The 6 major parts at a glance

| Part | Sections | What it does |
|------|----------|--------------|
| **Infrastructure** | 0–3 | Environment diagnostics, dependency installation, imports, typed configuration |
| **Document Ingestion** | 4–5 | Text extraction from PDF/DOCX/TXT/images + OCR fallback; smart token-aware chunking |
| **Language Tasks** | 6–10 | Summarisation, Translation, NER, Keyword extraction, Extractive Q&A |
| **Export** | 11 | Save all results to JSON, TXT, and DOCX |
| **Orchestration** | 12 | Single `run_pipeline()` call that runs all tasks end-to-end |
| **UI + RAG** | 13–14 | Interactive Jupyter widget; Retrieval-Augmented Generation module |

### Key design principles

- **Lazy loading** — models are only downloaded when first called, so unused features cost nothing
- **Unified config** — every tuning knob lives in `NLUConfig` (Section 3); change once, affects everything
- **Token-safe chunking** — every model gets text in windows that respect its token limit, with overlap to avoid cutting context
- **Graceful degradation** — optional components (GLiNER, Tesseract, PaddleOCR) are skipped rather than crashing if not installed

---

## Part 2 — Detailed Section-by-Section Explanation

---

### Section 0 — Environment Check

**Purpose:** Diagnose the system before installing anything — catches problems early.

**What it checks:**
- Python version and platform
- On Windows: presence of `vcruntime140.dll` (required by PyTorch) and CUDA path conflicts
- NumPy version (v2.x breaks PyTorch on Windows — must stay on 1.x)
- Whether PyTorch imports cleanly

**Why it matters:** PyTorch installation on Windows is fragile. Running this cell first tells you exactly what is wrong before wasting time on a broken install.

---

### Section 1 — Installation

**Purpose:** Install all required and optional packages in the correct order.

**Strategy — 6-step sequence:**
1. Uninstall potentially conflicting packages (numpy, torch, pandas, pyarrow) to avoid version collisions
2. Install PyTorch 2.4.1 from the official CPU wheel index
3. Pin NumPy to 1.26.4 — the last version compatible with PyTorch on Windows
4. Install the core stack: Transformers, PyMuPDF, python-docx, Pillow, pandas, scikit-learn, ipywidgets, rich
5. Install fast tokenizers (Rust-based)
6. Install optional packages: GLiNER (NER) and pytesseract (OCR)

> ⚠️ **NumPy pinning is critical on Windows.** Installing pandas or other packages after step 3 can silently upgrade NumPy to 2.x, which breaks the PyTorch↔NumPy bridge and causes `RuntimeError: Numpy is not available`. If this happens, run `pip install numpy==1.26.4 --force-reinstall` and restart the kernel.

**After this cell:** the kernel must be restarted — Python loads native libraries at startup and cannot reload them mid-session.

---

### Section 2 — Imports & Verification

**Two code cells:**

**Cell 1 — Package status check:** Iterates through all expected packages and prints ✅/❌ for each.

**Required packages and what provides them:**

| Import name | pip package | Role |
|-------------|-------------|------|
| `numpy` | numpy==1.26.4 | Numerical arrays |
| `pandas` | pandas | DataFrames for NER display |
| `torch` | torch==2.4.1 | Deep learning backend |
| `transformers` | transformers | HuggingFace model hub |
| `fitz` | pymupdf | PDF text extraction |
| `docx` | python-docx | DOCX reading/writing |
| `PIL` | Pillow | Image handling for OCR |
| `sklearn` | scikit-learn | TF-IDF keyword extraction |
| `ipywidgets` | ipywidgets | Interactive UI widget |
| `tqdm` | tqdm | Progress bars |
| `gliner` | gliner | Zero-shot NER (optional) |
| `sentencepiece` | sentencepiece | Tokeniser for translation models |
| `accelerate` | accelerate | HuggingFace device mapping |
| `safetensors` | safetensors | Fast/safe model weight loading |

**Cell 2 — Actual imports:** Sets global constants used throughout the notebook:
- `DEVICE` — `"cuda"` if a GPU is found, otherwise `"cpu"`
- `DEVICE_ID` — `0` for GPU, `-1` for CPU (the format HuggingFace pipelines expect)
- `GLINER_OK` / `TESSERACT_OK` — boolean flags that gate optional features

---

### Section 3 — Unified Configuration (`NLUConfig`)

**Purpose:** One Python dataclass that holds every tunable parameter.

**Key parameter groups:**

| Group | Key parameters | Purpose |
|-------|---------------|---------|
| File input | `input_path` | Path to the document to process |
| Summarisation | `sum_model`, `sum_chunk_tokens`, `sum_max_new` | Which model, how to chunk, output length |
| Translation | `translation_models`, `default_translation` | Language pair models |
| NER | `ner_labels`, `ner_threshold` | Entity types and confidence cutoff |
| Keywords | `top_k_keywords`, `ngram_range` | How many keywords, n-gram range |
| Q&A | `qa_model`, `qa_max_answer_len` | Extractive QA model |
| OCR | `ocr_dpi`, `ocr_max_pages`, `ocr_sparse_threshold` | Image resolution, page limit |
| Output | `output_dir` | Where exported files are saved |

**Design benefit:** Edit `CFG` once and every subsequent call picks up the change automatically.

---

### Section 4 — Text Extraction

**Purpose:** Turn any supported file format into clean plain text.

**Supported formats:**

| Format | Primary method | Fallback |
|--------|---------------|---------|
| `.pdf` | PyMuPDF digital text | OCR if text is sparse (<300 chars) |
| `.docx` | python-docx paragraphs + tables | — |
| `.txt` / `.md` | Direct read with encoding detection | — |
| `.png` / `.jpg` / `.tif` | Tesseract or PaddleOCR | — |

**Smart OCR fallback:** After digital PDF extraction, if the result has fewer than `ocr_sparse_threshold` characters (default 300), OCR is tried automatically. Whichever result is longer is kept.

**`clean_text()` normalises the raw text:**
- Collapses horizontal whitespace
- Limits consecutive blank lines to 2
- Joins soft line-breaks (single newlines that break sentences)

**Return value of `extract_file()`:** A dict with `file_path`, `file_name`, `extension`, `method`, `raw_text`, `clean_text`, `characters`, and `words`.

---

### Section 5 — Smart Chunking

**Purpose:** Split text into windows that respect a model's token-length limit.

**`chunk_text()` approach:**
1. Loads and caches the actual tokeniser for the target model
2. Encodes the full text to token IDs
3. Slides a window of `max_tokens` tokens with `overlap` tokens of overlap
4. Decodes each window back to a string

Overlap ensures sentences straddling a boundary appear in both chunks and are never lost.

---

### Section 6 — Summarisation

**Default model:** `sshleifer/distilbart-cnn-12-6`. Alternatives via `CFG.sum_model`:
- `facebook/bart-large-cnn` — higher quality, slower
- `google/flan-t5-base` — instruction-following style

**Two-pass strategy for long documents:**
1. Chunk → summarise each chunk → collect partial summaries
2. Concatenate partials → one final summarisation pass

**Key generation parameters:** `no_repeat_ngram_size=3` prevents repetition; `length_penalty` controls output length preference.

---

### Section 7 — Translation

**Models:** Helsinki-NLP opus-mt family (MarianMT). Six pairs configured by default:

| Direction | Model |
|-----------|-------|
| English → Arabic | `opus-mt-en-ar` |
| Arabic → English | `opus-mt-ar-en` |
| English → French | `opus-mt-en-fr` |
| English → German | `opus-mt-en-de` |
| English → Spanish | `opus-mt-en-es` |
| English → Chinese | `opus-mt-en-zh` |

In `run_pipeline()`, the **summary** is translated by default rather than the full text — faster and usually more useful.

---

### Section 8 — Information Extraction & NER

**Pattern-based extraction (`extract_patterns()`):** Regex patterns for emails, URLs, phone numbers, dates, numbers, percentages, and currencies. Fast and deterministic, always runs.

**GLiNER zero-shot NER (`extract_ner()`):** Uses `urchade/gliner_mediumv2.1`. Accepts arbitrary label sets at inference time — no fine-tuning needed. Default labels: `person, organization, location, date, money, product, law, event, language`. Processes text in 400-word windows with deduplication across windows.

---

### Section 9 — Keyword Extraction (TF-IDF)

Splits the document into sentences, applies `TfidfVectorizer` with `ngram_range=(1,3)`, sums scores across sentences, returns the top-k phrases. `sublinear_tf=True` reduces the dominance of very frequent terms.

---

### Section 10 — Question Answering (Extractive)

**Model:** `deepset/roberta-base-squad2` — RoBERTa fine-tuned on SQuAD 2.0.

Finds the **exact span** in the document that answers a question. Context is processed in 350-word windows with 50-word overlap; answers are scored and deduplicated across windows.

**Contrast with RAG Q&A (Section 14):**

| | Extractive QA (Section 10) | RAG QA (Section 14) |
|-|---------------------------|---------------------|
| Answer type | Exact copied span | Freely generated sentence |
| Model family | Encoder-only (RoBERTa) | Encoder-decoder (T5) |
| Best for | Precise fact lookup | Explanatory answers |

---

### Section 11 — Export

Saves all pipeline results simultaneously to:
- **JSON** — full machine-readable output including all entity dicts
- **TXT** — human-readable plain-text report
- **DOCX** — formatted Word document with keyword and entity tables

All files are timestamped and saved to `CFG.output_dir`.

---

### Section 12 — Full Pipeline (`run_pipeline()`)

Single entry point orchestrating all steps in order:

1. Extract text
2. Summarise (optional)
3. Translate the summary (optional)
4. Extract regex patterns (always)
5. Run GLiNER NER (optional)
6. Extract TF-IDF keywords (optional)
7. Extractive Q&A if `questions=` provided (optional)
8. Export results (optional)

Every major step has a `do_*` boolean flag so steps can be mixed and matched freely.

---

### Section 13 — Interactive Widget

Point-and-click UI for Jupyter/Colab. Controls: file upload (PDF/DOCX/TXT), checkboxes for each feature, translation direction dropdown, and a Run button. Output streams into a widget area below.

---

### Section 14 — RAG (Retrieval-Augmented Generation) — Final Working Version

**Purpose:** Answer questions using dense vector retrieval + generative AI, producing fluent free-text answers grounded in the document.

#### Architecture

```
Document text
    └─► _word_chunks()  →  all-MiniLM-L6-v2 embed  →  FAISS IndexFlatIP
                                                               │
User question  ──► embed  ──► cosine (inner-product) search ──┘
                                    │
                           top-k passages assembled into prompt
                                    │
                          T5ForConditionalGeneration (flan-t5-base)
                                    │
                               Free-text answer
```

#### Models

| Role | Model | Notes |
|------|-------|-------|
| Embedder | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, MIT licence, fast |
| Vector index | `faiss-cpu` `IndexFlatIP` | Inner-product = cosine on L2-normed vectors |
| Generator | `google/flan-t5-base` | ~250MB, encoder-decoder, instruction-following |

#### Why T5 is loaded directly (not via pipeline)

Transformers 5.x removed `text2text-generation` as a pipeline task name. Using `pipeline('text2text-generation', ...)` raises `KeyError: Unknown task`. Switching to `pipeline('text-generation', ...)` also fails because `T5ForConditionalGeneration` is an encoder-decoder architecture, not a causal LM — Transformers 5 enforces this distinction strictly and rejects T5 with a warning listing only causal models as supported.

The solution is to load `T5ForConditionalGeneration` and its tokeniser directly using `from transformers import T5ForConditionalGeneration, AutoTokenizer` and call `model.generate()` manually. This bypasses all pipeline task-name checks and gives full control over generation parameters.

#### Key generation parameters in `_generate_answer()`

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `max_length` (tokeniser) | 1024 | Truncates very long prompts safely before encoding |
| `max_new_tokens` | 256 | Maximum answer length in tokens |
| `num_beams` | 4 | Beam search produces better answers than greedy decoding |
| `early_stopping` | True | Stop all beams as soon as EOS is reached |
| `no_repeat_ngram_size` | 3 | Prevents repetitive phrases in the output |
| `torch.no_grad()` | — | Disables gradient tracking for faster inference |

#### Global state variables

| Variable | Type | Purpose |
|----------|------|---------|
| `_rag_embedder` | SentenceTransformer | Cached embedding model |
| `_rag_generator` | T5ForConditionalGeneration | Cached generator model |
| `_rag_gen_tok` | AutoTokenizer | Cached T5 tokeniser (kept separate from generator) |
| `_rag_index` | faiss.IndexFlatIP | In-memory vector store |
| `_rag_chunks` | List[str] | Chunk strings in the same order as index vectors |

All five are `None` at startup and populated lazily on first use.

#### The 4 public functions

**`rag_build_index(text, verbose=True)`**
Chunks the document using `_word_chunks()` with 120-word windows and 20-word overlap — word-based rather than token-based because retrieval chunks need to be shorter and denser than summarisation chunks. Embeds all chunks with L2 normalisation, stores them in a FAISS flat inner-product index. Returns the number of indexed vectors. Calling again rebuilds the index from scratch.

**`rag_retrieve(query, top_k=4)`**
Embeds the query with the same model and normalisation, runs FAISS `search()`, and returns a list of dicts: `rank`, `score` (cosine similarity 0–1), and `text`.

**`rag_answer(question, top_k=4, verbose=True)`**
Retrieves top-k passages, assembles them into a structured prompt (`[Passage N] text … Question: … Answer:`), and calls `_generate_answer()`. Returns a dict with `question`, `answer`, and `passages`.

**`rag_answer_many(questions, top_k=4, verbose=True)`**
Convenience wrapper that calls `rag_answer()` for each question in a list and returns a list of result dicts.

#### `run_pipeline_rag()` — extended orchestration

Drop-in replacement for `run_pipeline()` with one extra parameter: `rag_questions`. Runs the original pipeline first (extraction, summarisation, translation, NER, keywords), then builds the FAISS index over the extracted text, runs RAG Q&A, and exports everything — including `rag_qa` results — together in one call.

#### Model download note

On first run, both models are downloaded from HuggingFace Hub and cached locally (~`~/.cache/huggingface/`). On Windows, network instability can interrupt this with `RuntimeError: Cannot send a request, as the client has been closed`. The fix is to pre-download using `snapshot_download()` with a generous timeout (120s), or to run the download from a Windows Command Prompt where retries are more robust. After caching, all subsequent loads are fully offline.

---

## Part 3 — Data Flow Summary

```
File on disk
    │
    ▼ Section 4 — extract_file()
 clean_text (str)
    │
    ├─► Section 5 — chunk_text()  ──► Section 6 — summarize()
    │                                         │
    │                                         ▼
    │                               Section 7 — translate()
    │
    ├─► Section 8 — extract_patterns()   (regex, always runs)
    ├─► Section 8 — extract_ner()        (GLiNER, optional)
    ├─► Section 9 — extract_keywords()   (TF-IDF, optional)
    ├─► Section 10 — answer_question()   (extractive, RoBERTa)
    └─► Section 14 — rag_build_index()
                          └─► rag_answer()
                                    │
                              results dict
                                    │
                             Section 11 — export_results()
                             → .json  .txt  .docx
```

---

## Part 4 — Known Issues & Fixes Applied

| Issue | Root cause | Fix applied |
|-------|-----------|-------------|
| `RuntimeError: Numpy is not available` | pandas install upgraded NumPy to 2.x, breaking the PyTorch C-level bridge | `pip install numpy==1.26.4 --force-reinstall` then kernel restart |
| `RuntimeError: Cannot send a request, as the client has been closed` | Network dropped during first HuggingFace model download on Windows | Pre-download via `snapshot_download()` with 120s timeout before running self-test |
| `KeyError: Unknown task text2text-generation` | Transformers 5.x removed this pipeline task name entirely | Load `T5ForConditionalGeneration` directly instead of via `pipeline()` |
| Generator returns empty answers | `pipeline('text-generation')` rejects T5 (encoder-decoder is not a causal LM) | Same fix — direct model loading with `model.generate()` and beam search |

---

## Part 5 — Quick Reference

```python
# ── Run original pipeline (extractive Q&A) ───────────────────────────────────
CFG.input_path = '/path/to/document.pdf'
results = run_pipeline(
    do_summary   = True,
    do_translate = True,
    do_ner       = True,
    do_keywords  = True,
    do_export    = True,
    questions    = ['What is the main topic?'],
)

# ── Run RAG pipeline (generative Q&A) ────────────────────────────────────────
results = run_pipeline_rag(
    rag_questions = ['What is the main finding?', 'Who are the authors?'],
    do_summary    = True,
    do_translate  = False,
    do_export     = True,
)

# ── Use RAG standalone (after running Section 14 cells) ──────────────────────
text = extract_file('/path/to/document.pdf')['clean_text']
rag_build_index(text)
answer = rag_answer('What are the key conclusions?')
print(answer['answer'])
for p in answer['passages']:
    print(f"  [{p['rank']}] score={p['score']:.3f}  {p['text'][:80]}…")
```
