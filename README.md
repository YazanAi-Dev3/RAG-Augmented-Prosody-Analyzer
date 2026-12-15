<div align="center">

# ArabPoet — RAG-Augmented Arabic Prosody Analyzer

### Multi-task deep learning for classical Arabic poetry: meter, rhyme, and metrical-anomaly detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-AraBERT_MTL-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-Poetry_RAG-DC244C)](https://qdrant.tech)
[![Gemini](https://img.shields.io/badge/Gemini-Fallback_Layer-4285F4?logo=google&logoColor=white)](https://aistudio.google.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A 3,000+ line production microservice that analyzes classical and modern Arabic poetry — predicting the meter (البحر), the rhyme (القافية), and detecting metrical breaks (الكسر العروضي) — combining a triple-head AraBERT model, automatic diacritization, a local poetry RAG knowledge base, and an LLM fallback layer.**

</div>

---

## Why This Is a Hard Problem

Arabic prosody depends on **phonetic patterns encoded in diacritics (tashkeel)** — marks that most real-world text omits. A correct system therefore has to (1) restore diacritics, (2) reason at character level rather than word level, and (3) distinguish deliberate poetic variation from actual metrical errors. This project implements all three.

---

## System Architecture

```mermaid
flowchart TD
    REQ["POST /analyze { verses }"] --> DIA["Automatic Diacritization Service<br/>CATT character-level transformer<br/>(encoder-decoder + custom tokenizer)<br/>app/services/diacritizer.py + catt_core/"]

    DIA --> MTL["Triple-Head MTL Model (AraBERT v02 shared encoder)"]

    subgraph HEADS["Multi-task heads"]
        MTL --> M1["Meter branch<br/>Bi-LSTM + attention<br/>classifies the Khalilian meter"]
        MTL --> M2["Anomaly branch<br/>Conv1D + LSTM<br/>detects metrical breaks"]
        MTL --> M3["Rhyme branch<br/>convolutional head over<br/>verse-tail characters"]
    end

    M1 --> AGG["Structural analyzer<br/>app/services/structural_analyzer.py"]
    M2 --> AGG
    M3 --> AGG

    AGG --> CONF{"Confident?"}
    CONF -- "yes" --> RESP["Structured JSON response<br/>meter · rhyme · anomalies"]
    CONF -- "ambiguous" --> RAG["Poetry RAG engine<br/>BGE-M3 embeddings · local Qdrant<br/>collection: arab_poetry_db"]
    RAG --> LLM["Local Qwen LLM service"]
    LLM -. "fallback" .-> GEM["Gemini fallback layer<br/>app/services/gemini_fallback.py"]
    GEM --> RESP
    LLM --> RESP
```

---

## Model & Training Highlights (training notebook included)

- **Character-level bifurcated encoding** — captures the morphological/phonetic nuances that word embeddings destroy.
- **Synthetic anomaly injection** — a data-augmentation pipeline that intelligently mutates diacritics and characters to simulate natural rhythmic breaks, generating labeled training data for the anomaly branch.
- **Capped stratified sampling** — controls severe class imbalance across meters (e.g. الطويل dominates classical corpora).
- **PCGrad (Projecting Conflicting Gradients)** — wraps the optimizer to force orthogonal gradient updates and stop the three task heads from destructively interfering.
- **Dynamic MTL focal loss** — homoscedastic-uncertainty weighting combined with focal loss balances the three tasks by difficulty during training.
- **Multi-GPU training** — `torch.nn.DataParallel` with tuned DataLoaders (`pin_memory`, `prefetch_factor`).

Full pipeline: [`structural-analysis-pipeline-arabpoet.ipynb`](structural-analysis-pipeline-arabpoet.ipynb)

---

## Service Components (all in this repo)

| Component | Path | What It Does |
|---|---|---|
| FastAPI microservice | `arab_poet_microservice/app/` | layered app: routes / schemas / services / core config |
| **CATT diacritizer** | `app/services/catt_core/` + `diacritizer.py` | full character-level Arabic tashkeel transformer (encoder-decoder, custom tokenizer) restoring diacritics before analysis |
| Structural analyzer | `app/services/structural_analyzer.py` | runs the MTL model and assembles verse-level verdicts |
| **Poetry RAG engine** | `app/services/rag_engine.py` | BGE-M3 embeddings in a local Qdrant collection; self-builds the DB from `data/poetry_rag_db.json` on first run |
| Local LLM service | `app/services/local_llm.py` | Qwen-based local reasoning for ambiguous inputs |
| Gemini fallback | `app/services/gemini_fallback.py` | cloud fallback when local inference is not confident |
| Gradio MVP | `arab_poet_microservice/gradio_mvp/` | interactive UI layered with its own database / repository / security modules |

---

## Getting Started

### Prerequisites

- Python 3.10+, PyTorch, Transformers, FastAPI, Uvicorn
- **Ollama** running locally for the RAG reasoning layer (`ollama pull qwen:8b`, matching `LOCAL_LLM_MODEL` in `app/core/config.py`)

### Configuration (`.env`)

Settings are loaded via `pydantic-settings` in `arab_poet_microservice/app/core/config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | `""` | API key for the cloud fallback layer (`gemini_fallback.py`) |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `LOCAL_LLM_MODEL` | `qwen:8b` | Local LLM used for RAG-augmented generative analysis |
| `CONFIDENCE_THRESHOLD` | `0.75` | Confidence floor below which generative tasks route to Gemini fallback |
| `EMBEDDING_MODEL_PATH` | `models/bge-m3` | Local BGE-M3 embedding model path |
| `QDRANT_STORAGE_PATH` | `local_qdrant_db` | Local Qdrant storage directory |

### Run the microservice

```bash
pip install -r requirements.txt

cd arab_poet_microservice/app
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Run the Gradio interface

```bash
python gradio_app.py
# open http://localhost:7860
```

> **Artifacts not stored in the repository:** model weights (train via the included notebook, or place acquired weights as configured in `app/core/config.py`) and the RAG corpus `data/poetry_rag_db.json`, which `rag_engine.py` reads on first run to build the local Qdrant collection. Supply your own poetry corpus in that path — the meter/rhyme/anomaly model runs without it; only the RAG fallback layer needs it.

---

## API

**`POST /analyze`** — accepts a `PoemAnalysisRequest` (`poem_text` min 10 chars, `task`: `meter | rhyme | errors | explanation_simple | explanation_detailed | theme | question | all`, `is_full_poem`, optional `question`) and returns a `PoemAnalysisResponse`. Generative tasks run through local Qwen + Qdrant RAG first (`source: "local_qwen_rag"`) and fall back to Gemini (`source: "gemini_fallback"`) when confidence drops below `CONFIDENCE_THRESHOLD` (`0.75`).

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "poem_text": "قفا نبك من ذكرى حبيب ومنزل ... بسقط اللوى بين الدخول فحومل",
    "task": "all",
    "is_full_poem": false
  }'
```

```json
{
  "model_version": "ArabPoet-v1.0",
  "results": {
    "meter": { "result": "الطويل", "confidence": 0.94, "fail": false, "source": "local_model" },
    "rhyme": { "result": "اللام", "confidence": 0.91, "fail": false, "source": "local_model" },
    "errors": { "result": "سليم", "confidence": 0.05, "fail": false, "source": "local_model" },
    "explanation": { "result": "...", "confidence": 0.82, "fail": false, "source": "local_qwen_rag" },
    "theme": { "result": "...", "confidence": 0.82, "fail": false, "source": "local_qwen_rag" }
  },
  "overall_confidence": 0.89,
  "overall_fail": false
}
```

---

## Evaluation Status

Training runs, loss curves, and validation checks live in [`structural-analysis-pipeline-arabpoet.ipynb`](structural-analysis-pipeline-arabpoet.ipynb). Formal held-out accuracy/F1 benchmark tables per head (meter, rhyme, anomaly), end-to-end latency measurements, and an automated `pytest` suite are not yet published in this README.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Encoder | AraBERT v02 (shared MTL backbone) |
| Heads | Bi-LSTM + attention · Conv1D + LSTM · CNN rhyme head |
| Diacritization | CATT character-level transformer |
| Retrieval | Sentence-Transformers BGE-M3 + Qdrant (local, self-building) |
| LLM layer | local Qwen + Gemini fallback |
| Serving | FastAPI + Uvicorn + Pydantic · Gradio MVP |
| Training | PyTorch, PCGrad, uncertainty-weighted focal loss, DataParallel |

---

## License

MIT — see [LICENSE](LICENSE).
