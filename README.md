# RAG-Based QA Assistant

A specialized RAG pipeline to query the Argentine Civil Code (specifically the Marriage/Matrimonio articles).

I built this to test a complete MLOps loop using LangChain, ChromaDB, and MLflow, with a focus on observability via Langfuse. The idea was to move beyond a simple "chat with pdf" and implement proper chunking strategies and experiment tracking.

## Architecture Diagram

```mermaid
graph LR
    User[User Question] --> Chain
    subgraph "RAG Pipeline"
        Chain --> Retriever[ChromaDB]
        Retriever --> Prompt
        Prompt --> LLM[GPT-4o-mini]
    end
    LLM --> Answer
    
    subgraph "Ops & Tracking"
        Chain -.-> Langfuse[Langfuse Traces]
        Chain -.-> MLflow[MLflow Metrics]
    end
```


## The Stack:
- Orchestration: LangChain (LCEL) because it's clean and easy to chain.
- Vector Store: ChromaDB (running in-memory for simplicity, can be swapped for Docker).
- Embeddings: text-embedding-3-small (cheap and fast).
- LLM: gpt-4o-mini (good balance of reasoning vs cost for this task).
- Tracking: MLflow for experiment reproducibility and hyperparameter grid search; Langfuse for production observability and step-by-step trace capture.

## Getting Started

Start with the experiment notebook to understand the full pipeline:

```bash
jupyter notebook notebooks/rag_experiment.ipynb
```

This walks through document ingestion, RAG chain setup, and the evaluation methodology.

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional (falls back to stub if not provided)
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Run the Pipeline

**Single Query:**
```bash
python main.py query "¿Qué es el matrimonio?"
```

**Interactive Mode:**
```bash
python main.py interactive
```

**Run MLflow Experiments:**
```bash
python main.py experiment
```

**View MLflow UI:**
```bash
mlflow ui --backend-store-uri ./mlruns
```

**Web UI (Streamlit):**
```bash
streamlit run ui.py
```

## Components

### Document Ingestion (`src/ingestion.py`)

I avoided fixed-size chunking (e.g., "500 chars") because legal articles shouldn't be cut in half. I'm using `CharacterTextSplitter` with `## ARTÍCULO` as the separator - it splits on article headings and merges small consecutive articles up to `chunk_size` (800 chars). This keeps each article intact and groups related short articles (like Art. 401 + 402) while keeping long articles (like Art. 413 with 11 items) as standalone chunks. No embedding API calls needed for chunking.

### RAG Chain (`src/chain.py`)

LCEL chain composition:

```python
rag_chain = (
    RunnableParallel(
        context=retriever | format_docs,
        question=RunnablePassthrough(),
    )
    | prompt
    | llm
    | StrOutputParser()
)
```

| Component | Purpose |
|-----------|---------|
| `retriever \| format_docs` | Fetch relevant chunks from ChromaDB |
| `RunnableParallel` | Run context retrieval + pass question |
| `prompt` | Format context + question for LLM |
| `llm` | Generate answer (gpt-4o-mini) |
| `StrOutputParser()` | Extract string from LLM response |

### Observability (`src/observability.py`)

**With Langfuse credentials:**
- Full tracing in Langfuse dashboard
- Automatic LangChain callback integration

**Without credentials (stub fallback):**
- Logs traces to `traces.jsonl`
- Console output for debugging

**What Gets Logged:**
| Field | Description |
|-------|-------------|
| trace_id | Unique ID for correlation |
| question | User input |
| context | Retrieved chunks (truncated) |
| answer | LLM response |
| retrieval span | Duration + relevance scores + chunk counts |
| llm span | Duration + model + temperature |
| metadata | model, temperature, top_k, relevance_threshold (real per-run values) |

### MLflow Experiments (`src/experiment.py`)

Grid search over 4 configurations - varying `top_k` and `temperature` independently so we can actually tell which parameter drives the difference:

| Run | top_k | temperature | What it tests |
|-----|-------|-------------|---------------|
| k3_t0 | 3 | 0.0 | Baseline - focused retrieval, deterministic |
| k3_t03 | 3 | 0.3 | Same retrieval, slight creativity |
| k5_t0 | 5 | 0.0 | More context, deterministic |
| k5_t03 | 5 | 0.3 | More context + creativity |

Each run evaluates 27 questions with two scoring methods:
- **Indicator scoring** - fast substring matching (free, but can't tell configs apart when answers are paraphrased)
- **RAGAS** (LLM-as-judge) - faithfulness, answer relevancy, context recall, factual correctness

**Logged Parameters:** model_name, embedding_model, top_k, temperature, seed, relevance_threshold, chunk_method, chunk_size, chunk_overlap, corpus_size, prompt_version

**Logged Metrics:**
- `indicator_quality_score`, `quality_stdev`, `quality_ci_lower`, `quality_ci_upper` - indicator-based with 95% CI
- `ragas_faithfulness`, `ragas_answer_relevancy`, `ragas_context_recall`, `ragas_factual_correctness` - LLM-as-judge
- `avg_latency_ms` - end-to-end per question
- `avg_input_tokens`, `avg_output_tokens`, `avg_total_tokens` - cost tracking

**Artifacts:** `prompt_template.txt`, `evaluation_results.json`

---

## Production Thinking

### Quality & Metrics

The main risk with RAG in production is silent degradation - the system still returns answers, but they get worse and nobody notices until a user complains. This happens for a few reasons: the corpus gets updated but embeddings aren't re-indexed (stale chunks), users start asking about topics the corpus doesn't cover (the retriever returns "least bad" results instead of saying "I don't know"), or OpenAI pushes a minor model update that shifts embedding/generation behavior without warning. I'd set up a RAGAS faithfulness check on a sample of production queries (say 5-10% daily), and track the rolling average. A sustained drop below a threshold triggers an alert. This doesn't need to run in the hot path - a batch job that picks random traces from Langfuse and scores them overnight is enough.

Metrics I'd monitor:
- **Retrieval hit rate** - % of queries where at least one chunk passes the relevance threshold. If this drops, either the corpus changed or users are asking about new topics we don't cover.
- **P95 latency** - end-to-end response time. Spikes usually mean the LLM provider is having issues or we're sending too much context.
- **Token usage per query** - proxy for cost. Useful for spotting retrieval configs that pull in too many chunks.
- **Faithfulness score** (sampled) - are answers grounded in the retrieved context? This is the best single metric for hallucination detection.
- **Error rate** - failed API calls, timeouts, empty responses. Basic but easy to miss if you're only looking at quality.

### Incident Scenario

> After a release, token costs spike and users report worse answers.

First thing I'd do is compare the MLflow params of the current release vs the previous one - did `top_k`, `temperature`, or the prompt template change? A higher `top_k` or a longer prompt template directly explains a token spike. Then I'd pull a sample of recent Langfuse traces and check two things: are the retrieved chunks relevant (look at relevance scores), and is the LLM actually using them (run faithfulness on a few bad examples). If chunks are irrelevant, the retrieval config or embedding model changed. If chunks are fine but answers are bad, it's a prompt or model issue.

To mitigate quickly: roll back to the previous config (that's why we version everything in MLflow). If rollback isn't possible, lowering `top_k` is the fastest way to cut token costs while we investigate.

Preventative measures: (1) run the 27-question evaluation suite as a CI gate before any config change gets deployed - if RAGAS scores drop below the baseline, the release is blocked; (2) set up a cost alert on daily token spend so spikes get caught in hours, not days.

---