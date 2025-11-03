# TransFi RAG Q&A System

This project is a complete, asynchronous-first Retrieval-Augmented Generation (RAG) system built to answer questions about TransFi's products and solutions.

The system is delivered in two parts:
1.  **Part 1:** A set of standalone CLI scripts for data ingestion and querying.
2.  **Part 2:** A full FastAPI service that wraps the core RAG logic into an async API with background tasks and webhook support.

## Features

* **Async-first Architecture:** Uses `asyncio`, `aiohttp`, and `httpx` for non-blocking I/O in both scraping and API calls.
* **Advanced RAG Pipeline:** Implements a "Retrieve-then-Rerank" strategy.
    * **Content-Aware Chunking:** Uses `HTMLHeaderTextSplitter` to create semantically meaningful chunks based on HTML header tags.
    * **Advanced Re-ranking:** Uses the Cohere Rerank API to increase relevance and provide more accurate context to the LLM.
* **Production-Ready API:** A FastAPI server that handles heavy workloads using `BackgroundTasks` and `lifespan` model loading.
* **Webhook Callbacks:** Asynchronous tasks (ingestion, batch queries) notify a separate service on completion.
* **Full Instrumentation:** All queries report detailed metrics, including latency, token counts, and estimated cost.

## Tech Stack

* **Core Logic:** Python, LangChain
* **API:** FastAPI, Uvicorn, Pydantic
* **Scraping:** `aiohttp`, `BeautifulSoup4`
* **Models & Services:**
    * **LLM:** Groq (Llama 4 Maverick)
    * **Embeddings:** GravixLayer
    * **Re-ranking:** Cohere
* **Vector Store:** FAISS (local)
* **Async HTTP:** `httpx`

## Project Structure

The project is designed with a clean, layered architecture to ensure zero code duplication.

* `/core`: **Logic Layer.** Contains all the core RAG logic (ingestion, query, embeddings). This layer is stateless and knows nothing about APIs or CLIs.
* `/api`: **Presentation Layer.** The FastAPI server. It handles HTTP requests, validates data with Pydantic, and calls the `core` logic.
* `/scripts`: **Runners.** Contains the Part 1 CLI scripts (`ingest.py`, `query.py`) and the Part 2 utility scripts (`webhook_receiver.py`).
* `/data`: Stores the raw HTML and cleaned text from the scraper.
* `/faiss_index`: Stores the generated FAISS vector index.

---

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone ...
    cd Transfi_Rag
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: .\venv\Scripts\activate
    ```

3.  **Install all dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Create your Environment File:**
    Create a file named `.env` in the root of the project and add your API keys:
    ```ini
    # .env
    GRAVIXLAYER_API_KEY="your-gravix-key-here"
    GROQ_API_KEY="your-groq-key-here"
    COHERE_API_KEY="your-cohere-key-here"
    ```

---

## Part 1: Standalone CLI Scripts

This demo shows the core RAG logic running from the command line.

### Flow 1: Data Ingestion

This script scrapes the website, builds the advanced HTML chunks, generates embeddings, and saves the FAISS index locally.

1.  **Clear the old index (if any):**
    ```bash
    # On macOS/Linux
    rm -rf faiss_index
    # On Windows
    rmdir /s /q faiss_index
    ```

2.  **Run the ingestion script:**
    ```bash
    python scripts/ingest.py --url "[https://www.transfi.com](https://www.transfi.com)"
    ```

**Sample Output:**
[*] Initialized GravixEmbeddings with model: nomic-ai/nomic-embed-text:v1.5 [1] Fetching base URL: https://www.transfi.com [2] Found 17 initial product/solution pages

[Round 1] Scraping 17 pages... [+] Scraped: https://www.transfi.com/solutions/web3-native-businesses-payment ... [3] Starting data ingestion... [+] Chunking content based on HTML headers... [+] Created 1093 chunks from 16 pages [+] Total tokens: 79,019 [4] Generating embeddings (async batched)... [+] Processing batch 1/22 ... [+] Embedding generation complete in 52.2s [5] Building FAISS index... [+] Indexing complete in 0.3s [+] FAISS index saved to 'faiss_index' directory

============================================================ === Ingestion Metrics ===
Total Time: 55.6s Pages Scraped: 16 Pages Failed: 1 Total Chunks Created: 1093 Total Tokens Processed: 79,019 Embedding Generation Time: 52.2s Indexing Time: 0.3s Average Scraping Time per Page: 0.08s Errors: ['Failed to fetch: https://www.transfi.com/solutions/gaming-businesses-payment']

### Flow 2: Querying

This script loads the `faiss_index` and runs the advanced "Retrieve-then-Rerank" pipeline.

1.  **Run a single question:**
    ```bash
    python scripts/query.py --question "What is BizPay?"
    ```

2.  **Run a batch of questions concurrently:**
    First, create a `questions.txt` file:
    ```text
    What is BizPay?
    How do payouts work?
    What solutions do you offer for startups?
    ```
    Then, run the script:
    ```bash
    python scripts/query.py --questions questions.txt --concurrent
    ```

**Sample Output (Single Query):**
Question: What is BizPay? Answer: BizPay is a payment processing solution that offers flexible architecture, supporting 300+ payment options across 100+ countries and 40+ currencies, with features like real-time collections and payouts, and modular configurations for customization and scalability.

https://www.transfi.com/products/bizpay

Sources:

TransFi Bizpay – Send and Receive Money Globally with Ease - https://www.transfi.com/products/bizpay Snippet: "BizPay is easy to integrate with comprehensive APIs, SDKs, and documentation..."

Metrics: Total Latency: 1.8s Retrieval Time: 1.0s Rerank Time: 0.4s LLM Time: 0.4s Documents Retrieved: 20 (pre-rerank) Documents Reranked: 3 (post-rerank) Documents Used in Answer: 1 Input Tokens: 388 Output Tokens: 76 Estimated Cost: $0.000123


---

## Part 2: FastAPI Service

This demo shows the RAG system running as a 3-component web service.

### 3-Terminal Run Plan

#### 🖥️ Terminal 1: Start the Webhook Receiver

This server will listen on port `8001` for the ingestion and batch query callbacks.

```bash
python scripts/webhook_receiver.py --port 8001
Expected Output: [*] Starting webhook receiver on http://localhost:8001/webhook INFO: Uvicorn running on http://0.0.0.0:8001 (Press CTRL+C to quit)

🗄️ Terminal 2: Start the Main API Server
This server will run on port 8000 and will load all the RAG models (Embeddings, Reranker, LLM) on startup.

Bash

uvicorn api.main:app --host 0.0.0.0 --port 8000
Expected Output (wait for this):

INFO:     Started server process [12345]
INFO:     Waiting for application startup.
[*] Server startup: Initializing RAG pipeline...
[*] Initialized GravixEmbeddings with model: nomic-ai/nomic-embed-text:v1.5
[*] Loading FAISS index...
[*] Initializing Cohere Rerank...
[*] RAG components (with Cohere Rerank) initialized.
[*] Query Pipeline Initialized Successfully.
[*] Server startup: RAG pipeline loaded successfully.
INFO:     Application startup complete.
INFO:     Uvicorn running on [http://0.0.0.0:8000](http://0.0.0.0:8000) (Press CTRL+C to quit)
🧑‍💻 Terminal 3: Run the Test Client
Once the API server is ready, run the test_client.py script. This will test all query endpoints. (Note: ingestion is commented out by default in the test client to prevent re-scraping).

Bash

python test_client.py
Expected Flow & Output
Terminal 3 (Client) will show: The client gets immediate responses from the synchronous endpoints and the async batch endpoint.

>>> [Test 2: POST /api/query] (Single Query)
--- Full Response from /api/query ---
{
  "answer": "BizPay is a payment processing solution...",
  "sources": [...],
  "metrics": {...}
}
-------------------------------------

>>> [Test 3: POST /api/query/batch] (Synchronous Batch)
--- Full Response from /api/query/batch (Sync) ---
{
  "results": [
    { "answer": "TransFi offers tailored payment solutions...", ... },
    { "answer": "TransFi's Payouts product allows...", ... }
  ],
  "aggregate_metrics": {...}
}
--------------------------------------------------

>>> [Test 4: POST /api/query/batch] (Asynchronous Batch)
--- Immediate Response from /api/query/batch (Async) ---
{
  "message": "Batch query processing started"
}
--------------------------------------------------------
>>> Check Terminal 1 (webhook_receiver) for batch query results...
Terminal 1 (Webhook) will show: A few moments later, the webhook receiver receives the payload from the server's background task.

--- Webhook Received at 2025-11-03 02:50:30 ---
{
  "results": [
    {
      "question": "What is the Ramp Widget?",
      "response": {
        "answer": "The Ramp Widget is a tool that simplifies workflows...",
        "sources": [...]
      },
      "metrics": {...}
    },
    {
      "question": "What currencies does TransFi Wallet support?",
      "response": {
        "answer": "I'm sorry, I don't have that information.",
        "sources": [...]
      },
      "metrics": {...}
    }
  ]
}
----------------------------------------
INFO:     127.0.0.1:29798 - "POST /webhook HTTP/1.1" 200 OK