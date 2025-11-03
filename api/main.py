import os
import asyncio
import time
import httpx
from fastapi import FastAPI, BackgroundTasks, HTTPException
from contextlib import asynccontextmanager
from typing import List, Dict, Any
from api.models import (
    IngestRequest, IngestResponse,
    QueryRequest, QueryResponse, QueryMetricsModel, Source,
    BatchQueryRequest, BatchQueryAsyncResponse, BatchQuerySyncResponse,
    ErrorResponse
)
from core.ingestion import IngestionMetrics, run_ingestion_pipeline
from core.query import QueryMetrics, init_query_pipeline, run_query_pipeline

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
rag_pipeline: Dict[str, Any] = {}

async def call_webhook(url: str, data: Dict[str, Any]):
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json=data, timeout=30.0)
            response.raise_for_status()
            print(f"[*] Webhook call to {url} successful (Status: {response.status_code})")
    except httpx.RequestError as e:
        print(f"[!] Webhook call failed: {e}")
    except Exception as e:
        print(f"[!] An unexpected error occurred during webhook call: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[*] Server startup: Initializing RAG pipeline...")
    
    retriever, generation_chain = init_query_pipeline()
    
    if not retriever or not generation_chain:
        print("[!] FATAL ERROR: Could not initialize RAG pipeline. Exiting.")
    else:
        rag_pipeline["retriever"] = retriever
        rag_pipeline["generation_chain"] = generation_chain
        print("[*] Server startup: RAG pipeline loaded successfully.")
    
    yield
    
    print("[*] Server shutdown.")
app = FastAPI(
    title="TransFi RAG API",
    description="API for ingesting website data and answering questions.",
    lifespan=lifespan
)
async def background_ingest_task(urls: List[str], callback_url: str):
    print(f"[*] Background Ingestion: Starting task for {len(urls)} URLs...")
    metrics = IngestionMetrics()
    
    try:
        if not urls:
            metrics.errors.append("No URLs provided.")
            metrics.stop()
        else:
            base_url = urls[0] 
            await run_ingestion_pipeline(base_url, metrics)
        
        print("[*] Background Ingestion: Task complete. Calling webhook...")
        await call_webhook(callback_url, data={"metrics": metrics.to_dict()})
        
    except Exception as e:
        print(f"[!] Background Ingestion: Task failed: {e}")
        metrics.errors.append(str(e))
        metrics.stop()
        await call_webhook(callback_url, data={"error": str(e), "metrics": metrics.to_dict()})

async def background_batch_query_task(questions: List[str], callback_url: str):
    print(f"[*] Background Batch Query: Starting task for {len(questions)} questions...")
    retriever = rag_pipeline.get("retriever")
    generation_chain = rag_pipeline.get("generation_chain")
    
    if not retriever:
        await call_webhook(callback_url, data={"error": "Pipeline not initialized."})
        return

    async def run_single_query(q):
        metrics = QueryMetrics()
        output, metrics_dict = await run_query_pipeline(retriever, generation_chain, q, metrics)
        return {"question": q, "response": output, "metrics": metrics_dict}

    # Run all queries concurrently
    tasks = [run_single_query(q) for q in questions]
    results = await asyncio.gather(*tasks)
    
    print(f"[*] Background Batch Query: Task complete. Calling webhook...")
    await call_webhook(callback_url, data={"results": results})
@app.post(
    "/api/ingest",
    response_model=IngestResponse,
    summary="Trigger async ingestion"
)
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(
        background_ingest_task,
        request.urls,
        str(request.callback_url)
    )
    
    return IngestResponse(message="Ingestion started")

@app.post(
    "/api/query",
    response_model=QueryResponse,
    summary="Ask a single RAG question"
)
async def query(request: QueryRequest):
    retriever = rag_pipeline.get("retriever")
    generation_chain = rag_pipeline.get("generation_chain")

    if not retriever or not generation_chain:
        raise HTTPException(
            status_code=503, 
            detail="RAG pipeline is not initialized. Please wait or check server logs."
        )

    metrics = QueryMetrics()
    
    try:
        final_output, metrics_dict = await run_query_pipeline(
            retriever,
            generation_chain,
            request.question,
            metrics
        )
        
        return QueryResponse(
            answer=final_output["answer"],
            sources=final_output["sources"],
            metrics=metrics_dict
        )
    except Exception as e:
        print(f"[!] Error during query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/api/query/batch",
    summary="Ask multiple questions (sync or async)"
)
async def query_batch(request: BatchQueryRequest, background_tasks: BackgroundTasks):
    if request.callback_url:
        background_tasks.add_task(
            background_batch_query_task,
            request.questions,
            str(request.callback_url)
        )
        return BatchQueryAsyncResponse(message="Batch query processing started")
    
    else:
        retriever = rag_pipeline.get("retriever")
        generation_chain = rag_pipeline.get("generation_chain")
        
        if not retriever or not generation_chain:
            raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
        
        async def run_single_query(q):
            metrics = QueryMetrics()
            output, metrics_dict = await run_query_pipeline(retriever, generation_chain, q, metrics)
            return QueryResponse(
                answer=output["answer"],
                sources=output["sources"],
                metrics=metrics_dict
            )
        tasks = [run_single_query(q) for q in request.questions]
        results = await asyncio.gather(*tasks)
        total_cost = sum(r.metrics.estimated_cost_usd for r in results)
        total_latency = sum(r.metrics.total_latency_seconds for r in results)
        
        agg_metrics = {
            "total_questions": len(results),
            "total_estimated_cost_usd": total_cost,
            "total_processing_time_seconds": total_latency 
        }
        
        return BatchQuerySyncResponse(results=results, aggregate_metrics=agg_metrics)

if __name__ == "__main__":
    print("[*] Running in debug mode. Use 'uvicorn api.main:app --port 8000' for production.")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)