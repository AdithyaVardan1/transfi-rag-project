from pydantic import BaseModel, HttpUrl
from typing import List, Optional, Dict, Any

class IngestRequest(BaseModel):
    urls: List[str]  
    callback_url: HttpUrl

class IngestResponse(BaseModel):
    message: str

class QueryRequest(BaseModel):
    question: str

class Source(BaseModel):
    id: int
    title: str
    url: str
    snippet: str

class QueryMetricsModel(BaseModel):
    total_latency_seconds: float
    retrieval_and_rerank_time_seconds: float
    llm_time_seconds: float
    post_processing_time_seconds: float
    documents_retrieved_post_rerank: int
    documents_used_in_answer: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    metrics: QueryMetricsModel

class BatchQueryRequest(BaseModel):
    questions: List[str]
    callback_url: Optional[HttpUrl] = None

class BatchQueryAsyncResponse(BaseModel):
    message: str

class BatchQuerySyncResponse(BaseModel):
    results: List[QueryResponse]
    aggregate_metrics: Dict[str, Any]

class ErrorResponse(BaseModel):
    detail: str