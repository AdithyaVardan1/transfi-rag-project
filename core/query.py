# /core/query.py

import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv

from langchain.embeddings.base import Embeddings
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere.rerank import CohereRerank

from core.embeddings import GravixEmbeddings

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


def count_tokens(text: str) -> int:
    words = len(text.split())
    return int(words * 1.3)

class QueryMetrics:
    def __init__(self):
        self.start_time = time.time()
        self.retrieval_time = 0.0
        self.llm_time = 0.0
        self.post_processing_time = 0.0
        self.total_latency = 0.0
        self.docs_retrieved = 0
        self.docs_used = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.estimated_cost = 0.0

    def stop(self):
        self.total_latency = time.time() - self.start_time

    def to_dict(self):
        return {
            "total_latency_seconds": self.total_latency,
            "retrieval_and_rerank_time_seconds": self.retrieval_time,
            "llm_time_seconds": self.llm_time,
            "post_processing_time_seconds": self.post_processing_time,
            "documents_retrieved_post_rerank": self.docs_retrieved,
            "documents_used_in_answer": self.docs_used,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": self.estimated_cost
        }
    
    def print_report(self):
        report = self.to_dict()
        print("\nMetrics:")
        print(f"   Total Latency: {report['total_latency_seconds']:.1f}s")
        print(f"   Retrieval & Rerank Time: {report['retrieval_and_rerank_time_seconds']:.1f}s")
        print(f"   LLM Time: {report['llm_time_seconds']:.1f}s")
        print(f"   Post-processing Time: {report['post_processing_time_seconds']:.1f}s")
        print(f"   Documents Retrieved (Post-Rerank): {report['documents_retrieved_post_rerank']}")
        print(f"   Documents Used in Answer: {report['documents_used_in_answer']}")
        print(f"   Input Tokens: {report['input_tokens']:,}")
        print(f"   Output Tokens: {report['output_tokens']:,}")
        print(f"   Estimated Cost: ${report['estimated_cost_usd']:.6f}")
        print()

def format_docs(docs: List[Any]) -> str:
    return "\n\n".join(
        f"Source URL: {doc.metadata['source']}\nSnippet: {doc.page_content}"
        for doc in docs
    )

def process_output(response: Dict, metrics: QueryMetrics) -> Dict:
    post_start = time.time()
    
    answer = response['answer']
    documents = response['documents']
    
    source_map = {}
    for doc in documents:
        url = doc.metadata['source']
        if url not in source_map:
            source_map[url] = doc.metadata.get('snippet', doc.page_content[:150] + "...")
            
    metrics.docs_used = len(source_map)
    
    sources_output = []
    for i, (url, snippet) in enumerate(source_map.items(), 1):
        title = next((d.metadata.get('title', 'Source') for d in documents if d.metadata['source'] == url), 'Source')
        sources_output.append({
            "id": i,
            "title": title,
            "url": url,
            "snippet": snippet
        })
    
    final_output = {
        "answer": answer,
        "sources": sources_output
    }
    
    metrics.post_processing_time = time.time() - post_start
    return final_output


def init_query_pipeline():
    """
    Loads all models and initializes the RAG pipeline components.
    This should be called ONCE when the FastAPI server starts.
    """
    load_dotenv()
    
    print("[*] Initializing Query Pipeline...")
    
    embeddings = GravixEmbeddings(model="nomic-ai/nomic-embed-text:v1.5")
    
    print("[*] Loading FAISS index...")
    if not os.path.exists("faiss_index"):
        print("[!] Error: 'faiss_index' directory not found. Please run ingest.py first.")
        return None, None
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    base_retriever = vector_store.as_retriever(search_kwargs={"k": 20})

    print("[*] Initializing Cohere Rerank...")
    if not os.getenv("COHERE_API_KEY"):
        print("[!] Error: COHERE_API_KEY not found in .env file.")
        return None, None
    compressor = CohereRerank(top_n=3, model="rerank-english-v3.0") 

    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        print("[!] Error: GROQ_API_KEY not found in .env file.")
        return None, None
    llm = ChatGroq(
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        api_key=groq_key,
        temperature=0
    )

    template = """You are an AI assistant for TransFi. Answer the user's question based *only* on the following context.
If the context doesn't contain the answer, say "I'm sorry, I don't have that information."
Do not make up information. Be concise and helpful.
At the end of your answer, list the source URLs you used.
IMPORTANT: Provide ONLY the final answer. Do NOT include any thinking process, reasoning, or meta-commentary in your response.

Context:
{context}

Question:
{question}

Helpful Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    generation_chain = (
        {
            "context": lambda x: format_docs(x["documents"]),
            "question": lambda x: x["question"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("[*] Query Pipeline Initialized Successfully.")
    return retriever, generation_chain


async def run_query_pipeline(retriever, generation_chain, question: str, metrics: QueryMetrics) -> Dict:
    retrieval_start = time.time()
    docs = await retriever.ainvoke(question) 
    metrics.retrieval_time = time.time() - retrieval_start
    metrics.docs_retrieved = len(docs)
    
    llm_start = time.time()
    chain_input = {"documents": docs, "question": question}
    answer = await generation_chain.ainvoke(chain_input)
    metrics.llm_time = time.time() - llm_start
    
    context = format_docs(docs)
    prompt_text = f"{context}\n{question}"
    metrics.input_tokens = count_tokens(prompt_text)
    metrics.output_tokens = count_tokens(answer)
    input_cost_per_million = 0.20  
    output_cost_per_million = 0.60  
    metrics.estimated_cost = (
        (metrics.input_tokens / 1_000_000) * input_cost_per_million +
        (metrics.output_tokens / 1_000_000) * output_cost_per_million
    )
    
    response_data = {"answer": answer, "documents": docs}
    
    final_output = process_output(response_data, metrics)
    metrics.stop()
    
    return final_output, metrics.to_dict()