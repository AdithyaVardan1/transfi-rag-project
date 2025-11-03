import asyncio
import time
import argparse
import os
from typing import List, Dict, Any
from dotenv import load_dotenv

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
from langchain.embeddings.base import Embeddings
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from gravixlayer import GravixLayer, AsyncGravixLayer 

from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere.rerank import CohereRerank
class GravixEmbeddings(Embeddings):
    
    def __init__(self, model: str = "nomic-ai/nomic-embed-text:v1.5"):
        try:
            self.client = GravixLayer()
            self.async_client = AsyncGravixLayer()
        except Exception as e:
            raise ValueError(
                "GravixLayer API key not found. "
                "Please set the GRAVIXLAYER_API_KEY environment variable. "
                f"Error: {e}"
            )
        self.model = model
        print(f"Initialized GravixEmbeddings with model: {self.model}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            return []
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=valid_texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Error embedding documents: {e}")
            return []

    def embed_query(self, text: str) -> List[float]:
        if not text.strip():
            return []
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error embedding query: {e}")
            return []

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            return []
        try:
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=valid_texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Error async-embedding documents: {e}")
            return []

    async def aembed_query(self, text: str) -> List[float]:
        if not text.strip():
            return []
        try:
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error async-embedding query: {e}")
            return []


# --- Token Counter (No Change) ---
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

    def print_report(self):
        print("\nMetrics:")
        print(f"   Total Latency: {self.total_latency:.1f}s")
        print(f"   Retrieval & Rerank Time: {self.retrieval_time:.1f}s") 
        print(f"   LLM Time: {self.llm_time:.1f}s")
        print(f"   Post-processing Time: {self.post_processing_time:.1f}s")
        print(f"   Documents Retrieved (Post-Rerank): {self.docs_retrieved}") 
        print(f"   Documents Used in Answer: {self.docs_used}")
        print(f"   Input Tokens: {self.input_tokens:,}")
        print(f"   Output Tokens: {self.output_tokens:,}")
        print(f"   Estimated Cost: ${self.estimated_cost:.6f}")
        print()

def format_docs(docs: List[Any]) -> str:
    return "\n\n".join(
        f"Source URL: {doc.metadata['source']}\nSnippet: {doc.page_content}"
        for doc in docs
    )


async def setup_rag_components(embeddings: Embeddings, llm: ChatGroq):
    print("Loading FAISS index...")
    if not os.path.exists("faiss_index"):
        print("Error: 'faiss_index' directory not found. Please run ingest.py first.")
        return None, None
    
    vector_store = FAISS.load_local(r"D:\Transfi_Rag\faiss_index", embeddings, allow_dangerous_deserialization=True)
    base_retriever = vector_store.as_retriever(search_kwargs={"k": 20})

    print("Initializing Cohere Rerank...")
    compressor = CohereRerank(top_n=3, model="rerank-english-v3.0") 
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    
    print("RAG components (with Cohere Rerank) initialized.")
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
    
    return compression_retriever, generation_chain 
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
        sources_output.append(
            f"   {i}. {title} - {url}\n      Snippet: \"{snippet}\""
        )
    
    final_output = {
        "answer": answer,
        "sources_text": "\n".join(sources_output)
    }
    
    metrics.post_processing_time = time.time() - post_start
    return final_output

async def run_query(retriever, generation_chain, question: str, metrics: QueryMetrics) -> Dict:
    retrieval_start = time.time()
    docs = await retriever.ainvoke(question) 
    metrics.retrieval_time = time.time() - retrieval_start
    metrics.docs_retrieved = len(docs) 
    
    llm_start = time.time()
    
    chain_input = {
        "documents": docs,
        "question": question
    }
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
        (metrics.output_tokens / 1_00_000) * output_cost_per_million
    )
    
    response_data = {
        "answer": answer,
        "documents": docs
    }
    return process_output(response_data, metrics)

async def main():
    parser = argparse.ArgumentParser(description="Async RAG Query Script")
    parser.add_argument('--question', type=str, help="A single question to ask.")
    parser.add_argument('--questions', type=str, help="Path to a .txt file with one question per line.")
    parser.add_argument('--concurrent', action='store_true', help="Process questions file concurrently.")
    args = parser.parse_args()

    if not args.question and not args.questions:
        print("Error: You must provide either --question or --questions.")
        return

    load_dotenv()
    embeddings = GravixEmbeddings(model="nomic-ai/nomic-embed-text:v1.5")
    groq_key = os.getenv("GROQ_API_KEY")
    if not os.getenv("COHERE_API_KEY"):
        print("Error: COHERE_API_KEY not found in .env file. Exiting.")
        return

    if not groq_key:
        print("Error: GROQ_API_KEY not found in .env file. Exiting.")
        return

    llm = ChatGroq(
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        api_key=groq_key,
        temperature=0
    )
    retriever, generation_chain = await setup_rag_components(embeddings, llm)
    if not retriever:
        return

    questions_to_run = []
    if args.question:
        questions_to_run.append(args.question)
        
    if args.questions:
        try:
            with open(args.questions, 'r') as f:
                file_questions = [line.strip() for line in f if line.strip()]
                questions_to_run.extend(file_questions)
        except FileNotFoundError:
            print(f"Error: Questions file not found at {args.questions}")
            return

    if not args.concurrent or len(questions_to_run) == 1:
        for q in questions_to_run:
            metrics = QueryMetrics()
            print(f"\nQuestion: {q}")
            try:
                result = await run_query(retriever, generation_chain, q, metrics)
                metrics.stop()
                
                print(f"\nAnswer: {result['answer']}")
                print("\nSources:")
                print(result['sources_text'])
                metrics.print_report()
                
            except Exception as e:
                print(f"Error processing question: {e}")
                metrics.stop()
                metrics.print_report()

    else:
        print(f"\nProcessing {len(questions_to_run)} questions concurrently...")
        
        async def query_with_metrics(question):
            metrics = QueryMetrics()
            try:
                result = await run_query(retriever, generation_chain, question, metrics)
                metrics.stop()
                return question, result, metrics, None
            except Exception as e:
                metrics.stop()
                return question, None, metrics, e

        tasks = [query_with_metrics(q) for q in questions_to_run]
        results = await asyncio.gather(*tasks)
        
        print("\n" + "="*80)
        print("BATCH QUERY RESULTS")
        print("="*80)
        
        total_cost = 0.0
        for q, result, metrics, error in results:
            print(f"\nQuestion: {q}")
            if error:
                print(f"Answer: [Error: {error}]")
            else:
                print(f"\nAnswer: {result['answer']}")
                print("\nSources:")
                print(result['sources_text'])
            metrics.print_report()
            if result:
                total_cost += metrics.estimated_cost
        
        print("="*80)
        print(f"TOTAL ESTIMATED COST FOR BATCH: ${total_cost:.6f}")
        print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
