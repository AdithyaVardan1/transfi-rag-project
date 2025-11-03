import asyncio
import httpx
import json
import time

API_BASE_URL = "http://localhost:8000"
WEBHOOK_URL = "http://localhost:8001/webhook"

def print_json(data, title=""):
    if title:
        print(f"--- {title} ---")
    print(json.dumps(data, indent=2))
    print("-" * (len(title) + 8) + "\n")

async def test_ingest(client: httpx.AsyncClient):
    print(">>> [Test 1: POST /api/ingest] (Async Ingestion)")
    payload = {
        "urls": ["https://www.transfi.com"],
        "callback_url": WEBHOOK_URL
    }
    
    try:
        response = await client.post(f"{API_BASE_URL}/api/ingest", json=payload)
        response.raise_for_status()
        print_json(response.json(), "Immediate Response from /api/ingest")
        print(">>> Check Terminal 1 (webhook_receiver) for ingestion metrics in a few moments...")
    except httpx.HTTPStatusError as e:
        print(f"[!] HTTP Error: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        print(f"[!] Request Error: Failed to connect to {e.request.url}. Is the server running?")

async def test_single_query(client: httpx.AsyncClient):
    print("\n>>> [Test 2: POST /api/query] (Single Query)")
    payload = {
        "question": "What is BizPay and what are its key features?"
    }
    
    try:
        response = await client.post(f"{API_BASE_URL}/api/query", json=payload)
        response.raise_for_status()
        print_json(response.json(), "Full Response from /api/query")
    except httpx.HTTPStatusError as e:
        print(f"[!] HTTP Error: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        print(f"[!] Request Error: Failed to connect to {e.request.url}. Is the server running?")


async def test_batch_query_sync(client: httpx.AsyncClient):
    print("\n>>> [Test 3: POST /api/query/batch] (Synchronous Batch)")
    payload = {
        "questions": [
            "What solutions do you offer for startups?",
            "How do payouts work?"
        ],
        "callback_url": None 
    }
    
    try:
        response = await client.post(f"{API_BASE_URL}/api/query/batch", json=payload)
        response.raise_for_status()
        print_json(response.json(), "Full Response from /api/query/batch (Sync)")
    except httpx.HTTPStatusError as e:
        print(f"[!] HTTP Error: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        print(f"[!] Request Error: Failed to connect to {e.request.url}. Is the server running?")


async def test_batch_query_async(client: httpx.AsyncClient):
    """
    Tests the /api/query/batch endpoint in asynchronous mode (with callback).
    """
    print("\n>>> [Test 4: POST /api/query/batch] (Asynchronous Batch)")
    payload = {
        "questions": [
            "What is the Ramp Widget?",
            "What currencies does TransFi Wallet support?"
        ],
        "callback_url": WEBHOOK_URL
    }
    
    try:
        response = await client.post(f"{API_BASE_URL}/api/query/batch", json=payload)
        response.raise_for_status()
        print_json(response.json(), "Immediate Response from /api/query/batch (Async)")
        print(">>> Check Terminal 1 (webhook_receiver) for batch query results in a few moments...")
    except httpx.HTTPStatusError as e:
        print(f"[!] HTTP Error: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        print(f"[!] Request Error: Failed to connect to {e.request.url}. Is the server running?")


async def main():
    timeout = httpx.Timeout(5.0, read=60.0, connect=5.0)
    
    async with httpx.AsyncClient(timeout=timeout) as client:
        
        await test_single_query(client)
        
        await test_batch_query_sync(client)
        
        await test_batch_query_async(client)

if __name__ == "__main__":
    print("="*40)
    print("   Starting API Test Client (Terminal 3)")
    print("="*40)
    print("Ensure Terminals 1 (webhook) and 2 (api) are running.\n")
    
    time.sleep(2)

    asyncio.run(main())