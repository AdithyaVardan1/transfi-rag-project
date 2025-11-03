# /webhook_receiver.py

import uvicorn
import argparse
import json
from fastapi import FastAPI, Request
from datetime import datetime

app = FastAPI()

@app.post("/webhook")
async def receive_webhook(request: Request):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = await request.json()
    
    print(f"--- Webhook Received at {timestamp} ---")
    print(json.dumps(payload, indent=2))
    print("----------------------------------------\n")
    
    return {"status": "received", "timestamp": timestamp}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple Webhook Receiver")
    parser.add_argument('--port', type=int, default=8001, help="Port to run the server on")
    args = parser.parse_args()
    
    print(f"[*] Starting webhook receiver on http://localhost:{args.port}/webhook")
    
    uvicorn.run(app, host="0.0.0.0", port=args.port)