# /core/embeddings.py

from langchain.embeddings.base import Embeddings
from typing import List
from gravixlayer import GravixLayer, AsyncGravixLayer 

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
        print(f"[*] Initialized GravixEmbeddings with model: {self.model}")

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
            print(f"[!] Error embedding documents: {e}")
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
            print(f"[!] Error embedding query: {e}")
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
            print(f"[!] Error async-embedding documents: {e}")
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
            print(f"[!] Error async-embedding query: {e}")
            return []