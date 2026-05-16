import os
import json
import logging
import asyncio
import numpy as np
from typing import List, Dict, Any, Optional
from chatbot.config import config
from chatbot.services.http_client import http_client

logger = logging.getLogger(__name__)

class EmbeddingService:
    """A lightweight, file-based vector store using JSON and Numpy."""
    
    def __init__(self):
        self.storage_path = "data/knowledge_base.json"
        self.sync_file = "data/last_sync.txt"
        self.ollama_url = f"{config.OLLAMA_BASE_URL}/api/embeddings"
        self.knowledge_base = []  # In-memory cache
        self._lock = asyncio.Lock()

    def needs_sync(self) -> bool:
        """Checks if a sync is needed based on the current day."""
        import datetime
        if not os.path.exists(self.sync_file) or not os.path.exists(self.storage_path):
            return True
        
        try:
            with open(self.sync_file, "r") as f:
                last_date = f.read().strip()
            return last_date != datetime.date.today().isoformat()
        except Exception:
            return True

    def update_sync_time(self):
        """Updates the sync timestamp."""
        import datetime
        try:
            os.makedirs("data", exist_ok=True)
            with open(self.sync_file, "w") as f:
                f.write(datetime.date.today().isoformat())
        except Exception as e:
            logger.error(f"Failed to update sync timestamp: {e}")

    def init_db(self):
        """Loads the JSON knowledge base into memory."""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r") as f:
                    self.knowledge_base = json.load(f)
                logger.info(f"Loaded {len(self.knowledge_base)} chunks from file storage.")
            except Exception as e:
                logger.error(f"Failed to load knowledge base file: {e}")
                self.knowledge_base = []
        else:
            self.knowledge_base = []

    def get_count(self) -> int:
        """Returns the number of indexed chunks."""
        if not self.knowledge_base and os.path.exists(self.storage_path):
            self.init_db()
        return len(self.knowledge_base)

    def clear_database(self):
        """Wipes the file-based storage."""
        self.knowledge_base = []
        if os.path.exists(self.storage_path):
            try:
                os.remove(self.storage_path)
                logger.info("Knowledge base file cleared.")
            except Exception as e:
                logger.error(f"Failed to delete KB file: {e}")

    async def get_embeddings(self, text: str) -> List[float]:
        """Fetches embeddings from Ollama."""
        try:
            client = http_client.get_client()
            response = await client.post(
                self.ollama_url,
                json={"model": config.EMBED_MODEL, "prompt": text},
                timeout=config.EMBED_TIMEOUT
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            logger.error(f"Ollama embedding failed: {e}")
            raise

    async def add_text_chunks(self, chunks: List[Dict[str, Any]]):
        """Processes and stores chunks in the JSON file."""
        async with self._lock:
            self.init_db()
            new_items = []
            
            logger.info(f"Embedding {len(chunks)} chunks into file storage...")
            
            # Use a semaphore to prevent overloading Ollama
            semaphore = asyncio.Semaphore(config.EMBEDDING_CONCURRENCY)
            
            async def process_chunk(chunk):
                async with semaphore:
                    text = chunk["text"]
                    embedding = await self.get_embeddings(text)
                    return {
                        "text": text,
                        "category": chunk.get("category", "general"),
                        "embedding": embedding
                    }

            results = await asyncio.gather(*[process_chunk(c) for c in chunks])
            self.knowledge_base.extend(results)
            
            # Save to disk
            try:
                os.makedirs("data", exist_ok=True)
                with open(self.storage_path, "w") as f:
                    json.dump(self.knowledge_base, f)
                logger.info(f"Knowledge base saved to {self.storage_path}")
            except Exception as e:
                logger.error(f"Failed to save knowledge base: {e}")

embedding_service = EmbeddingService()
