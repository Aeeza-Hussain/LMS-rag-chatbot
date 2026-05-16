import logging
import numpy as np
from typing import Optional, List, Dict
from chatbot.services.embeddings import embedding_service
from chatbot.config import config

logger = logging.getLogger(__name__)

class Retriever:
    """Retrieves relevant context using Cosine Similarity via Numpy."""

    def detect_category(self, query: str) -> Optional[str]:
        """Detects the most likely category based on keywords."""
        q = query.lower()
        if any(k in q for k in ["ceo", "founder", "team", "salar", "ahmer", "afaq", "ikhlas", "member", "who is"]):
            return "team"
        if any(k in q for k in ["feature", "attendance", "fee", "exam", "admission", "what can", "what are"]):
            return "feature"
        if any(k in q for k in ["price", "cost", "package", "plan", "how much"]):
            return "pricing"
        if any(k in q for k in ["about", "story", "vision", "mission", "sata", "lms"]):
            return "lms_info"
        return None

    async def get_relevant_chunks(self, query: str, top_k: int = config.TOP_K):
        """Finds the best matching chunks for a query with category filtering and fallback."""
        try:
            detected_cat = self.detect_category(query)
            where_filter = {"category": detected_cat} if detected_cat else None
            
            chunks = await self._perform_search(query, top_k, where_filter)
            
            # Fallback: if retrieved_chunks is empty, retry without where_filter
            if not chunks and where_filter:
                logger.info(f"No matches in category '{detected_cat}'. Retrying without category filter.")
                chunks = await self._perform_search(query, top_k, None)
            
            return chunks

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

    async def _perform_search(self, query: str, top_k: int, where_filter: Optional[dict]):
        """Internal Numpy search logic with optional category filtering."""
        embedding_service.init_db()
        if not embedding_service.knowledge_base:
            return []

        query_vec = np.array(await embedding_service.get_embeddings(query))
        results = []
        best_dist = 1.0

        for item in embedding_service.knowledge_base:
            # Apply category filter if provided
            if where_filter and item.get("category") != where_filter["category"]:
                continue

            doc_vec = np.array(item["embedding"])
            similarity = np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
            distance = 1.0 - float(similarity)
            
            if distance < best_dist:
                best_dist = distance
            
            if distance <= config.SIMILARITY_THRESHOLD:
                results.append({
                    "text": item["text"],
                    "category": item["category"],
                    "score": distance
                })

        logger.info(f"Search (filter={where_filter}): Best distance seen: {best_dist:.4f}")
        results.sort(key=lambda x: x["score"])
        return results[:top_k]

retriever = Retriever()
