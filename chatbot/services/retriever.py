import logging
import numpy as np
from typing import Optional, List, Dict
from chatbot.services.embeddings import embedding_service
from chatbot.config import config

logger = logging.getLogger(__name__)

class Retriever:
    """Retrieves relevant context using Cosine Similarity via Numpy."""

    def detect_category(self, query: str) -> Optional[List[str]]:
        """Detects the most likely categories based on keywords."""
        q = query.lower()
        if any(k in q for k in ["ceo", "founder", "team", "salar", "ahmer", "afaq", "ikhlas", "member", "developer", "lead", "hierarchy", "staff", "employees", "people"]):
            return ["team"]
        if any(k in q for k in ["feature", "features", "module", "modules", "capabilities", "function", "functions", "attendance", "fee", "exam", "grade", "assignment", "builder", "portal", "what can"]):
            return ["feature"]
        if any(k in q for k in ["price", "pricing", "cost", "package", "packages", "plan", "plans", "charge", "charges", "fee structure", "how much"]):
            return ["pricing"]
        if any(k in q for k in ["contact", "phone", "email", "address", "call", "support", "location", "headquarters", "office", "reach"]):
            return ["contact"]
        if any(k in q for k in ["campus", "campuses", "branch", "branches", "lahore", "where are"]):
            return ["campus"]
        if any(k in q for k in ["course", "courses", "subject", "subjects", "learn", "curriculum", "classes", "degrees", "programs"]):
            return ["course"]
        if any(k in q for k in ["admission", "admissions", "apply", "enroll", "session", "dates", "when can", "start date"]):
            return ["admission"]
        if any(k in q for k in ["service", "services", "hosting", "privacy", "security", "updates", "backup", "cloud"]):
            return ["service"]
        if any(k in q for k in ["about", "story", "vision", "mission", "who is", "what is", "background", "history", "company", "organization"]):
            return ["about", "lms_info"]
        return None

    async def get_relevant_chunks(self, query: str, top_k: int = 10):
        """Finds the best matching chunks for a query with category filtering and fallback."""
        try:
            allowed_cats = self.detect_category(query)
            
            chunks = await self._perform_search(query, top_k, allowed_cats)
            
            # Fallback: if retrieved_chunks is empty, retry without filter
            if not chunks and allowed_cats:
                logger.info(f"No matches in categories {allowed_cats}. Retrying without category filter.")
                chunks = await self._perform_search(query, top_k, None)
            
            return chunks

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

    async def _perform_search(self, query: str, top_k: int, allowed_categories: Optional[List[str]]):
        """Internal Numpy search logic with optional category filtering."""
        embedding_service.init_db()
        if not embedding_service.knowledge_base:
            return []

        query_vec = np.array(await embedding_service.get_embeddings(query))
        results = []
        best_dist = 1.0

        for item in embedding_service.knowledge_base:
            # Apply category filter if provided
            if allowed_categories and item.get("category") not in allowed_categories:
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

        logger.info(f"Search (filter={allowed_categories}): Best distance seen: {best_dist:.4f}")
        results.sort(key=lambda x: x["score"])
        return results[:top_k]

retriever = Retriever()
