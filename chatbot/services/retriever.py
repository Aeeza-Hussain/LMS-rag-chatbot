import logging
import numpy as np
from chatbot.services.embeddings import embedding_service
from chatbot.config import config

logger = logging.getLogger(__name__)

class Retriever:
    """Retrieves relevant context using Cosine Similarity via Numpy."""

    async def get_relevant_chunks(self, query: str, top_k: int = config.TOP_K):
        """Finds the best matching chunks for a query."""
        try:
            # 1. Ensure DB is loaded
            embedding_service.init_db()
            if not embedding_service.knowledge_base:
                logger.warning("Retriever called but knowledge base is empty.")
                return []

            # 2. Get query embedding
            query_vec = await embedding_service.get_embeddings(query)
            query_vec = np.array(query_vec)

            results = []
            
            best_dist = 1.0
            for item in embedding_service.knowledge_base:
                doc_vec = np.array(item["embedding"])
                
                dot_product = np.dot(query_vec, doc_vec)
                norm_q = np.linalg.norm(query_vec)
                norm_d = np.linalg.norm(doc_vec)
                
                similarity = dot_product / (norm_q * norm_d)
                distance = 1.0 - float(similarity)
                
                if distance < best_dist:
                    best_dist = distance
                
                if distance <= config.SIMILARITY_THRESHOLD:
                    results.append({
                        "text": item["text"],
                        "category": item["category"],
                        "score": distance
                    })

            logger.info(f"Retrieval complete. Best distance seen: {best_dist:.4f} (Threshold: {config.SIMILARITY_THRESHOLD})")

            # 4. Sort by best match (lowest distance)
            results.sort(key=lambda x: x["score"])
            
            final_results = results[:top_k]
            logger.info(f"Retrieved {len(final_results)} relevant chunks using file-based search.")
            return final_results

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

retriever = Retriever()
