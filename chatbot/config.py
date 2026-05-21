import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Central configuration for the application."""

    def __init__(self):
        # AI / Model Settings
        self.OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:latest")
        self.EMBEDDING_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.EMBED_MODEL = self.EMBEDDING_MODEL

        # External API
        self.LMS_BASE_URL = os.getenv(
            "LMS_BASE_URL",
            "http://lms.sata.pk/api/v1/public/chatbot-data"
        )

        # Storage
        self.VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/vector_store")
        os.makedirs(self.VECTOR_STORE_PATH, exist_ok=True)

        # RAG Settings
        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 250))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 60))
        self.TOP_K = int(os.getenv("TOP_K", 3))
        self.NUM_PREDICT = int(os.getenv("NUM_PREDICT", 300))
        self.NUM_CTX = int(os.getenv("NUM_CTX", 2048))
        self.SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 1.2))
        self.EMBEDDING_CONCURRENCY = int(os.getenv("EMBEDDING_CONCURRENCY", 3))

        # Timeouts
        self.OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", 180))
        self.LMS_TIMEOUT = float(os.getenv("LMS_TIMEOUT", 15))
        self.EMBED_TIMEOUT = float(os.getenv("EMBED_TIMEOUT", 30))

        # Server
        self.PORT = int(os.getenv("PORT", 8000))
        self.HOST = os.getenv("HOST", "0.0.0.0")

        self._validate()

    def _validate(self):
        """Basic validation to prevent runtime errors."""
        if not self.OLLAMA_BASE_URL.startswith("http"):
            raise ValueError("Invalid OLLAMA_BASE_URL")
        if self.TOP_K <= 0:
            raise ValueError("TOP_K must be greater than 0")
        if not (self.SIMILARITY_THRESHOLD > 0):
            raise ValueError("SIMILARITY_THRESHOLD must be greater than 0")


config = Config()