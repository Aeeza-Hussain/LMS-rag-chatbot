import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from chatbot.config import config
from chatbot.routers import chat, mock_lms
from chatbot.services.lms_service import lms_service
from chatbot.services.embeddings import embedding_service

import logging.handlers
import os

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Setup Logging with Rotating File Handler
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            "logs/app.log",
            maxBytes=5 * 1024 * 1024,  # 5MB per file
            backupCount=3               # keep last 3 files
        )
    ]
)
logger = logging.getLogger(__name__)

from contextlib import asynccontextmanager
from chatbot.services.http_client import http_client

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup logic and cleanup."""
    # Ensure vector store directory exists
    os.makedirs(config.VECTOR_STORE_PATH, exist_ok=True)
    
    logger.info("Starting up LMS RAG Chatbot...")
    
    # 1. Check if vector store is empty
    count = embedding_service.get_count()
    logger.info(f"Current vector store count: {count}")
    
    if count == 0:
        logger.info("Vector store is empty. Fetching initial data from LMS API...")
        try:
            chunks = await lms_service.fetch_lms_chunks()
            if chunks:
                logger.info(f"Fetched {len(chunks)} chunks. Indexing...")
                embedding_service.clear_database()
                await embedding_service.add_text_chunks(chunks)
                logger.info("Initial indexing complete.")
            else:
                logger.warning("LMS API returned no data. Vector store remains empty.")
        except Exception as e:
            logger.exception(f"Critical error during startup data fetch: {str(e)}")
    else:
        logger.info("Vector store already contains data. Skipping initial indexing.")
    
    yield
    
    # Cleanup shared HTTP client
    await http_client.close()
    logger.info("Shutting down LMS RAG Chatbot.")

app = FastAPI(
    title="LMS API RAG Chatbot",
    description="Live LMS data Q&A using Ollama and ChromaDB",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(chat.router)
app.include_router(mock_lms.router, prefix="/mock")

from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please check the logs for more details."}
    )

@app.get("/")
async def root():
    """Health check root endpoint."""
    return {"message": "LMS RAG Chatbot API is running", "docs": "/docs"}

if __name__ == "__main__":
    uvicorn.run("chatbot.main:app", host=config.HOST, port=config.PORT, reload=True)
