import logging
import time
from collections import defaultdict
from typing import Optional, List, Dict, Any
import threading
from fastapi import APIRouter, HTTPException, Request, status, Depends, Form
from pydantic import BaseModel, Field, ValidationError
from chatbot.config import config
from chatbot.services.lms_service import lms_service
from chatbot.services.embeddings import embedding_service
from chatbot.services.retriever import retriever
from chatbot.services.prompt_builder import prompt_builder
from chatbot.services.ollama_service import ollama_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

# In-memory session store
# Structure: { session_id: { "history": [...], "last_active": timestamp } }
SESSION_MEMORY: dict = defaultdict(lambda: {"history": [], "last_active": 0})
SESSION_LOCK = threading.Lock()
SESSION_TTL_SECONDS = 1800  # 30 minutes of inactivity clears memory

def get_session(session_id: str) -> list:
    with SESSION_LOCK:
        session = SESSION_MEMORY[session_id]
        # Auto-expire old sessions
        if time.time() - session["last_active"] > SESSION_TTL_SECONDS:
            session["history"] = []
        session["last_active"] = time.time()
        # Return a copy to avoid mutation outside lock
        return list(session["history"])

def update_session(session_id: str, user_msg: str, assistant_msg: str):
    with SESSION_LOCK:
        history = SESSION_MEMORY[session_id]["history"]
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg})
        # Keep only last 10 turns (20 messages) to avoid token overflow
        if len(history) > 20:
            SESSION_MEMORY[session_id]["history"] = history[-20:]
        SESSION_MEMORY[session_id]["last_active"] = time.time()

# ==============================================================
# GREETING DETECTION
# ==============================================================

GREETING_RESPONSES = {
    ("hi", "hello", "hey", "hii", "helo", "aoa"):
        "Hello! 👋 How can I help you today?",

    ("assalamualaikum", "asalam", "salam", "assalam",
     "asalamoalikum", "assamalaikom", "assalamualikum"):
        "Walikum Assalam! 😊 How can I assist you today?",

    ("how are you", "how is it going", "how r u",
     "kaisa ho", "theek ho", "kya haal", "how are u"):
        "I am doing great, thank you for asking! 😊 "
        "How can I assist you today?",

    ("good morning",):
        "Good morning! ☀️ How can I help you today?",

    ("good evening", "good afternoon", "good night"):
        "Good evening! 😊 How can I assist you?",

    ("thanks", "thank you", "shukriya", "thankyou", "thx"):
        "You are welcome! 😊 "
        "Let me know if you need anything else.",

    ("bye", "goodbye", "allah hafiz", "khuda hafiz", "tata"):
        "Goodbye! Allah Hafiz! 👋 "
        "Feel free to come back anytime.",
}


def detect_greeting(message: str) -> Optional[str]:
    """
    Checks if the message is a greeting.
    Returns the appropriate response string or None if not a greeting.
    """
    msg = message.lower().strip("?.! ")
    for keywords, response in GREETING_RESPONSES.items():
        if any(kw in msg for kw in keywords):
            return response
    return None


# ==============================================================
# REQUEST MODELS
# ==============================================================

class ChatMessage(BaseModel):

    role: str
    content: str

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's question or message.")
    session_id: Optional[str] = "default"
    history: Optional[List[ChatMessage]] = None

async def parse_chat_request(request: Request) -> ChatRequest:
    content_type = request.headers.get("content-type", "").lower()
    try:
        if "application/json" in content_type:
            data = await request.json()
            return ChatRequest(**data)
        else:
            form = await request.form()
            # Handle Form-data
            return ChatRequest(
                message=form.get("message", "").strip(),
                session_id=form.get("session_id", "default"),
                history=[]  # Complex objects like history aren't easily passed in form data
            )
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.errors()
        )
    except Exception as e:
        logger.error(f"Request parsing failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Invalid request format. Please provide valid JSON or Form-data with a 'message' field."
        )

@router.post("/sync", status_code=status.HTTP_200_OK)
async def sync_lms_data():
    """Manually refresh LMS data in the vector store."""
    try:
        lms_chunks = await lms_service.fetch_lms_chunks()
        if not lms_chunks:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
                detail="Failed to fetch data from LMS API. It might be down or returned no content."
            )
        
        embedding_service.clear_database()
        await embedding_service.add_text_chunks(lms_chunks)
        embedding_service.update_sync_time()
        return {"status": "success", "chunks_indexed": len(lms_chunks)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Sync failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Synchronization failed: {str(e)}")

@router.post("/chat")
async def chat(chat_req: ChatRequest = Depends(parse_chat_request)):
    """Main RAG endpoint supporting both JSON and Form-data with session memory."""
    user_message = chat_req.message.strip()
    session_id = chat_req.session_id
    passed_history = [msg.model_dump() for msg in chat_req.history] if chat_req.history else []

    # Final validation check
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="The 'message' field is required and cannot be empty."
        )
    
    # 1. Check if we have data or need a daily sync
    if embedding_service.get_count() == 0 or embedding_service.needs_sync():
        action = "Vector store empty" if embedding_service.get_count() == 0 else "Daily sync expired"
        logger.info(f"{action} during chat request. Attempting dynamic sync...")
        lms_chunks = await lms_service.fetch_lms_chunks()
        if lms_chunks:
            # If it's a daily sync, clear old data first
            if embedding_service.get_count() > 0:
                embedding_service.clear_database()
            await embedding_service.add_text_chunks(lms_chunks)
            embedding_service.update_sync_time()
    
    if embedding_service.get_count() == 0:
        raise HTTPException(status_code=503, detail="Knowledge base is unavailable. LMS API may be unreachable.")

    # 2. Instant Greeting Detection (Zero Latency)
    greeting_reply = detect_greeting(user_message)
    if greeting_reply:
        update_session(session_id, user_message, greeting_reply)
        return {
            "reply": greeting_reply,
            "session_id": session_id,
            "model_used": "rule-based",
            "context_count": 0
        }

    # 3. Manage Session History
    history = get_session(session_id) if session_id else passed_history

    try:
        # 3. Retrieve
        chunks = await retriever.get_relevant_chunks(user_message)
        
        # 4. Build Prompts
        sys_prompt = prompt_builder.build_system_prompt()
        user_prompt = prompt_builder.build_user_prompt(user_message, chunks)
        
        # 5. Call Ollama with history
        reply, model_used = await ollama_service.get_chat_response(sys_prompt, user_prompt, history)
        
        # 6. Update session history
        if session_id:
            update_session(session_id, user_message, reply)
        
        return {
            "reply": reply
        }
    except Exception as e:
        logger.exception(f"Chat generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to generate response from AI.")


@router.post("/clear-session")
async def clear_session(session_id: str = "default"):
    """Clears the conversation history for a given session."""
    with SESSION_LOCK:
        if session_id in SESSION_MEMORY:
            SESSION_MEMORY[session_id]["history"] = []
    return {"status": "cleared", "session_id": session_id}


@router.get("/health")
async def health():
    """Returns the status of the API and its dependencies."""
    try:
        ollama_status = await ollama_service.check_ollama_status()
    except Exception as e:
        logger.warning(f"Ollama status check failed: {e}")
        ollama_status = {"status": "error", "message": str(e)}
    
    return {
        "status": "ok",
        "ollama": ollama_status["status"],
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "lms_api": config.LMS_BASE_URL,
        "chunks_indexed": embedding_service.get_count(),
        "vector_store": "ready" if embedding_service.get_count() > 0 else "empty",
        "ollama_details": ollama_status.get("message", "All systems operational")
    }
